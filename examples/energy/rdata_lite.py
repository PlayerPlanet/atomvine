"""Minimal reader for R's XDR serialisation (.RData / .rds): vectors, lists, data frames.

It decodes data only. Closures, environments and language objects are skipped or returned as
None; nothing is evaluated. Enough for lists of data frames, which pyreadr cannot read.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import struct

import numpy as np

NILVALUE, GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE = 254, 253, 252, 251, 250
NAMESPACESXP, PACKAGESXP, PERSISTSXP, EMPTYENV, BASEENV = 249, 248, 247, 242, 241
ATTRLANGSXP, ATTRLISTSXP, ALTREP, REFSXP = 240, 239, 238, 255


class RObj:
    """A decoded R object: `value` plus a dict of attributes."""

    __slots__ = ("type", "value", "attr")

    def __init__(self, type_, value, attr=None):
        self.type, self.value, self.attr = type_, value, attr or {}


def _open(path):
    with open(path, "rb") as fh:
        head = fh.read(6)
    if head[:2] == b"\x1f\x8b":
        return gzip.open(path, "rb").read()
    if head[:3] == b"BZh":
        return bz2.open(path, "rb").read()
    if head[:6] == b"\xfd7zXZ\x00":
        return lzma.open(path, "rb").read()
    return open(path, "rb").read()


class _Reader:
    def __init__(self, buf):
        self.b, self.p, self.refs = memoryview(buf), 0, []

    def int(self):
        v = struct.unpack_from(">i", self.b, self.p)[0]
        self.p += 4
        return v

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def array(self, dtype, n, size):
        a = np.frombuffer(self.b, dtype=dtype, count=n, offset=self.p).astype(dtype[1:])
        self.p += n * size
        return a

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if t == NILVALUE:
            return None
        if t in (GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE, EMPTYENV, BASEENV):
            return RObj(t, None)
        if t == REFSXP:
            idx = flags >> 8
            return self.refs[(idx if idx else self.int()) - 1]
        if t in (NAMESPACESXP, PACKAGESXP, PERSISTSXP):
            self.int()  # 0
            n = self.int()
            for _ in range(n):
                self.item()
            o = RObj(t, None)
            self.refs.append(o)
            return o
        if t == 1:  # SYMSXP
            o = RObj(1, self.item().value)
            self.refs.append(o)
            return o
        if t == 4:  # ENVSXP: skipped (kept as a placeholder)
            self.int()
            o = RObj(4, None)
            self.refs.append(o)
            for _ in range(4):
                self.item()
            return o
        if t in (2, 6, 3, 5, 17, ATTRLANGSXP, ATTRLISTSXP):  # pairlist-like
            attr = self.item() if has_attr or t in (ATTRLANGSXP, ATTRLISTSXP) and has_attr else None
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()
            node = [((tag.value if tag else None), car)]
            if isinstance(cdr, RObj) and cdr.type == 2:
                node += cdr.value
            return RObj(2 if t != 6 else 6, node, self._attrs(attr))
        if t == 9:  # CHARSXP
            n = self.int()
            if n == -1:
                return RObj(9, None)
            s = bytes(self.b[self.p : self.p + n]).decode("utf-8", "replace")
            self.p += n
            return RObj(9, s)
        if t == ALTREP:
            info, state, attr = self.item(), self.item(), self.item()
            cls = info.value[0][1].value if info and info.value else ""
            o = self._altrep(cls, state)
            o.attr = self._attrs(attr)
            return o
        if t in (10, 13):  # LGLSXP, INTSXP
            n = self.length()
            v = self.array(">i4", n, 4)
        elif t == 14:
            n = self.length()
            v = self.array(">f8", n, 8)
        elif t == 15:
            n = self.length()
            v = self.array(">f8", 2 * n, 8).view(np.complex128)
        elif t == 16:  # STRSXP
            n = self.length()
            v = [self.item().value for _ in range(n)]
        elif t in (19, 20):  # VECSXP, EXPRSXP
            n = self.length()
            v = [self.item() for _ in range(n)]
        elif t == 24:  # RAWSXP
            n = self.length()
            v = bytes(self.b[self.p : self.p + n])
            self.p += n
        elif t in (22, 23):  # external pointer / weak reference (e.g. data.table selfref)
            o = RObj(t, None)
            self.refs.append(o)
            if t == 22:
                self.item(), self.item()  # protected value, tag
            if has_attr:
                o.attr = self._attrs(self.item())
            return o
        elif t in (21, 25):  # bytecode, S4: not supported
            raise ValueError(f"unsupported SEXP type {t}")
        else:
            raise ValueError(f"unknown SEXP type {t}")
        attr = self.item() if has_attr else None
        return RObj(t, v, self._attrs(attr))

    def _altrep(self, cls, state):
        if cls == "compact_intseq":
            n, start, step = state.value
            return RObj(13, (start + step * np.arange(int(n))).astype(np.int32))
        if cls == "compact_realseq":
            n, start, step = state.value
            return RObj(14, start + step * np.arange(int(n)))
        if cls.startswith("wrap_"):
            return state.value[0][1]
        if cls == "deferred_string":
            arg = state.value[0][1]
            return RObj(
                16, [None if (isinstance(x, float) and np.isnan(x)) else str(x) for x in arg.value]
            )
        raise ValueError(f"unsupported ALTREP class {cls}")

    @staticmethod
    def _attrs(pl):
        if pl is None:
            return {}
        return {k: v for k, v in pl.value}


def read_rdata(path) -> dict:
    """Objects stored in an .RData file, as nested RObj values."""
    buf = _open(path)
    if buf[:5] not in (b"RDX2\n", b"RDX3\n"):
        raise ValueError("not an RData file in XDR format")
    r = _Reader(buf[5:])
    if bytes(r.b[:2]) != b"X\n":
        raise ValueError("only XDR serialisation is supported")
    r.p = 2
    version = r.int()
    r.int(), r.int()
    if version == 3:
        n = r.int()
        r.p += n
    top = r.item()
    return {k: v for k, v in top.value}


def to_python(o):
    """RObj -> numpy array / pandas DataFrame / list / dict."""
    import pandas as pd

    if o is None or not isinstance(o, RObj):
        return o
    cls = o.attr.get("class")
    cls = cls.value if cls is not None else []
    if o.type == 19:
        names = o.attr.get("names")
        items = [to_python(x) for x in o.value]
        if "data.frame" in cls:
            return pd.DataFrame(dict(zip(names.value, items, strict=True)))
        return dict(zip(names.value, items, strict=True)) if names is not None else items
    v = o.value
    if o.type == 13 and "factor" in cls:
        levels = np.array(o.attr["levels"].value, dtype=object)
        codes = np.asarray(v)
        return pd.Categorical.from_codes(np.where(codes < 1, -1, codes - 1), categories=levels)
    if o.type == 10:
        out = v.astype(float)
        out[v == np.iinfo(np.int32).min] = np.nan
        return out
    if o.type == 13:
        if (v == np.iinfo(np.int32).min).any():
            out = v.astype(float)
            out[v == np.iinfo(np.int32).min] = np.nan
            return out
        return v
    if o.type == 14:
        if "Date" in cls:
            return pd.to_datetime(v, unit="D")
        if "POSIXct" in cls:
            tz = o.attr.get("tzone")
            tz = tz.value[0] if tz is not None and tz.value and tz.value[0] else "UTC"
            return pd.to_datetime(v, unit="s", utc=True).tz_convert(tz)
        return v
    if o.type == 16:
        return np.array(v, dtype=object)
    return v
