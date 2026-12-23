"""Rebuild the lost sink4 prototype from archived opencode session transcripts.

    python research/sink4/recover/recover.py ARCHIVE_DIR OUT_DIR

ARCHIVE_DIR holds the session JSON files (``{"data": {"info": ..., "messages": [...]}}``) of
aboat boat b19a173da. Nothing in it is modified. OUT_DIR receives

    lineages/<worktree>/<path>          final reconstructed state of each fully known file
    lineages/<worktree>/<path>.partial  files seen only in part; unseen lines are marked
    versions/<worktree>/<path>/NNN_*    every observed or produced version, with its source
    manifest.json                       per file: history, completeness, missing ranges, checks

How it works. Each session ran in one worktree (``/tmp/boats/b19a173da/work/<group>/<agent>/repo``);
a worktree is a *lineage* and its files evolve independently of other worktrees. All tool calls
of all sessions are put in timestamp order and replayed per lineage:

* ``read`` output (``N: text`` lines) and simple ``cat``/``head``/``sed -n`` shell output are
  *observations*: a full read sets the file; a partial one fills lines of an unknown file or is
  compared, line by line, with the replayed state (a mismatch is reported, never papered over).
* ``write`` replaces the file; ``edit`` is an exact old/new string replacement (``replaceAll``
  honoured; failed or errored tool calls are skipped).
* Shell commands are interpreted only for what can change repository files: ``cd``,
  ``python3 - <<'TAG'`` heredocs (run in a throwaway sandbox holding the lineage's known files;
  their stdout is compared with the transcript), ``cat >``/``cat >>`` heredocs and ``sed -i``
  substitutions. A ``cd`` into a directory that did not exist on the boat fails, and the rest of
  that ``&&`` chain is skipped, as bash did.

Only paths under ``research/`` are reconstructed. No code is invented: a file that was never seen
whole is written as ``.partial`` with ``# !!! MISSING lines a-b`` markers.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

BOAT_WORK = "/tmp/boats/b19a173da/work/"
KEEP_PREFIX = "research/"
FORBIDDEN_IN_PATCH = re.compile(r"\b(subprocess|os\.system|shutil|socket|urllib|requests|rmtree)\b")


# --------------------------------------------------------------------------------------------
# events


@dataclass
class Event:
    ts: int
    session: str
    msg: str
    tool: str
    index: int  # tool call ordinal within the session
    status: str
    inp: dict
    out: str


def load_events(archive: Path) -> tuple[list[Event], dict[str, dict]]:
    events, infos = [], {}
    for f in sorted(archive.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))["data"]
        sid = d["info"]["id"]
        infos[sid] = d["info"]
        k = 0
        for m in d["messages"]:
            if m.get("type") != "assistant":
                continue
            for c in m.get("content") or []:
                if c.get("type") != "tool":
                    continue
                k += 1
                st = c.get("state") or {}
                out = "".join(x.get("text", "") for x in (st.get("content") or []))
                ts = (c.get("time") or {}).get("created") or m["time"]["created"]
                events.append(
                    Event(ts, sid, m["id"], c.get("name", ""), k, st.get("status", ""),
                          st.get("input") or {}, out)
                )
    events.sort(key=lambda e: (e.ts, e.session, e.index))
    return events, infos


def split_path(path: str, cwd: str) -> tuple[str, str] | None:
    """(lineage, repo-relative path) for an absolute or cwd-relative boat path."""
    if not path.startswith("/"):
        path = os.path.normpath(os.path.join(cwd, path)).replace("\\", "/")
    if not path.startswith(BOAT_WORK):
        return None
    rest = path[len(BOAT_WORK):]
    m = re.match(r"(.+?/repo)(?:/(.*))?$", rest)
    if not m:
        return None
    return m.group(1)[: -len("/repo")], (m.group(2) or "")


# --------------------------------------------------------------------------------------------
# file state


@dataclass
class FileState:
    text: str | None = None  # full content when known
    lines: dict[int, str] = field(default_factory=dict)  # 1-based, when only partly known
    total: int | None = None  # number of lines, when known (wc -l, listings)
    size: int | None = None  # bytes, from an `ls -l` listing
    history: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    nversions: int = 0

    def known(self) -> bool:
        return self.text is not None


def parse_read_output(out: str) -> tuple[int, int, dict[int, str]] | None:
    first, _, body = out.partition("\n")
    m = re.match(r"Read file .*?, lines (\d+)-(\d+)\s*$", first)
    if not m:
        if re.match(r"Read file .*?, 0 lines\s*$", first):
            return 1, 0, {}
        return None
    lines = {}
    for ln in body.split("\n"):
        mm = re.match(r"^(\d+): ?(.*)$", ln, re.S)
        if mm:
            lines[int(mm.group(1))] = mm.group(2)
    return int(m.group(1)), int(m.group(2)), lines


def text_lines(text: str) -> list[str]:
    if text == "":
        return []
    return text.split("\n")[:-1] if text.endswith("\n") else text.split("\n")


# --------------------------------------------------------------------------------------------
# the replay


class Replay:
    def __init__(self, out_dir: Path):
        self.out = out_dir
        self.files: dict[tuple[str, str], FileState] = {}
        self.listed: dict[tuple[str, str], set[str]] = {}
        self.worktrees: set[str] = set()  # lineages that existed on the boat
        self.log: list[str] = []

    # ---- helpers
    def fs(self, key) -> FileState:
        return self.files.setdefault(key, FileState())

    def src(self, e: Event, kind: str, **extra) -> dict:
        return dict(ts=e.ts, session=e.session, msg=e.msg, tool=e.tool, call=e.index, kind=kind,
                    **extra)

    def save_version(self, key, e: Event, kind: str, text: str):
        st = self.fs(key)
        st.nversions += 1
        lineage, rel = key
        p = self.out / "versions" / lineage / rel / (
            f"{st.nversions:03d}_{e.ts}_{e.session[4:12]}_{e.tool}{e.index}_{kind}.txt")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")

    def set_text(self, key, e: Event, kind: str, text: str, **extra):
        st = self.fs(key)
        st.text = text
        st.lines = {}
        st.total = len(text_lines(text))
        st.history.append(self.src(e, kind, lines=st.total, **extra))
        self.save_version(key, e, kind, text)

    # ---- observations
    def observe(self, key, e: Event, a: int, b: int, lines: dict[int, str], full: bool, how: str):
        st = self.fs(key)
        if full:
            text = "".join(lines[i] + "\n" for i in range(1, b + 1)) if b else ""
            if st.known() and st.text != text:
                diff = list(difflib.unified_diff(text_lines(st.text), text_lines(text), lineterm="",
                                                 n=1))
                st.checks.append(self.src(e, "full-read-mismatch", how=how, diff=diff[:60]))
                self.log.append(f"MISMATCH {key} full read at {e.ts} differs from replay")
            elif st.known():
                st.checks.append(self.src(e, "full-read-match", how=how))
                return
            self.set_text(key, e, "read-full", text, how=how)
            return
        if st.known():
            have = text_lines(st.text)
            bad = [i for i in range(a, b + 1) if i in lines
                   and (i > len(have) or have[i - 1].rstrip() != lines[i].rstrip())]
            st.checks.append(self.src(e, "partial-read-" + ("match" if not bad else "MISMATCH"),
                                      how=how, range=[a, b], bad_lines=bad[:20]))
            if bad:
                self.log.append(f"MISMATCH {key} lines {bad[:5]} at {e.ts} ({how})")
        else:
            st.lines.update(lines)
            st.history.append(self.src(e, "read-partial", how=how, range=[a, b]))
            self.save_version(key, e, f"partial{a}-{b}",
                              "".join(f"{i}: {lines[i]}\n" for i in sorted(lines)))

    # ---- mutations
    def edit(self, key, e: Event):
        st = self.fs(key)
        old, new = e.inp.get("oldString", ""), e.inp.get("newString", "")
        if e.status != "completed" or re.match(r"(?i)error", e.out.strip()):
            st.history.append(self.src(e, "edit-skipped-failed-call"))
            return
        if not st.known():
            st.history.append(self.src(e, "edit-UNAPPLIED-file-unknown"))
            self.log.append(f"UNAPPLIED edit on unknown {key} at {e.ts}")
            return
        n = st.text.count(old)
        if n == 0:
            st.history.append(self.src(e, "edit-UNAPPLIED-old-not-found"))
            self.log.append(f"UNAPPLIED edit {key} at {e.ts}: oldString not found")
            return
        if n > 1 and not e.inp.get("replaceAll"):
            self.log.append(f"WARNING edit {key} at {e.ts}: oldString occurs {n}x; first replaced")
            text = st.text.replace(old, new, 1)
        else:
            text = st.text.replace(old, new)
        self.set_text(key, e, "edit", text, occurrences=n)

    def run_patch(self, lineage: str, cwd_rel: str, body: str, e: Event, recorded: str):
        """Run a `python3 - <<EOF` patch script against the lineage's known files."""
        if FORBIDDEN_IN_PATCH.search(body):
            self.log.append(f"REFUSED patch at {e.ts}: uses a forbidden module")
            return
        body = body.replace(BOAT_WORK + lineage + "/repo", "{ROOT}")
        known = {rel: st.text for (lin, rel), st in self.files.items()
                 if lin == lineage and st.known() and rel}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in known.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8", newline="\n")
            cwd = root / cwd_rel
            cwd.mkdir(parents=True, exist_ok=True)
            body = body.replace("{ROOT}", root.as_posix())
            r = subprocess.run([sys.executable, "-I", "-"], input=body, cwd=cwd, text=True,
                               capture_output=True, encoding="utf-8", timeout=120)
            stdout = r.stdout
            changed = []
            for p in root.rglob("*"):
                if p.is_file():
                    rel = p.relative_to(root).as_posix()
                    text = p.read_text(encoding="utf-8")
                    if known.get(rel) != text:
                        changed.append(rel)
                        self.set_text((lineage, rel), e, "shell-python-patch", text,
                                      returncode=r.returncode)
        ok_out = stdout.strip() == "" or stdout.strip() in recorded
        rec = dict(ts=e.ts, call=e.index, session=e.session, cwd=cwd_rel, changed=changed,
                   returncode=r.returncode, stdout_matches_transcript=ok_out,
                   stderr=r.stderr[-400:])
        if r.returncode != 0 or not ok_out:
            self.log.append(f"PATCH-CHECK {e.session[4:12]}#{e.index}: rc={r.returncode} "
                            f"stdout_in_transcript={ok_out} stderr={r.stderr[-200:]!r}")
        for rel in changed or ["<none>"]:
            if rel != "<none>":
                self.fs((lineage, rel)).checks.append(dict(kind="patch-run", **rec))
        if not changed:
            self.log.append(f"PATCH-NOOP {e.session[4:12]}#{e.index} in {lineage}/{cwd_rel}")

    def sed_i(self, key, expr: str, e: Event):
        st = self.fs(key)
        m = re.fullmatch(r"s(.)(.*?)(?<!\\)\1(.*?)(?<!\\)\1(g?)", expr, re.S)
        if not m or not st.known():
            self.log.append(f"UNAPPLIED sed -i {expr!r} on {key}")
            return
        pat = bre_to_python(m.group(2))
        rep = m.group(3).replace("\\/", "/").replace("\\|", "|").replace("\\", "\\\\")
        rep = rep.replace("&", r"\g<0>")
        lines = text_lines(st.text)
        cnt = 0 if m.group(4) else 1
        new = [re.sub(pat, rep, ln, count=cnt) for ln in lines]
        text = "\n".join(new) + ("\n" if st.text.endswith("\n") else "")
        if text == st.text:
            self.log.append(f"NOOP sed -i {expr!r} on {key} at {e.ts}")
        self.set_text(key, e, "shell-sed-i", text, expr=expr)

    # ---- dispatch
    def handle(self, e: Event, cwd0: str):
        name = e.tool
        if name in ("read", "write", "edit"):
            sp = split_path(e.inp.get("path", "") or e.inp.get("filePath", ""), cwd0)
            if not sp:
                return
            lineage, rel = sp
            key = (lineage, rel)
            if name == "read":
                if e.out.startswith("Read directory"):
                    entries = e.out.split("\n")[1:]
                    self.listed.setdefault(key, set()).update(x for x in entries if x)
                    return
                if not rel.startswith(KEEP_PREFIX):
                    return
                parsed = parse_read_output(e.out)
                if parsed is None:
                    return
                a, b, lines = parsed
                trunc = "(File has more lines" in e.out
                full = a == 1 and not e.inp.get("limit") and not trunc
                if full and b and len(lines) != b:
                    full = False
                self.observe(key, e, a, b, lines, full, "read")
            elif not rel.startswith(KEEP_PREFIX):
                return
            elif name == "write":
                if e.status == "completed":
                    self.set_text(key, e, "write", e.inp.get("content", ""))
            else:
                self.edit(key, e)
        elif name in ("shell", "bash", "execute"):
            cmd = e.inp.get("command", "")
            self.shell(cmd, e.inp.get("workdir") or cwd0, e)

    def shell(self, cmd: str, cwd: str, e: Event):
        lines = cmd.split("\n")
        i = 0
        chain_ok = True
        while i < len(lines):
            line = lines[i]
            heredoc = re.search(r"<<-?\s*'?\"?(\w+)'?\"?\s*$", line)
            body = None
            if heredoc:
                tag = heredoc.group(1)
                j = i + 1
                while j < len(lines) and lines[j] != tag:
                    j += 1
                body = "\n".join(lines[i + 1: j]) + "\n"
                nxt = j + 1
            else:
                nxt = i + 1
            # interpret the && chain on this line
            segs = split_chain(line)
            chain_ok = True
            for s in segs:
                if not chain_ok:
                    break
                if s.startswith("cd "):
                    target = shlex.split(s)[1]
                    newcwd = target if target.startswith("/") else os.path.normpath(
                        os.path.join(cwd, target)).replace("\\", "/")
                    sp = split_path(newcwd, "/")
                    if sp and not self.dir_existed(sp):
                        chain_ok = False  # bash: cd failed, rest of the chain skipped
                        self.log.append(f"cd-failed {e.session[4:12]}#{e.index}: {target}")
                    else:
                        cwd = newcwd
                elif re.match(r"python3? - <<", s) and body is not None:
                    sp = split_path(cwd, "/")
                    if sp and self.lineage_known(sp[0]):
                        self.run_patch(sp[0], sp[1], body, e, e.out)
                elif re.match(r"cat >>? ", s) and body is not None:
                    target = re.match(r"cat (>>?) (\S+)", s)
                    sp = split_path(target.group(2), cwd)
                    if sp and sp[1].startswith(KEEP_PREFIX):
                        st = self.fs(sp)
                        if target.group(1) == ">>" and st.known():
                            self.set_text(sp, e, "shell-cat-append", st.text + body)
                        else:
                            self.set_text(sp, e, "shell-cat-write", body)
                elif s.startswith("sed -i"):
                    parts = shlex.split(s)
                    sp = split_path(parts[-1], cwd)
                    if sp and sp[1].startswith(KEEP_PREFIX):
                        self.sed_i(sp, parts[2], e)
            i = nxt
        self.shell_observations(cmd, cwd, e)

    def shell_observations(self, cmd: str, cwd: str, e: Event):
        """cat / head -N / sed -n 'a,bp' outputs of single-line read-only commands."""
        if "\n" in cmd.strip() or "<<" in cmd:
            return
        out = e.out
        if "Command timed out" in out or "Exit code" in out:
            return
        segs = split_chain(cmd)
        cur = cwd
        reads = []  # (kind, path, n) in order; echo literals separate outputs
        for s in segs:
            if s.startswith("cd "):
                t = shlex.split(s)[1]
                cur = t if t.startswith("/") else os.path.normpath(os.path.join(cur, t)).replace(
                    "\\", "/")
                continue
            m = re.fullmatch(r"cat (\S+)(?: \| head -(\d+))?", s)
            if m:
                reads.append(("cat", m.group(1), int(m.group(2)) if m.group(2) else None, cur))
                continue
            m = re.fullmatch(r"head -(\d+) (\S+)", s)
            if m:
                reads.append(("cat", m.group(2), int(m.group(1)), cur))
                continue
            m = re.fullmatch(r"sed -n '(\d+),(\d+)p' (\S+)", s)
            if m:
                reads.append(("sed", m.group(3), (int(m.group(1)), int(m.group(2))), cur))
                continue
            m = re.fullmatch(r"echo \"?([^\"]*)\"?", s)
            if m:
                reads.append(("echo", m.group(1), None, cur))
                continue
            reads.append(("other", s, None, cur))
        if not any(r[0] in ("cat", "sed") for r in reads):
            return
        # split the output at echo markers; only segments made of cat/sed between markers count
        chunks, buf = [], []
        markers = [r[1] for r in reads if r[0] == "echo"]
        for ln in out.split("\n"):
            ln = ln.removesuffix("\r")  # csv files written with CRLF; the size check knows
            if markers and ln == markers[0]:
                chunks.append(buf)
                buf = []
                markers.pop(0)
            else:
                buf.append(ln)
        chunks.append(buf)
        groups, g = [], []
        for r in reads:
            if r[0] == "echo":
                groups.append(g)
                g = []
            else:
                g.append(r)
        groups.append(g)
        if len(groups) != len(chunks):
            return
        for grp, chunk in zip(groups, chunks):
            while chunk and chunk[-1] == "":
                chunk = chunk[:-1]
            if len(grp) == 1 and grp[0][0] in ("cat", "sed"):
                kind, path, arg, c = grp[0]
            elif grp and grp[-1][0] == "cat" and grp[-1][2]:
                kind, path, arg, c = grp[-1]  # head -N at the end: last N lines are the file
                chunk = chunk[-arg:] if len(chunk) >= arg else []
            else:
                continue
            sp = split_path(path, c)
            if not sp or not sp[1].startswith(KEEP_PREFIX) or not chunk:
                continue
            if kind == "sed":
                a, b = arg
                lines = {a + k: t for k, t in enumerate(chunk)}
                self.observe(sp, e, a, a + len(chunk) - 1, lines, False, f"sed -n {a},{b}p")
            elif arg is None:
                lines = {k + 1: t for k, t in enumerate(chunk)}
                self.observe(sp, e, 1, len(chunk), lines, True, "cat")
            else:
                lines = {k + 1: t for k, t in enumerate(chunk)}
                full = len(chunk) < arg  # head returned fewer lines than asked: whole file
                self.observe(sp, e, 1, len(chunk), lines, full, f"head -{arg}")

    def dir_existed(self, sp: tuple[str, str]) -> bool:
        return sp[0] in self.worktrees

    def lineage_known(self, lineage: str) -> bool:
        return any(k[0] == lineage for k in self.files)

    # ---- listings (find output / wc -l) give the inventory and line counts
    def inventory(self, e: Event, cwd: str):
        if e.tool not in ("shell", "bash"):
            return
        # `ls -la DIR...` listings: byte sizes, an independent check of reconstructed files
        lsdir = None
        for ln in e.out.split("\n"):
            m = re.fullmatch(r"(\S+):", ln.strip())
            if m:
                lsdir = m.group(1)
                continue
            m = re.match(r"-[rwx-]{9}\s+\d+\s+.+?\s+(\d+)\s+\w{3}\s+\d+\s+[\d:]+\s+(\S+)$", ln)
            if m and lsdir is not None:
                sp = split_path(f"{lsdir.rstrip('/')}/{m.group(2)}", e.inp.get("workdir") or cwd)
                if sp and sp[1].startswith(KEEP_PREFIX):
                    self.fs(sp).size = int(m.group(1))
        for ln in e.out.split("\n"):
            ln = ln.strip()
            m = re.fullmatch(r"(\d+) (\S+)", ln)
            if m and not m.group(2).endswith("total"):
                sp = split_path(m.group(2), e.inp.get("workdir") or cwd)
                if sp and sp[1].startswith(KEEP_PREFIX) and "." in sp[1].rsplit("/", 1)[-1]:
                    st = self.fs(sp)
                    if "wc -l" in e.inp.get("command", ""):
                        st.total = st.total if st.known() else int(m.group(1))
                continue
            if re.fullmatch(re.escape(BOAT_WORK) + r"[\w./-]+", ln) and "__pycache__" not in ln:
                sp = split_path(ln, "/")
                if sp and sp[1].startswith(KEEP_PREFIX) and "." in sp[1].rsplit("/", 1)[-1]:
                    self.fs(sp)

    # ---- output
    def write_out(self):
        manifest = {}
        for (lineage, rel), st in sorted(self.files.items()):
            if not rel.startswith(KEEP_PREFIX) or rel.endswith("/"):
                continue
            base = self.out / "lineages" / lineage / rel
            base.parent.mkdir(parents=True, exist_ok=True)
            entry = dict(lineage=lineage, path=rel, history=st.history, checks=st.checks,
                         size_listed=st.size)
            if st.known():
                base.write_text(st.text, encoding="utf-8", newline="\n")
                entry["completeness"] = "complete"
                entry["lines"] = len(text_lines(st.text))
            elif st.lines:
                total = st.total or max(st.lines)
                missing = ranges([i for i in range(1, total + 1) if i not in st.lines])
                entry.update(completeness="partial", lines_known=len(st.lines), total=total,
                             missing_ranges=missing)
                body, i = [], 1
                while i <= total:
                    if i in st.lines:
                        body.append(st.lines[i])
                        i += 1
                    else:
                        r = next(r for r in missing if r[0] == i)
                        body.append(f"# !!! MISSING lines {r[0]}-{r[1]} (never shown in the "
                                    "transcripts)")
                        i = r[1] + 1
                (base.parent / (base.name + ".partial")).write_text("\n".join(body) + "\n",
                                                                     encoding="utf-8")
            elif st.total == 0:
                # `wc -l` printed 0 and nothing else was ever shown: an empty file (the
                # listings with sizes show 0 bytes for the package __init__.py files)
                base.write_text("", encoding="utf-8")
                entry.update(completeness="complete-empty", lines=0)
            else:
                entry.update(completeness="missing", total=st.total)
            manifest[f"{lineage}/{rel}"] = entry
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (self.out / "replay.log").write_text("\n".join(self.log) + "\n", encoding="utf-8")
        return manifest


# --------------------------------------------------------------------------------------------
# export into the atomvine layout

# The prototype was copied (untracked, mtimes of 2026-12-07) into the three sink worktrees, which
# only read it; the copies are merged and must agree wherever two of them were seen.
PROTO_LINEAGES = ["sink/dsflash", "sink/dspro", "sink/minimax"]
# C++ racers: the primary port (passed parity, fastest) and the alternatives kept whole.
CPP_PRIMARY = ("sink/dsflash", "cpp")
CPP_ALTS = {"sink/dspro": "cpp_alt/daa405e9"}  # sink/minimax wrote no C++ (quota error)
# FP4 non-finite fixes: three agents, three separate worktrees, three independent variants of
# the same change to grid.py. They never reached the sink worktrees, so they are kept apart.
NONFINITE = {"runs/t3_nan/dsflash": "daa4b106", "runs/t3_nan/dspro": "daa47791",
             "runs/t3_nan/minimax": "daa418d6"}

# Relocation from research/{fp4,sink4_cpp} to research/sink4/{fp4,cpp,cpp_alt/...}: module
# paths and repository-root depths only. Each (old, new) must occur exactly once.
_FP4 = ("from research.fp4", "from research.sink4.fp4")
RELOCATE = {
    "fp4/cases.py": [("ROOT = Path(__file__).resolve().parents[2]",
                      "ROOT = Path(__file__).resolve().parents[3]")],
    "fp4/tests/test_family.py": [("from research.fp4 import", "from research.sink4.fp4 import"),
                                 ("from research.fp4.grid", "from research.sink4.fp4.grid")],
    "fp4/tests/test_fp4.py": [_FP4],
    "cpp/bench_kl.py": [
        ("parents[2]", "parents[3]"), _FP4,
        ('PROTO_SUMMARY = ROOT / "research" / "fp4" / "results" / "kl_summary.csv"',
         'PROTO_SUMMARY = ROOT / "research" / "sink4" / "results" / "kl_summary.csv"')],
    "cpp/bench_speed.py": [("parents[2]", "parents[3]"), _FP4],
    "cpp/tests/test_parity.py": [("parents[3]", "parents[4]"), _FP4],
    "cpp/tests/test_robustness.py": [("parents[3]", "parents[4]")],
    "cpp_alt/daa405e9/bench_kl.py": [
        ("parents[2]", "parents[4]"), _FP4,
        ('HERE.parent / "fp4" / "results" / "kl_summary.csv"',
         'HERE.parents[1] / "results" / "kl_summary.csv"')],
    "cpp_alt/daa405e9/tests/test_parity.py": [_FP4],
}
for _agent, _test in (("dsflash", "test_grid_nonfinite"), ("minimax", "test_grid_nonfinite"),
                      ("dspro", "test_grid_nan")):
    RELOCATE[f"variants/nonfinite/{_agent}/tests/{_test}.py"] = [
        ("from research.fp4.grid", f"from research.sink4.variants.nonfinite.{_agent}.grid")]


def export(manifest: dict, rec: Path, dest: Path) -> list[dict]:
    """Copy reconstructed files to dest (= research/sink4); returns the provenance table."""
    lin = rec / "lineages"
    rows = []

    def put(src_key: str, target: str, text: str, status: str, note: str = ""):
        out = dest / target
        out.parent.mkdir(parents=True, exist_ok=True)
        for old, new in RELOCATE.get(target, []):
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"relocation {target}: {old!r} occurs {n} times")
            text = text.replace(old, new)
        out.write_text(text, encoding="utf-8", newline="\n")
        m = manifest.get(src_key, {})
        sessions = sorted({h["session"] for h in m.get("history", [])})
        rows.append(dict(target=target, source=src_key, status=status, sessions=sessions,
                         events=len(m.get("history", [])), note=note,
                         relocated=bool(RELOCATE.get(target))))

    # prototype + its results
    rels = sorted({k.partition("/research/")[2] for k in manifest
                   if k.partition("/research/")[0] in PROTO_LINEAGES
                   and k.partition("/research/")[2].startswith("fp4/")})
    for r in rels:
        rel = "research/" + r
        cands = {lg: manifest.get(f"{lg}/{rel}") for lg in PROTO_LINEAGES}
        full = {lg: (lin / lg / rel).read_text(encoding="utf-8") for lg, m in cands.items()
                if m and m["completeness"].startswith("complete")}
        if len(set(full.values())) > 1:
            raise SystemExit(f"prototype copies disagree: {rel}")
        sub = r[len("fp4/"):]
        target = sub if sub.startswith("results/") else "fp4/" + sub
        sizes = {m["size_listed"] for m in cands.values() if m and m.get("size_listed") is not None}
        size_note = ""
        if full and sizes:
            size_note = "; " + size_check(next(iter(full.values())), sizes, rel)
        if full:
            lg = max(full, key=lambda g: len(cands[g]["history"]))
            status = "complete" if cands[lg]["completeness"] == "complete" else "complete (empty)"
            put(f"{lg}/{rel}", target, full[lg], status,
                f"identical in {len(full)} worktree(s): " + ", ".join(sorted(full)) + size_note)
            continue
        parts = {lg: m for lg, m in cands.items() if m and m["completeness"] == "partial"}
        if parts:
            lg, m = max(parts.items(), key=lambda kv: kv[1]["lines_known"])
            text = (lin / lg / (rel + ".partial")).read_text(encoding="utf-8")
            if not m["missing_ranges"] and sizes and size_check(text, sizes, rel, strict=False):
                # e.g. `head -40` of a 40-line file: the byte size proves nothing follows
                put(f"{lg}/{rel}", target, text, "complete",
                    f"{m['lines_known']} lines shown by head; "
                    + size_check(text, sizes, rel) + ", so nothing is missing")
                continue
            if m["missing_ranges"]:
                note = f"missing lines {m['missing_ranges']} of >= {m['total']}"
            else:
                note = (f"only lines 1-{m['lines_known']} shown; the file had "
                        f"{'/'.join(map(str, sizes)) or 'an unknown number of'} bytes")
                text += f"# !!! MISSING everything after line {m['lines_known']} ({note})\n"
            put(f"{lg}/{rel}", target + ".partial", text, "partial", note)
            continue
        rows.append(dict(target=target, source="-", status="missing", sessions=[], events=0,
                         note="listed on the boat, contents never shown", relocated=False))

    # C++ ports and the non-finite variants
    def tree(lineage: str, prefix: str, target_root: str, keep=lambda r: True):
        for key, m in sorted(manifest.items()):
            lg, _, rel = key.partition("/research/")
            if lg != lineage or not rel.startswith(prefix) or not keep(rel[len(prefix):]):
                continue
            target = f"{target_root}/{rel[len(prefix):]}"
            if m["completeness"] == "complete":
                put(key, target, (lin / lineage / "research" / rel).read_text(encoding="utf-8"),
                    "complete")
            else:
                rows.append(dict(target=target, source=key, status=m["completeness"],
                                 sessions=[], events=0, note="", relocated=False))

    tree(CPP_PRIMARY[0], "sink4_cpp/", CPP_PRIMARY[1])
    for lg, t in CPP_ALTS.items():
        tree(lg, "sink4_cpp/", t)
    for lg in NONFINITE:
        tree(lg, "fp4/", f"variants/nonfinite/{lg.rsplit('/', 1)[1]}",
             lambda r: r == "grid.py" or r.startswith("tests/test_grid_"))
    (dest / "recover" / "provenance.json").write_text(json.dumps(rows, indent=1) + "\n",
                                                      encoding="utf-8", newline="\n")
    return rows


def size_check(text: str, sizes: set[int], rel: str, strict: bool = True) -> str:
    """Compare a reconstruction with the byte size from `ls -l` (LF or CRLF line ends)."""
    lf = len(text.encode("utf-8"))
    crlf = lf + text.count("\n")
    if sizes == {lf}:
        return f"byte size {lf} matches ls -l"
    if sizes == {crlf}:
        return f"byte size matches ls -l with CRLF line ends ({crlf}; stored here with LF)"
    if strict:
        raise SystemExit(f"{rel}: {lf} bytes reconstructed (LF), ls -l said {sizes}")
    return ""


def split_chain(line: str) -> list[str]:
    """Split a shell line at && and ; outside quotes."""
    segs, buf, q, i = [], [], None, 0
    while i < len(line):
        c = line[i]
        if q:
            if c == q:
                q = None
            elif c == "\\" and q == '"' and i + 1 < len(line):
                buf.append(c)
                i += 1
                c = line[i]
        elif c in "'\"":
            q = c
        elif line.startswith("&&", i) or c == ";":
            segs.append("".join(buf).strip())
            buf = []
            i += 2 if c == "&" else 1
            continue
        buf.append(c)
        i += 1
    segs.append("".join(buf).strip())
    return [s for s in segs if s]


def ranges(xs: list[int]) -> list[list[int]]:
    out = []
    for x in xs:
        if out and out[-1][1] == x - 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def bre_to_python(p: str) -> str:
    """POSIX basic regex (as GNU sed reads it) to a Python pattern."""
    out, i = [], 0
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p):
            n = p[i + 1]
            out.append({"(": "(", ")": ")", "{": "{", "}": "}", "|": "|", "+": "+", "?": "?"}.get(
                n, re.escape(n)))
            i += 2
            continue
        out.append(re.escape(c) if c in "(){}|+?" else c)
        i += 1
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--export", type=Path, metavar="SINK4_DIR",
                    help="also copy the result into this research/sink4 directory")
    a = ap.parse_args()
    events, infos = load_events(a.archive)
    rp = Replay(a.out)
    for info in infos.values():
        sp = split_path(info.get("location", {}).get("directory", "") + "/", "/")
        if sp:
            rp.worktrees.add(sp[0])
    for e in events:
        cwd = infos[e.session].get("location", {}).get("directory", "/")
        rp.inventory(e, cwd)
        rp.handle(e, cwd)
    manifest = rp.write_out()
    width = max(len(k) for k in manifest)
    for k, v in manifest.items():
        extra = v.get("missing_ranges") or v.get("lines") or ""
        print(f"{k:{width}s}  {v['completeness']:9s}  {extra}")
    print(f"\n{len(rp.log)} replay notes in {a.out / 'replay.log'}")
    if a.export:
        rows = export(manifest, a.out, a.export)
        print(f"\nexported {sum(r['status'] != 'missing' for r in rows)} files to {a.export}")
        for r in rows:
            print(f"  {r['target']:48s} {r['status']:17s} {r['note']}")


if __name__ == "__main__":
    main()
