#!/usr/bin/env bash
# Build a self-contained arXiv submission tarball.
#
#   scripts/make_arxiv_submission.sh [main-basename]
#
# Produces arxiv-submission.tar.gz containing the (optionally flattened)
# source, the compiled .bbl, local .sty/.cls files, and figures -- everything
# arXiv's AutoTeX needs. Uses latexpand to inline \input/\include when it is
# available (recommended: `tlmgr install latexpand` or apt install texlive-extra-utils).
set -euo pipefail

MAIN="${1:-main}"
STAGE="arxiv-submission"
TARBALL="arxiv-submission.tar.gz"

echo ">> Building ${MAIN}.pdf to refresh .bbl / .aux ..."
latexmk -pdf "${MAIN}.tex" >/dev/null

if [[ ! -f "${MAIN}.bbl" ]]; then
  echo "WARNING: ${MAIN}.bbl was not produced. arXiv needs the .bbl for the"
  echo "         bibliography to render; check your bibliography setup."
fi

rm -rf "${STAGE}"
mkdir -p "${STAGE}"

if command -v latexpand >/dev/null 2>&1; then
  echo ">> Flattening source with latexpand ..."
  latexpand --empty-comments "${MAIN}.tex" > "${STAGE}/${MAIN}.tex"
else
  echo ">> latexpand not found; copying source tree without flattening."
  cp "${MAIN}.tex" "${STAGE}/"
  [[ -f preamble.tex ]] && cp preamble.tex "${STAGE}/"
  [[ -d sections ]] && cp -r sections "${STAGE}/"
fi

# Generated tables and macros. Always shipped: \inputrows reads them with the
# primitive \@@input, which latexpand does not inline.
[[ -d generated ]] && cp -r generated "${STAGE}/"

# Compiled bibliography + local styles/classes.
[[ -f "${MAIN}.bbl" ]] && cp "${MAIN}.bbl" "${STAGE}/"
shopt -s nullglob
for f in *.sty *.cls *.bst; do cp "$f" "${STAGE}/"; done
shopt -u nullglob

# Figures.
if [[ -d figures ]]; then
  mkdir -p "${STAGE}/figures"
  cp -r figures/. "${STAGE}/figures/" 2>/dev/null || true
  # Drop the placeholder so it is not shipped.
  rm -f "${STAGE}/figures/.gitkeep"
fi

echo ">> Packing ${TARBALL} ..."
tar --exclude='*.aux' --exclude='*.log' -czf "${TARBALL}" -C "${STAGE}" .

echo ""
echo "Wrote ${TARBALL} from ${STAGE}/"
echo "Upload it at https://arxiv.org/submit  (New Submission -> Upload files)."
