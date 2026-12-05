# arXiv LaTeX paper -- build via latexmk.
# Targets: pdf (default), watch, clean, arxiv, help
# Assumes a Unix-like shell (Linux/macOS/WSL) with latexmk installed.

MAIN    := main
LATEXMK := latexmk

.PHONY: all pdf watch clean arxiv help

all: pdf

## pdf: build $(MAIN).pdf (auto-runs bibtex/biber as needed)
pdf:
	$(LATEXMK) -pdf $(MAIN).tex

## watch: continuous preview rebuild on save
watch:
	$(LATEXMK) -pdf -pvc $(MAIN).tex

## clean: remove all build artifacts
clean:
	$(LATEXMK) -C
	rm -f $(MAIN).bbl
	rm -rf arxiv-submission arxiv-submission.tar.gz

## arxiv: produce arxiv-submission.tar.gz ready to upload
arxiv: pdf
	bash scripts/make_arxiv_submission.sh $(MAIN)

## help: list targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## //'
