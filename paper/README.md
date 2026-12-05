# atomvine: Fast Vine Copulas from Exponential-Family Pair Copulas with Tail Atoms

LaTeX source for the paper, scaffolded from
[`arxiv-latex-cookiecutter`](https://github.com/PlayerPlanet/arxiv-latex-cookiecutter).

- **Author:** Konsta Kiirikki (`konsta.kiirikki@aalto.fi`), Aalto University
- **arXiv category:** `stat.CO`
- **Bibliography backend:** `bibtex`

## Build

Requires a TeX distribution (TeX Live / MacTeX) with `latexmk`.

```bash
make            # build main.pdf
make watch      # rebuild on save (preview)
make clean      # remove build artifacts
```

## Submit to arXiv

```bash
make arxiv      # -> arxiv-submission.tar.gz
```

This compiles the paper (generating `main.bbl`), flattens `\input`s with
`latexpand` when available, bundles the `.bbl`, local `.sty`/`.cls` files, and
`figures/`, and writes `arxiv-submission.tar.gz`. Upload that tarball at
<https://arxiv.org/submit>.

The compiled `.bbl` is included so arXiv does not need to rerun the
bibliography tool — the most robust way to get citations to render there.

## Layout

```
main.tex            top-level document (title, structure, bibliography)
preamble.tex        packages, theorem environments, math macros
sections/           one file per section
figures/            figure assets
references.bib      bibliography
scripts/            arXiv submission bundler
.github/workflows/  CI that compiles the PDF on every push
```

## CI

`.github/workflows/build.yml` compiles `main.pdf` on every push and uploads it
as a build artifact. Pushing a tag like `v1` additionally attaches the PDF to a
GitHub Release.
