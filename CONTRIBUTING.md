# Contributing to atomvine

Thanks for your interest in atomvine. Bug reports, fixes, tests, documentation and performance
work are all welcome. This guide covers the practical steps.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

You need Python 3.10 or newer, a C++17 compiler (GCC, Clang or MSVC) and CMake. The build uses
[scikit-build-core](https://scikit-build-core.readthedocs.io/) and
[nanobind](https://nanobind.readthedocs.io/); both are installed automatically by the build.

```bash
git clone https://github.com/PlayerPlanet/atomvine.git
cd atomvine
uv venv
uv pip install -e ".[test,pyvinecopulib]"
```

This compiles the C++ core and installs the package in editable mode together with the test
dependencies (pytest and SciPy) and pyvinecopulib, which the compatibility tests compare against.

After changing C++ code in `cpp/` or the bindings in `src/atomvine/_core.cpp`, re-run
`uv pip install -e ".[test,pyvinecopulib]"` to rebuild the extension.

## Running the tests

```bash
pytest
```

Tests live in `tests/`. Please add or update tests for every behaviour change or bug fix. A bug
fix should come with a test that fails without the fix.

The C++ core has runtime-dispatched AVX2 kernels and a portable fallback. If you touch the
kernels, make sure both code paths stay correct and give the same results within floating-point
tolerance.

## Code style

- **Python:** formatted and linted with [ruff](https://docs.astral.sh/ruff/). The configuration
  is in `pyproject.toml`.

  ```bash
  ruff check --fix .
  ruff format .
  ```

- **C++:** formatted with [clang-format](https://clang.llvm.org/docs/ClangFormat.html) using the
  `.clang-format` file in the repository root.

  ```bash
  clang-format -i cpp/include/atomvine/*.hpp cpp/src/*.cpp src/atomvine/*.cpp
  ```

The easiest way to run all checks is [pre-commit](https://pre-commit.com/):

```bash
uv pip install pre-commit
pre-commit install          # run the hooks on every commit
pre-commit run --all-files  # run them once on the whole repository
```

## Proposing changes

1. **Open an issue first for larger changes**, such as new features, API changes or new pair
   copula families, so we can agree on the approach before you invest time. Small fixes and
   documentation improvements can go straight to a pull request.
2. Fork the repository and create a branch from `main`.
3. Make your change, with tests. Keep pull requests focused on one topic.
4. Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
5. Make sure `pytest` passes and the code is formatted.
6. Open a pull request against `main` and fill in the template.

The public Python API mirrors [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib)
(`Bicop`, `Vinecop`, `FitControlsBicop`, `FitControlsVinecop`). Changes that make atomvine
diverge from that API should be discussed in an issue first.

### Performance changes

Speed is a main goal of atomvine, so performance pull requests are very welcome. Please include
in the pull request description:

- what you measured (for example, `Vinecop` selection on n observations in d dimensions),
- numbers before and after the change, ideally from the scripts in `benchmarks/`,
- your CPU, operating system, compiler and whether AVX2 was used,
- confirmation that results (log-likelihoods, fitted parameters) are unchanged, or an
  explanation of why they differ.

## Reporting bugs

Open an issue using the bug report form at
<https://github.com/PlayerPlanet/atomvine/issues/new/choose>. A good report includes:

- the atomvine version (`python -c "import atomvine; print(atomvine.__version__)"`),
  Python version and operating system,
- a minimal, self-contained code example that reproduces the problem (ideally with
  simulated data or a fixed random seed),
- what you expected and what happened, including the full traceback.

For questions and usage help, please use
[Discussions](https://github.com/PlayerPlanet/atomvine/discussions) instead of issues.

Do not report security vulnerabilities in public issues; see [SECURITY.md](SECURITY.md).
