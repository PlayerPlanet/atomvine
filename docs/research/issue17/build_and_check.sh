#!/usr/bin/env bash
# Reproduce the issue #17 research prototype build and checks.
#
# Usage:
#   PYVINECOPULIB=/path/to/external/pyvinecopulib \
#   ATOM_VENV=/path/to/venv ./docs/research/issue17/build_and_check.sh
#
# The prototype requires Eigen and Boost headers and a Python >= 3.11
# environment with: scikit-build-core, nanobind, libclang==18.*, numpy,
# matplotlib, networkx, array_api_compat, ninja, pytest, scipy.
set -euo pipefail

PYVINECOPULIB=${PYVINECOPULIB:?set PYVINECOPULIB to the pyvinecopulib fork checkout}
ATOM_VENV=${ATOM_VENV:?set ATOM_VENV to the Python environment}
PYTHON=${PYTHON:-$ATOM_VENV/bin/python}
JOBS=${JOBS:-8}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$PYVINECOPULIB"
git submodule update --init --recursive
EIGEN3_INCLUDE_DIR=${EIGEN3_INCLUDE_DIR:-/usr/include/eigen3} \
Boost_INCLUDE_DIRS=${Boost_INCLUDE_DIRS:-/usr/include} \
CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" \
  uv pip install --python "$PYTHON" -e . --no-build-isolation

# The document generator's libclang prints harmless intrinsic-header errors;
# the build succeeds as long as the extension links.
"$PYTHON" "$SCRIPT_DIR/parity_atoms8.py" \
  --output "$SCRIPT_DIR/parity_results.json"
"$PYTHON" "$SCRIPT_DIR/parity_atoms8.py" --generic-atomvine \
  --output "$SCRIPT_DIR/parity_results_generic.json"
"$PYTHON" "$SCRIPT_DIR/benchmark_atoms8_vs_tll.py" \
  --n-eval 100000 --fit-repeats 5 --eval-repeats 5 \
  --output "$SCRIPT_DIR/benchmark_results.json"
