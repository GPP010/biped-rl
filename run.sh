#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prevent BLAS (OpenBLAS/MKL/Accelerate) thread contention with MuJoCo's C++ rollout pool on ARM & x86
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

find_python() {
    for cand in \
        "${PYTHON_BIN:-}" \
        python3.13 \
        python3.12 \
        /opt/homebrew/bin/python3.13 \
        /opt/homebrew/bin/python3.12 \
        /usr/local/bin/python3.13 \
        /usr/local/bin/python3.12 \
        python3
    do
        [ -n "${cand}" ] || continue
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
                echo "${cand}"
                return 0
            fi
        fi
    done
    return 1
}

if [ ! -x "${DIR}/.venv/bin/python" ]; then
    PY_BIN="$(find_python || true)"
    if [ -z "${PY_BIN}" ]; then
        echo "Error: Python 3.12+ is required (set PYTHON_BIN=/path/to/python3.12 or install it)." >&2
        exit 1
    fi
    echo "Creating virtual environment with ${PY_BIN} and installing dependencies..."
    "${PY_BIN}" -m venv "${DIR}/.venv"
    "${DIR}/.venv/bin/pip" install --upgrade pip
    "${DIR}/.venv/bin/pip" install -r "${DIR}/requirements.txt"
fi

exec "${DIR}/.venv/bin/python" "${DIR}/main.py" "$@"
