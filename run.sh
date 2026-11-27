#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Evita contención entre BLAS (OpenBLAS/MKL/Accelerate) y el pool C++ de MuJoCo en ARM y x86
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

if [ ! -x "${DIR}/.venv/bin/python" ]; then
    echo "Creando entorno virtual e instalando dependencias..."
    python3 -m venv "${DIR}/.venv"
    "${DIR}/.venv/bin/pip" install --upgrade pip
    "${DIR}/.venv/bin/pip" install -r "${DIR}/requirements.txt"
fi

exec "${DIR}/.venv/bin/python" "${DIR}/main.py" "$@"
