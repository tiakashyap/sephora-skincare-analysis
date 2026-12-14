#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin="${SEPHORA_PYTHON:-.venv/bin/python}"
if [[ "$python_bin" != /* ]]; then
  python_bin="$PWD/$python_bin"
fi
export PYSPARK_PYTHON="$python_bin"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
export OPENBLAS_NUM_THREADS="${SEPHORA_BLAS_THREADS:-2}"
export VECLIB_MAXIMUM_THREADS="$OPENBLAS_NUM_THREADS"

"$python_bin" src/ingest.py "$@"

work=work
output=results
while [[ $# -gt 0 ]]; do
  case "$1" in
    --work) work="$2"; shift ;;
    --work=*) work="${1#*=}" ;;
    --output) output="$2"; shift ;;
    --output=*) output="${1#*=}" ;;
  esac
  shift
done
"$python_bin" src/analyze.py --work "$work" --output "$output"
