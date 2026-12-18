#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${here}/../../../../environment/release_env.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export NLTK_DATA="${NLTK_DATA:-${PROJECT_ROOT}/data/ruler/resources/nltk}"
exec "${PYTHON_BIN}" -u "${here}/rerun.py" run --gpus "${RULER_GPUS:-1}"
