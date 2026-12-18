#!/bin/bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)/environment/release_env.sh"
source "${PROJECT_ROOT}/environment/jobs/reproducibility_env.sh"
set -e

if [ $# -ne 5 ]; then
    echo "Usage: $0 <model_name> <benchmark_name> <pattern_path> <budget_id> <pattern_id>"
    exit 1
fi

GPUS="${RULER_GPUS:-8}"
project_root="${PROJECT_ROOT}"
ruler_root="${project_root}/benchmark/ruler"
method_root="${ruler_root}/llama3.1/distance_kv_pattern/prequery"
data_root="${project_root}/data/ruler/llama3.1"
budget_id="$4"
pattern_id="$5"
run_root="${method_root}/runs/budget_${budget_id}/${pattern_id}"
ROOT_DIR="${run_root}/results"
export PYTHONPATH="${method_root}:${ruler_root}/scripts:${project_root}/distance_kv_pattern/src"
export DISTANCE_KV_PATTERN_PATH="$3"
python_bin="${PYTHON_BIN}"
BATCH_SIZE=1
cd /tmp

source "${ruler_root}/scripts/config_models.sh"
MODEL_NAME=${1}
MODEL_PATH="${LLAMA31_MODEL_PATH}"
MODEL_FRAMEWORK="hf"

export OPENAI_API_KEY=${OPENAI_API_KEY}
export GEMINI_API_KEY=${GEMINI_API_KEY}
export AZURE_API_ID=${AZURE_ID}
export AZURE_API_SECRET=${AZURE_SECRET}
export AZURE_API_ENDPOINT=${AZURE_ENDPOINT}

source "${ruler_root}/scripts/config_tasks.sh"
BENCHMARK=${2}
declare -n TASKS=$BENCHMARK
if [ -z "${TASKS}" ]; then
    echo "Benchmark: ${BENCHMARK} is not supported"
    exit 1
fi

inference_start=$(date +%s)
jobs=()
for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
    for TASK in "${TASKS[@]}"; do
        jobs+=("${MAX_SEQ_LENGTH}:${TASK}")
    done
done

run_task() {
    local gpu=$1
    local MAX_SEQ_LENGTH=$2
    local TASK=$3
    local RESULTS_DIR="${ROOT_DIR}/${MODEL_NAME}/${BENCHMARK}/${MAX_SEQ_LENGTH}"
    local DATA_DIR="${data_root}/${MAX_SEQ_LENGTH}"
    local PRED_DIR="${RESULTS_DIR}/pred"
    mkdir -p "${PRED_DIR}"

    RULER_TASK="${TASK}" CUDA_VISIBLE_DEVICES="${gpu}" "${python_bin}" -P "${ruler_root}/scripts/pred/call_api.py" \
        --data_dir "${DATA_DIR}" \
        --save_dir "${PRED_DIR}" \
        --benchmark "${BENCHMARK}" \
        --task "${TASK}" \
        --subset test \
        --server_type "${MODEL_FRAMEWORK}" \
        --model_name_or_path "${MODEL_PATH}" \
        --temperature "${TEMPERATURE}" \
        --top_k "${TOP_K}" \
        --top_p "${TOP_P}" \
        --batch_size "${BATCH_SIZE}" \
        ${STOP_WORDS}
}

launch_task() {
    local gpu=$1
    local job=${jobs[$next_job]}
    local MAX_SEQ_LENGTH=${job%%:*}
    local TASK=${job#*:}
    run_task "${gpu}" "${MAX_SEQ_LENGTH}" "${TASK}" &
    local pid=$!
    pid_to_gpu[$pid]=${gpu}
    active_pids+=("${pid}")
    next_job=$((next_job + 1))
}

declare -A pid_to_gpu
active_pids=()
next_job=0
for gpu in $(seq 0 $((GPUS - 1))); do
    launch_task "${gpu}"
done

while (( next_job < ${#jobs[@]} )); do
    wait -n -p finished_pid "${active_pids[@]}"
    gpu=${pid_to_gpu[$finished_pid]}
    remaining_pids=()
    for pid in "${active_pids[@]}"; do
        [[ "${pid}" == "${finished_pid}" ]] || remaining_pids+=("${pid}")
    done
    active_pids=("${remaining_pids[@]}")
    unset "pid_to_gpu[${finished_pid}]"
    launch_task "${gpu}"
done

wait "${active_pids[@]}"
total_time=$(( $(date +%s) - inference_start ))

for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
    RESULTS_DIR="${ROOT_DIR}/${MODEL_NAME}/${BENCHMARK}/${MAX_SEQ_LENGTH}"
    PRED_DIR="${RESULTS_DIR}/pred"
    "${python_bin}" "${ruler_root}/scripts/eval/evaluate.py" \
        --data_dir "${PRED_DIR}" \
        --benchmark "${BENCHMARK}"
done

echo "Total time spent on call_api: $total_time seconds"
