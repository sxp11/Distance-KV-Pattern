#!/bin/bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)/environment/release_env.sh"
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# container: docker.io/cphsieh/ruler:0.1.0
# bash run.sh MODEL_NAME BENCHMARK_NAME

if [ $# -ne 2 ]; then
    echo "Usage: $0 <model_name> $1 <benchmark_name>"
    exit 1
fi


# Root Directories
GPUS="${RULER_GPUS:-8}"
ruler_root="${PROJECT_ROOT}/benchmark/ruler"
project_root="${PROJECT_ROOT}"
method_root="${ruler_root}/qwen2.5/duoattention/prequery"
data_root="${project_root}/data/ruler/qwen2.5"
ROOT_DIR="${method_root}/results"
export PYTHONPATH="${method_root}:${ruler_root}/scripts:${ruler_root}/scripts/data/synthetic:${project_root}:${project_root}/duo_attention/src:${project_root}/duo_attention/upstream/duo-attention:${project_root}/duo_attention/dependencies/tensor_parallel/src:${project_root}/duo_attention/dependencies/Block-Sparse-Attention"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/tmp/flashinfer-duo-attention}"
python_bin="${PYTHON_BIN}"
export PATH="$(dirname "${python_bin}"):${PATH}"
export NLTK_DATA="${project_root}/data/ruler/resources/nltk"
export RULER_SYNTHETIC_RESOURCE_DIR="${project_root}/data/ruler/resources/upstream_c3f5e3b4/RULER/scripts/data/synthetic/json"
BATCH_SIZE=1  # increase to improve GPU utilization
cd /tmp


# Model and Tokenizer
source "${ruler_root}/scripts/config_models.sh"
MODEL_NAME=${1}
MODEL_PATH="${QWEN25_MODEL_PATH}"
MODEL_FRAMEWORK="hf"
TOKENIZER_PATH="${MODEL_PATH}"
TOKENIZER_TYPE="hf"
MODEL_TEMPLATE_TYPE="qwen-chat"


export OPENAI_API_KEY=${OPENAI_API_KEY}
export GEMINI_API_KEY=${GEMINI_API_KEY}
export AZURE_API_ID=${AZURE_ID}
export AZURE_API_SECRET=${AZURE_SECRET}
export AZURE_API_ENDPOINT=${AZURE_ENDPOINT}


# Benchmark and Tasks
source "${ruler_root}/scripts/config_tasks.sh"
BENCHMARK=${2}
declare -n TASKS=$BENCHMARK
if [ -z "${TASKS}" ]; then
    echo "Benchmark: ${BENCHMARK} is not supported"
    exit 1
fi


# Start server (you may want to run in other container.)
if [ "$MODEL_FRAMEWORK" == "vllm" ]; then
    python pred/serve_vllm.py \
        --model=${MODEL_PATH} \
        --tensor-parallel-size=${GPUS} \
        --dtype bfloat16 \
        --disable-custom-all-reduce \
        &

elif [ "$MODEL_FRAMEWORK" == "trtllm" ]; then
    python pred/serve_trt.py \
        --model_path=${MODEL_PATH} \
        &

elif [ "$MODEL_FRAMEWORK" == "sglang" ]; then
    python -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --tp ${GPUS} \
        --port 5000 \
        --enable-flashinfer \
        &
    # use sglang/test/killall_sglang.sh to kill sglang server if it hangs

fi


# Start client (prepare data / call model API / obtain final metrics)
for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
    DATA_DIR="${data_root}/${MAX_SEQ_LENGTH}"
    mkdir -p "${DATA_DIR}"
    for TASK in "${TASKS[@]}"; do
        "${python_bin}" "${ruler_root}/scripts/data/prepare.py" \
            --save_dir "${DATA_DIR}" \
            --benchmark "${BENCHMARK}" \
            --task "${TASK}" \
            --subset test \
            --tokenizer_path "${TOKENIZER_PATH}" \
            --tokenizer_type "${TOKENIZER_TYPE}" \
            --max_seq_length "${MAX_SEQ_LENGTH}" \
            --model_template_type "${MODEL_TEMPLATE_TYPE}" \
            --num_samples "${NUM_SAMPLES}" \
            ${REMOVE_NEWLINE_TAB}
    done
done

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
