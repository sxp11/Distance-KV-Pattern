#!/usr/bin/env bash
# Project, model and interpreter paths.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export MODELS_ROOT="${MODELS_ROOT:-${PROJECT_ROOT}/models}"
export LLAMA31_MODEL_PATH="${LLAMA31_MODEL_PATH:-${MODELS_ROOT}/Meta-Llama-3.1-8B-Instruct}"
export QWEN25_MODEL_PATH="${QWEN25_MODEL_PATH:-${MODELS_ROOT}/Qwen2.5-7B-Instruct}"
export LLAMA2_MODEL_PATH="${LLAMA2_MODEL_PATH:-${MODELS_ROOT}/Llama-2-7B-32K-Instruct}"
export LLAMA31_MOA_MODEL_PATH="${LLAMA31_MOA_MODEL_PATH:-${MODELS_ROOT}/Meta-Llama-3.1-8B-Instruct-MoA-MHA}"
export QWEN25_MOA_MODEL_PATH="${QWEN25_MOA_MODEL_PATH:-${MODELS_ROOT}/Qwen2.5-7B-Instruct-MoA-MHA}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
