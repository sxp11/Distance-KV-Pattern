from __future__ import annotations
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))
from release_paths import resolve_path as _resolve_path
PREQUERY_ROOT = Path(__file__).resolve().parent
SCBENCH_ROOT = PREQUERY_ROOT
def _release_path(path):
    return _resolve_path(path if path.startswith("models/") else "project/" + path)

for _root in ['distance_kv_pattern/src', 'streaming_llm/src', 'streaming_llm/upstream/streaming-llm', 'duo_attention/src', 'duo_attention/upstream/duo-attention', 'duo_attention/dependencies/tensor_parallel/src', 'duo_attention/dependencies/Block-Sparse-Attention', 'moa']:
    sys.path.append(str(PROJECT_ROOT / _root))


import hashlib


import json


import sys


from pathlib import Path


import torch


from tqdm import tqdm


from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


from .dense_cache import patch_model_for_shared_context


from scbench_runtime import GreedySearch, create_multiturn_prompt, multiturn_templates, DATA_NAME_TO_MAX_NEW_TOKENS


DENSE_ROOT = Path(__file__).resolve().parent


def configure_qwen25_context(config, max_seq_length: int):
    """Apply the project's static YaRN extension to the local Qwen2.5 config."""

    original_max_position_embeddings = int(config.max_position_embeddings)
    if max_seq_length > original_max_position_embeddings:
        config.rope_scaling = {
            "factor": max_seq_length / original_max_position_embeddings,
            "original_max_position_embeddings": original_max_position_embeddings,
            "type": "yarn",
        }
    return config


def normalize_eos_token_ids(config):
    """Match the EOS-list contract used by the official SCBench GreedySearch."""

    if isinstance(config.eos_token_id, int):
        config.eos_token_id = [config.eos_token_id]
    return config


def load_model(
    model_name: str,
    max_seq_length: int,
    trust_remote_code: bool = False,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, local_files_only=True
    )
    config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, local_files_only=True
    )
    config = configure_qwen25_context(config, max_seq_length)
    config = normalize_eos_token_ids(config)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=trust_remote_code,
        attn_implementation="flash_attention_2",
        local_files_only=True,
    )
    model = patch_model_for_shared_context(model)
    print("Model and tokenizer loaded.")
    return GreedySearch(model, tokenizer), tokenizer
