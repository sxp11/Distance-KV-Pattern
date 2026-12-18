# Resolve configured project and model paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from distance_kv_pattern.inference.static_q_head.llama31_q_head_inference import (
    Llama31QHeadCache,
    install_llama31_q_head_attention,
)


MODEL_PATH = _release_path('models/Meta-Llama-3.1-8B-Instruct')
PATTERN_PATH = (
    _release_path('project/distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_original_data_step0132.pt')
)


def materialize_pattern(distance_pattern, context_length):
    block_size = 128
    recent_tokens = 8 * block_size

    token_pattern = torch.ones(
        distance_pattern.shape[0],
        distance_pattern.shape[1],
        context_length,
        dtype=torch.bool,
        device=distance_pattern.device,
    )
    token_index = torch.arange(
        context_length,
        device=distance_pattern.device,
    )
    learnable_indices = (
        (token_index >= block_size)
        & (token_index < context_length - recent_tokens)
    )
    learnable_token_index = token_index[learnable_indices]
    gate_index = (
        torch.div(
            context_length - 1 - learnable_token_index,
            block_size,
            rounding_mode="floor",
        )
        - 8
    )
    covered = gate_index < distance_pattern.shape[2]
    token_pattern[:, :, learnable_token_index[covered]] = (
        distance_pattern.index_select(2, gate_index[covered])
    )
    return token_pattern.unsqueeze(1)


@torch.inference_mode()
def predict(model, tokenizer, distance_pattern, sample):
    inputs = tokenizer(
        sample["prompt"],
        add_special_tokens=True,
        return_tensors="pt",
    ).to(model.device)

    query_start = sample["query_start_token"]

    dense_cache = DynamicCache()
    context_outputs = model(
        input_ids=inputs.input_ids[:, :query_start],
        attention_mask=inputs.attention_mask[:, :query_start],
        past_key_values=dense_cache,
        use_cache=True,
        num_logits_to_keep=1,
    )
    assert context_outputs.past_key_values is dense_cache
    cache = Llama31QHeadCache.from_dynamic_cache(
        dense_cache,
        keep_mask=materialize_pattern(distance_pattern, query_start),
        logical_context_length=query_start,
    )
    output = model.generate(
        **inputs,
        past_key_values=cache,
        max_new_tokens=sample["max_new_tokens"],
        do_sample=False,
        num_beams=1,
    )
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[-1]:],
        skip_special_tokens=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda().eval()
    install_llama31_q_head_attention(model)
    distance_pattern = torch.load(
        PATTERN_PATH,
        map_location=model.device,
        weights_only=False,
    )["pattern"].bool()

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input_file.open(encoding="utf-8") as source,
        args.output_file.open("w", encoding="utf-8") as target,
    ):
        for line in source:
            sample = json.loads(line)
            prediction = predict(model, tokenizer, distance_pattern, sample)
            result = {
                "sample_id": sample["sample_id"],
                "nominal_context_length": sample["nominal_context_length"],
                "needle_depth_percent": sample["needle_depth_percent"],
                "replicate": sample["replicate"],
                "answer": sample["answer"],
                "prediction": prediction,
            }
            target.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
