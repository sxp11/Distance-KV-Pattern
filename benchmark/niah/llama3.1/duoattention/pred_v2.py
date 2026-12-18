#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from duo_attn.patch import enable_duo_attention_eval
from duo_attn.utils import load_attn_pattern, sparsify_attention_heads
from transformers import AutoModelForCausalLM, AutoTokenizer

from pred import (
    DUO_PATTERN_DIR,
    DUO_RECENT_SIZE,
    DUO_SINK_SIZE,
    DUO_SPARSITY,
    MODEL_PATH,
    predict,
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
        attn_implementation="eager",
    )
    full_attention_heads, _, _ = load_attn_pattern(DUO_PATTERN_DIR)
    full_attention_heads, _ = sparsify_attention_heads(
        full_attention_heads,
        sparsity=DUO_SPARSITY,
    )
    enable_duo_attention_eval(
        model,
        full_attention_heads,
        DUO_SINK_SIZE,
        DUO_RECENT_SIZE,
    )
    model = model.cuda().eval()

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input_file.open(encoding="utf-8") as source,
        args.output_file.open("w", encoding="utf-8") as target,
    ):
        for line in source:
            sample = json.loads(line)
            prediction = predict(model, tokenizer, sample)
            result = {
                "sample_id": sample["sample_id"],
                "nominal_context_length": sample["nominal_context_length"],
                "replicate": sample["replicate"],
                "targets": sample["targets"],
                "prediction": prediction,
            }
            target.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
