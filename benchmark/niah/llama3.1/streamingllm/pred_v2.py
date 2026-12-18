#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from streaming_llm_fa2 import enable_streaming_llm
from transformers import AutoModelForCausalLM, AutoTokenizer

from pred import MODEL_PATH, predict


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
    kv_cache = enable_streaming_llm(
        model,
        start_size=128,
        recent_size=1024,
    )

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input_file.open(encoding="utf-8") as source,
        args.output_file.open("w", encoding="utf-8") as target,
    ):
        for line in source:
            sample = json.loads(line)
            prediction = predict(model, tokenizer, kv_cache, sample)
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
