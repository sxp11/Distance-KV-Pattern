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
import sys
from pathlib import Path

import torch


KVZIP_ROOT = (
    _release_path('project/kvzip_context_independent/upstream/KVzip')
)
sys.path.insert(0, KVZIP_ROOT)

from model import ModelKVzip


@torch.inference_mode()
def predict(model, tokenizer, sample):
    inputs = tokenizer(
        sample["prompt"],
        add_special_tokens=True,
        return_tensors="pt",
    ).to(model.model.device)

    query_start = sample["query_start_token"]
    context_ids = inputs.input_ids[:, :query_start]
    kv = model.prefill(context_ids, load_score=True)
    kv.prune(ratio=0.6, level="head")
    output = model.model.generate(
        **inputs,
        past_key_values=kv,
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

    model = ModelKVzip("llama3.1-8b", kv_type="evict")
    tokenizer = model.tokenizer
    model.sys_prompt_ids = model.sys_prompt_ids[:, :0]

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
                "needle_depth_percent": sample["needle_depth_percent"],
                "replicate": sample["replicate"],
                "answer": sample["answer"],
                "prediction": prediction,
            }
            target.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
