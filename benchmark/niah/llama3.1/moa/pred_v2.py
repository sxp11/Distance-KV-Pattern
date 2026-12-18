#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from MoA.models.interface import update_model_function
from transformers import AutoModelForCausalLM, AutoTokenizer

from pred import MOA_CONFIG_PATH, MOA_MODEL_PATH, MODEL_PATH, predict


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
        MOA_MODEL_PATH,
        local_files_only=True,
        torch_dtype=torch.float16,
    )
    with open(MOA_CONFIG_PATH, encoding="utf-8") as handle:
        moa_config = json.load(handle)
    model = update_model_function(model, MOA_MODEL_PATH)
    model.model.set_mixture_of_attention(
        moa_config,
        permute_head=True,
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
