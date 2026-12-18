#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from pred import ModelKVzip, predict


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
                "replicate": sample["replicate"],
                "targets": sample["targets"],
                "prediction": prediction,
            }
            target.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
