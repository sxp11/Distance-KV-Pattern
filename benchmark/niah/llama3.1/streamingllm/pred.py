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
from streaming_llm_fa2 import enable_streaming_llm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = _release_path('models/Meta-Llama-3.1-8B-Instruct')


@torch.inference_mode()
def predict(model, tokenizer, kv_cache, sample):
    input_ids = tokenizer(
        sample["prompt"],
        add_special_tokens=True,
        return_tensors="pt",
    )["input_ids"].cuda()

    query_start = sample["query_start_token"]
    context_ids = input_ids[:, :query_start]
    query_ids = input_ids[:, query_start:]

    outputs = model(
        input_ids=context_ids,
        use_cache=True,
        num_logits_to_keep=1,
    )
    cache = kv_cache.evict_for_space(
        outputs.past_key_values,
        query_ids.shape[1],
    )

    outputs = model(
        input_ids=query_ids,
        past_key_values=cache,
        use_cache=True,
        num_logits_to_keep=1,
    )
    cache = outputs.past_key_values

    generated_ids = []
    for step in range(sample["max_new_tokens"]):
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if next_token.item() == tokenizer.eos_token_id:
            break

        generated_ids.append(next_token)
        if step + 1 == sample["max_new_tokens"]:
            break

        cache = kv_cache.evict_for_space(cache, 1)
        outputs = model(
            input_ids=next_token,
            past_key_values=cache,
            use_cache=True,
            num_logits_to_keep=1,
        )
        cache = outputs.past_key_values

    if not generated_ids:
        return ""

    return tokenizer.decode(
        torch.cat(generated_ids, dim=-1)[0],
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
                "needle_depth_percent": sample["needle_depth_percent"],
                "replicate": sample["replicate"],
                "answer": sample["answer"],
                "prediction": prediction,
            }
            target.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
