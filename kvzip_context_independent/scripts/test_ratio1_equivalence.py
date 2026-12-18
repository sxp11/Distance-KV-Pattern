#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
KVZIP_ROOT = ROOT / "kvzip_context_independent/upstream/KVzip"
sys.path.insert(0, str(KVZIP_ROOT))

from model import ModelKVzip


MODEL_INPUTS = {
    "llama3.1-8b": ROOT / "efficiency/llama3.1/input_ids_seed42.pt",
    "qwen2.5-7b-128k": ROOT / "efficiency/qwen2.5/input_ids_seed42.pt",
    "llama2-7b-32k": ROOT / "efficiency/llama2/input_ids_seed42.pt",
}
PREFILL_TOKENS = 256
QUERY_TOKENS = 16
DECODE_TOKENS = 4


def decode(wrapper, context, query, ratio1):
    cache = wrapper.prefill(context, load_score=ratio1, do_score=ratio1)
    retention = None
    if ratio1:
        _, retention = cache.prune(ratio=1.0, level="head")
    logits = []
    generated = []
    with torch.inference_mode():
        outputs = wrapper(
            query,
            cache,
            update_cache=True,
            return_logits=True,
            use_cache=True,
            num_logits_to_keep=1,
        )
        logits.append(outputs.logits[:, -1].float().cpu())
        token = outputs.logits[:, -1].argmax(dim=-1, keepdim=True)
        for _ in range(DECODE_TOKENS):
            generated.append(int(token.item()))
            outputs = wrapper(
                token,
                cache,
                update_cache=True,
                return_logits=True,
                use_cache=True,
                num_logits_to_keep=1,
            )
            logits.append(outputs.logits[:, -1].float().cpu())
            token = outputs.logits[:, -1].argmax(dim=-1, keepdim=True)
    return generated, logits, retention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODEL_INPUTS)
    args = parser.parse_args()

    input_ids = torch.load(MODEL_INPUTS[args.model], map_location="cpu")
    context = input_ids[:PREFILL_TOKENS].unsqueeze(0).cuda()
    query = input_ids[PREFILL_TOKENS:PREFILL_TOKENS + QUERY_TOKENS].unsqueeze(0).cuda()
    wrapper = ModelKVzip(args.model, kv_type="evict")
    wrapper.sys_prompt_ids = wrapper.sys_prompt_ids[:, :0]

    dense_ids, dense_logits, _ = decode(wrapper, context, query, ratio1=False)
    ratio1_ids, ratio1_logits, retention = decode(wrapper, context, query, ratio1=True)
    max_abs_logit_diff = max(
        float((dense - ratio1).abs().max())
        for dense, ratio1 in zip(dense_logits, ratio1_logits, strict=True)
    )
    passed = dense_ids == ratio1_ids and retention == 1.0
    result = {
        "status": "passed" if passed else "failed",
        "model": args.model,
        "control": "kvzip_ratio1_vs_unpruned",
        "prefill_tokens": PREFILL_TOKENS,
        "query_tokens": QUERY_TOKENS,
        "decode_tokens": DECODE_TOKENS,
        "actual_retention_ratio": retention,
        "unpruned_token_ids": dense_ids,
        "ratio1_token_ids": ratio1_ids,
        "max_abs_logit_diff": max_abs_logit_diff,
    }
    output = ROOT / "kvzip_context_independent/artifacts/ratio1_equivalence" / args.model / "result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not passed:
        raise AssertionError("KVzip ratio=1 differs from its unpruned path")


if __name__ == "__main__":
    main()
