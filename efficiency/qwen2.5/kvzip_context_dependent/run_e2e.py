# Resolve local model and repository paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

import argparse
import os
import gc
import sys
from pathlib import Path

import torch
import transformers


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
KVZIP_ROOT = PROJECT_ROOT / "kvzip_context_dependent/upstream/KVzip"
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(KVZIP_ROOT))

from supplemental_common import RequestTimer, continuation_tokens, write_supplemental_results

from common import (  # noqa: E402
    LENGTHS,
    MEASURED_TOKENS,
    QUERY_LENGTH,
    REPETITIONS,
    WARMUP_TOKENS,
    timed_decode,
    write_results,
)
from model import ModelKVzip  # noqa: E402


MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct')
INPUT_PATH = EFFICIENCY_ROOT / "qwen2.5" / "input_ids_seed42.pt"
UPSTREAM_COMMIT = "5d8472975d286e3da6b52178af39d18904330c0d"
RATIO = 0.3
LEVEL = "pair"


def cache_bytes(cache):
    tensors = cache.key_cache + cache.value_cache
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--decode-checkpoints", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--warmup-runs", type=int, default=1)
    args = parser.parse_args()
    args.decode_checkpoints = sorted(set(args.decode_checkpoints))
    if not args.decode_checkpoints or args.decode_checkpoints[0] <= 0:
        parser.error("decode checkpoints must be positive")
    return args


def main():
    args = parse_args()
    input_ids = torch.load(args.input_path, map_location="cpu")

    os.environ["KVZIP_QWEN25_MODEL_PATH"] = args.model_path
    kvzip_model = ModelKVzip("qwen2.5-7b-128k", kv_type="evict")
    kvzip_model.sys_prompt_ids = kvzip_model.sys_prompt_ids[:, :0]
    model = kvzip_model.model
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "qwen2.5",
        "method": "kvzip_context_dependent",
        "method_config": "ratio0.3_pair_context_reconstruction",
        "model_path": args.model_path,
        "upstream_commit": UPSTREAM_COMMIT,
        "ratio": RATIO,
        "level": LEVEL,
        "load_static_head_scores": False,
        "context_reconstruction_chunk_size": 2000,
        "rope_scaling": {"factor": 4.0, "type": "yarn"},
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "kvzip_flash_attn_varlen",
        "query_length": QUERY_LENGTH,
        "warmup_decode_tokens": WARMUP_TOKENS,
        "measured_decode_tokens": MEASURED_TOKENS,
        "source_workload": "original efficiency fixed-token forward loop",
        "continuation_extension": "reuse original prefix only if the saved continuation is too short",
        "compression_accounting": 'separate_stage',
        "model_allocated_bytes": model_allocated_bytes,
    }

    records = []
    for length in args.lengths:
        prefill_length = length - WARMUP_TOKENS
        context_length = prefill_length - QUERY_LENGTH

        for repetition in range(-args.warmup_runs, args.repetitions):
            context = input_ids[:context_length].unsqueeze(0).cuda()
            query = input_ids[context_length:prefill_length].unsqueeze(0).cuda()
            warmup = input_ids[
                prefill_length : prefill_length + WARMUP_TOKENS
            ].cuda()
            measured = continuation_tokens(
                input_ids, prefill_length + WARMUP_TOKENS,
                max(args.decode_checkpoints),
            ).cuda()
            timer = RequestTimer()

            with torch.inference_mode():
                cache = kvzip_model.prefill(context, load_score=False, do_score=False)
                timer.mark("context_prefill")
                kvzip_model.scoring(cache, context, load_score=False)
                timer.mark("static_score_loading" if False else "context_reconstruction_scoring")
                dense_context_kv_bytes = cache_bytes(cache)
                _, actual_retention_ratio = cache.prune(ratio=RATIO, level=LEVEL)
                retained_context_kv_bytes = cache_bytes(cache)
                if abs(retained_context_kv_bytes / dense_context_kv_bytes - actual_retention_ratio) > 1e-6:
                    raise RuntimeError("Physical KV bytes do not match the KV-pair retention ratio")

                timer.mark("compression")
                outputs = kvzip_model(
                    query,
                    cache,
                    update_cache=True,
                    return_logits=True,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                del outputs, query

                timer.mark("query")
                for token in warmup:
                    outputs = kvzip_model(
                        token.view(1, 1),
                        cache,
                        update_cache=True,
                        return_logits=True,
                        use_cache=True,
                        num_logits_to_keep=1,
                    )
                    del outputs

                timer.mark("warmup_decode")
                torch.cuda.synchronize()
                logical_cache_length_start = cache.get_seq_length()
                kv_cache_bytes = cache_bytes(cache)
                decode_start_allocated_bytes = torch.cuda.memory_allocated()
                timer.save_prefix_peak()
                torch.cuda.reset_peak_memory_stats()

                def decode_one_token(token):
                    kvzip_model(
                        token.view(1, 1),
                        cache,
                        update_cache=True,
                        return_logits=True,
                        use_cache=True,
                        num_logits_to_keep=1,
                    )

                checkpoints = timer.decode(
                    decode_one_token, measured, args.decode_checkpoints,
                    cache_state=lambda: {'logical_cache_length_end': cache.get_seq_length()},
                )
                elapsed = checkpoints[0]["decode_seconds"]
                decode_peak_allocated_bytes = torch.cuda.max_memory_allocated()

            if repetition >= 0:
                for checkpoint in checkpoints:
                    records.append(
                        {
                            **common_metadata,
                            "decode_start_length": length,
                            "context_length": context_length,
                            "repetition": repetition,
                            "actual_retention_ratio": actual_retention_ratio,
                            "dense_context_kv_bytes": dense_context_kv_bytes,
                            "retained_context_kv_bytes": retained_context_kv_bytes,
                            "logical_cache_length_start": logical_cache_length_start,
                            "logical_cache_length_end": cache.get_seq_length(),
                            "kv_cache_bytes": kv_cache_bytes,
                            "decode_start_allocated_bytes": decode_start_allocated_bytes,
                            "cache_and_runtime_delta_bytes": (
                                decode_start_allocated_bytes - model_allocated_bytes
                            ),
                            "decode_peak_allocated_bytes": decode_peak_allocated_bytes,
                            "elapsed_seconds": elapsed,
                            "decode_ms_per_token": elapsed * 1000 / MEASURED_TOKENS,
                            **checkpoint,
                            "continuation_extension_tokens": max(0, length + checkpoint["measured_decode_tokens"] - input_ids.numel()),
                        }
                    )

            if repetition >= 0:
                write_supplemental_results(records, args.output_dir)
                print(f"TIMING_REPETITION_COMPLETE length={length} repetition={repetition}", flush=True)

            del cache, context, warmup, measured
            gc.collect()
            torch.cuda.empty_cache()

    write_supplemental_results(records, args.output_dir)


if __name__ == "__main__":
    main()
