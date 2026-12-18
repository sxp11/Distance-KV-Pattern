# Resolve local model and repository paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

import argparse
import gc
import hashlib
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "duo_attention/upstream/duo-attention"))
sys.path.insert(0, str(PROJECT_ROOT / "duo_attention/dependencies/tensor_parallel/src"))
sys.path.insert(0, str(PROJECT_ROOT / "duo_attention/dependencies/Block-Sparse-Attention"))

from supplemental_common import RequestTimer, continuation_tokens, write_supplemental_results

from common import (  # noqa: E402
    LENGTHS,
    MEASURED_TOKENS,
    QUERY_LENGTH,
    REPETITIONS,
    WARMUP_TOKENS,
    tensor_sha256,
    timed_decode,
    write_results,
)
from duo_attn.patch import enable_duo_attention_eval  # noqa: E402
from duo_attn.utils import load_attn_pattern, sparsify_attention_heads  # noqa: E402


MODEL_PATH = _release_path('models/Meta-Llama-3.1-8B-Instruct')
INPUT_PATH = EFFICIENCY_ROOT / "llama3.1" / "input_ids_seed42.pt"
PATTERN_DIR = (
    PROJECT_ROOT
    / "duo_attention/upstream/duo-attention/attn_patterns"
    / "Meta-Llama-3.1-8B-Instruct"
    / "lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10"
)
PATTERN_PATH = PATTERN_DIR / "full_attention_heads.tsv"
UPSTREAM_COMMIT = "fe93c314ae87306ef6629dc16713250b4718ffe7"
SPARSITY = 0.5
SINK_SIZE = 64
RECENT_SIZE = 256


def cache_bytes(cache):
    return sum(
        tensor.numel() * tensor.element_size()
        for layer_cache in cache
        for tensor in layer_cache
    )


def cache_length(cache):
    return cache[0][0].shape[2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--pattern-dir", type=Path, default=PATTERN_DIR)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    full_attention_heads, _, _ = load_attn_pattern(args.pattern_dir)
    full_attention_heads, actual_sparsity = sparsify_attention_heads(
        full_attention_heads,
        sparsity=SPARSITY,
    )
    enable_duo_attention_eval(
        model,
        full_attention_heads,
        SINK_SIZE,
        RECENT_SIZE,
    )
    model = model.cuda().eval()
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "llama3.1",
        "method": "duoattention",
        "method_config": "sparsity0.5_sink64_recent256",
        "model_path": args.model_path,
        "input_sha256": tensor_sha256(input_ids),
        "pattern_path": str(args.pattern_dir / "full_attention_heads.tsv"),
        "pattern_sha256": hashlib.sha256((args.pattern_dir / "full_attention_heads.tsv").read_bytes()).hexdigest(),
        "upstream_commit": UPSTREAM_COMMIT,
        "sparsity": actual_sparsity,
        "sink_size": SINK_SIZE,
        "recent_size": RECENT_SIZE,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "duo_attention_flash_attn_tuple_cache",
        "query_length": QUERY_LENGTH,
        "warmup_decode_tokens": WARMUP_TOKENS,
        "measured_decode_tokens": MEASURED_TOKENS,
        "source_workload": "original efficiency fixed-token forward loop",
        "continuation_extension": "reuse original prefix only if the saved continuation is too short",
        "compression_accounting": 'integrated_in_context_forward',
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
                outputs = model(
                    input_ids=context,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values
                del outputs, context
                timer.mark("context_prefill")

                outputs = model(
                    input_ids=query,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values
                del outputs, query

                timer.mark("query")
                for token in warmup:
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = outputs.past_key_values
                    del outputs

                timer.mark("warmup_decode")
                torch.cuda.synchronize()
                logical_cache_length_start = cache_length(cache)
                kv_cache_bytes = cache_bytes(cache)
                decode_start_allocated_bytes = torch.cuda.memory_allocated()
                timer.save_prefix_peak()
                torch.cuda.reset_peak_memory_stats()

                def decode_one_token(token):
                    nonlocal cache
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = outputs.past_key_values

                checkpoints = timer.decode(
                    decode_one_token, measured, args.decode_checkpoints,
                    cache_state=lambda: {'logical_cache_length_end': cache_length(cache)},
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
                            "logical_cache_length_start": logical_cache_length_start,
                            "logical_cache_length_end": cache_length(cache),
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

            del cache, warmup, measured
            gc.collect()
            torch.cuda.empty_cache()

    write_supplemental_results(records, args.output_dir)


if __name__ == "__main__":
    main()

