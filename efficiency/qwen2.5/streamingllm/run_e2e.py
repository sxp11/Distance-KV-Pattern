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
from transformers import AutoConfig, AutoModelForCausalLM


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
STREAMING_LLM_ROOT = PROJECT_ROOT / "streaming_llm"
IMPLEMENTATION_PATH = (
    STREAMING_LLM_ROOT / "src/streaming_llm_fa2/qwen_flash_attention.py"
)
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(STREAMING_LLM_ROOT / "src"))
sys.path.insert(0, str(STREAMING_LLM_ROOT / "upstream/streaming-llm"))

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
from streaming_llm_fa2 import enable_streaming_llm  # noqa: E402


MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct')
INPUT_PATH = EFFICIENCY_ROOT / "qwen2.5" / "input_ids_seed42.pt"
UPSTREAM_COMMIT = "2e5042606d69933d88fbf909bd77907456b9b4dd"
ROPE_SCALING = {"factor": 4.0, "type": "yarn"}
START_SIZE = 128
RECENT_SIZE = 1024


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

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.rope_scaling = ROPE_SCALING
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda().eval()
    kv_cache = enable_streaming_llm(
        model,
        start_size=START_SIZE,
        recent_size=RECENT_SIZE,
    )
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "qwen2.5",
        "method": "streamingllm",
        "method_config": "start128_recent1024",
        "model_path": args.model_path,
        "input_sha256": tensor_sha256(input_ids),
        "implementation_path": str(IMPLEMENTATION_PATH),
        "implementation_sha256": hashlib.sha256(
            IMPLEMENTATION_PATH.read_bytes()
        ).hexdigest(),
        "upstream_commit": UPSTREAM_COMMIT,
        "rope_scaling": ROPE_SCALING,
        "start_size": START_SIZE,
        "recent_size": RECENT_SIZE,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "streamingllm_flash_attention_2",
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
                outputs = model(
                    input_ids=context,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                timer.mark("context_prefill")
                cache = kv_cache.evict_for_space(
                    outputs.past_key_values,
                    QUERY_LENGTH,
                )
                del outputs, context
                timer.mark("compression")

                outputs = model(
                    input_ids=query,
                    past_key_values=cache,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                cache = outputs.past_key_values
                del outputs, query
                logical_cache_length = prefill_length

                timer.mark("query")
                for token in warmup:
                    cache = kv_cache.evict_for_space(cache, 1)
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        num_logits_to_keep=1,
                    )
                    cache = outputs.past_key_values
                    logical_cache_length += 1
                    del outputs

                timer.mark("warmup_decode")
                torch.cuda.synchronize()
                logical_cache_length_start = logical_cache_length
                physical_cache_length_start = cache_length(cache)
                kv_cache_bytes = cache_bytes(cache)
                decode_start_allocated_bytes = torch.cuda.memory_allocated()
                timer.save_prefix_peak()
                torch.cuda.reset_peak_memory_stats()

                def decode_one_token(token):
                    nonlocal cache, logical_cache_length
                    cache = kv_cache.evict_for_space(cache, 1)
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        num_logits_to_keep=1,
                    )
                    cache = outputs.past_key_values
                    logical_cache_length += 1

                checkpoints = timer.decode(
                    decode_one_token, measured, args.decode_checkpoints,
                    cache_state=lambda: {'logical_cache_length_end': logical_cache_length, 'physical_cache_length_end': cache_length(cache)},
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
                            "logical_cache_length_end": logical_cache_length,
                            "physical_cache_length_start": physical_cache_length_start,
                            "physical_cache_length_end": cache_length(cache),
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
