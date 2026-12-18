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
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
DISTANCE_ROOT = PROJECT_ROOT / "distance_kv_pattern"
IMPLEMENTATION_PATH = (
    DISTANCE_ROOT
    / "src/distance_kv_pattern/inference/static_q_head/qwen25_q_head_inference.py"
)
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(DISTANCE_ROOT / "src"))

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
from distance_kv_pattern.inference.static_q_head.qwen25_q_head_inference import (  # noqa: E402
    Qwen25QHeadCache,
    install_qwen25_q_head_attention,
)


MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct')
INPUT_PATH = EFFICIENCY_ROOT / "qwen2.5" / "input_ids_seed42.pt"
ROPE_SCALING = {"factor": 4.0, "type": "yarn"}
BLOCK_SIZE = 128
RECENT_TOKENS = 1024


def materialize_pattern(distance_pattern, context_length):
    token_pattern = torch.zeros(
        distance_pattern.shape[0],
        distance_pattern.shape[1],
        context_length,
        dtype=torch.bool,
        device=distance_pattern.device,
    )
    token_index = torch.arange(context_length, device=distance_pattern.device)
    learnable_indices = (
        (token_index >= BLOCK_SIZE)
        & (token_index < context_length - RECENT_TOKENS)
    )
    gate_index = (
        torch.div(
            context_length - 1 - token_index[learnable_indices],
            BLOCK_SIZE,
            rounding_mode="floor",
        )
        - 8
    )
    token_pattern[:, :, learnable_indices] = distance_pattern.index_select(
        2,
        gate_index,
    )
    token_pattern[:, :, :BLOCK_SIZE] = True
    token_pattern[:, :, -RECENT_TOKENS:] = True
    return token_pattern.unsqueeze(1)


def cache_bytes(cache):
    return sum(
        tensor.numel() * tensor.element_size()
        for layer in cache.layers
        for tensor in (layer.packed_key, layer.packed_value)
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--pattern-path", required=True)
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
    pattern_path = Path(args.pattern_path).resolve()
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
    install_qwen25_q_head_attention(model)
    pattern_artifact = torch.load(
        pattern_path,
        map_location=model.device,
        weights_only=False,
    )
    distance_pattern = pattern_artifact["pattern"].bool()
    pattern_keep_ratio = pattern_artifact["keep_ratio"]
    source_checkpoint = pattern_artifact["source_checkpoint"]
    del pattern_artifact
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "qwen2.5",
        "method": "distance_kv_pattern",
        "method_config": pattern_path.stem,
        "model_path": args.model_path,
        "input_sha256": tensor_sha256(input_ids),
        "pattern_path": str(pattern_path),
        "pattern_sha256": hashlib.sha256(pattern_path.read_bytes()).hexdigest(),
        "pattern_keep_ratio": pattern_keep_ratio,
        "source_checkpoint": source_checkpoint,
        "implementation_path": str(IMPLEMENTATION_PATH),
        "implementation_sha256": hashlib.sha256(
            IMPLEMENTATION_PATH.read_bytes()
        ).hexdigest(),
        "rope_scaling": ROPE_SCALING,
        "block_size": BLOCK_SIZE,
        "recent_tokens": RECENT_TOKENS,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "distance_q_head_flash_attn_varlen",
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

            dense_cache = DynamicCache()
            with torch.inference_mode():
                outputs = model(
                    input_ids=context,
                    past_key_values=dense_cache,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                timer.mark("context_prefill")
                cache = Qwen25QHeadCache.from_dynamic_cache(
                    dense_cache,
                    keep_mask=materialize_pattern(
                        distance_pattern,
                        context_length,
                    ),
                    logical_context_length=context_length,
                )
                del outputs, dense_cache, context
                timer.mark("compression")

                outputs = model(
                    input_ids=query,
                    past_key_values=cache,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                cache = outputs.past_key_values
                del outputs, query

                timer.mark("query")
                for token in warmup:
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        num_logits_to_keep=1,
                    )
                    cache = outputs.past_key_values
                    del outputs

                timer.mark("warmup_decode")
                torch.cuda.synchronize()
                logical_cache_length_start = cache.get_seq_length()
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
                        num_logits_to_keep=1,
                    )
                    cache = outputs.past_key_values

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

            del cache, warmup, measured
            gc.collect()
            torch.cuda.empty_cache()

    write_supplemental_results(records, args.output_dir)


if __name__ == "__main__":
    main()
