# Resolve configured project and model paths.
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
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "moa"))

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
from MoA.models.interface import update_model_function  # noqa: E402


MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct-MoA-MHA')
INPUT_PATH = EFFICIENCY_ROOT / "qwen2.5" / "input_ids_seed42.pt"
CONFIG_PATH = (
    PROJECT_ROOT
    / "configs/moa/qwen2.5/moa_config_plan_3.json"
)
UPSTREAM_COMMIT = "e224fe3e00cf5e10a2fca36b52b026fc18669931"
ROPE_SCALING = {"factor": 4.0, "type": "yarn"}


def cache_bytes(cache):
    tensors = cache.key_cache + cache.value_cache
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config-path", type=Path, default=CONFIG_PATH)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    return parser.parse_args()


def main():
    args = parse_args()
    from MoA.kernels.mixture_of_attention import CUDA_KERNEL_AVAILABLE
    if not CUDA_KERNEL_AVAILABLE:
        raise RuntimeError("The paper MoA FlashInfer kernel is required; Triton fallback is not a comparable measurement.")

    input_ids = torch.load(args.input_path, map_location="cpu")

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.rope_scaling = ROPE_SCALING
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    with args.config_path.open() as handle:
        moa_config = json.load(handle)
    model = update_model_function(model, MODEL_PATH)
    model.model.set_mixture_of_attention(moa_config, permute_head=True)
    model = model.cuda().eval()
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "qwen2.5",
        "method": "moa",
        "method_config": "density0.5_pareto_plan3",
        "model_path": args.model_path,
        "converted_mha": True,
        "input_sha256": tensor_sha256(input_ids),
        "config_path": str(args.config_path),
        "config_sha256": hashlib.sha256(args.config_path.read_bytes()).hexdigest(),
        "upstream_commit": UPSTREAM_COMMIT,
        "target_density": 0.5,
        "rope_scaling": ROPE_SCALING,
        "cache_max_new_tokens": model.model.moa_max_new_token,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "moa_flashinfer",
        "query_length": QUERY_LENGTH,
        "warmup_decode_tokens": WARMUP_TOKENS,
        "measured_decode_tokens": MEASURED_TOKENS,
        "model_allocated_bytes": model_allocated_bytes,
    }

    records = []
    for length in args.lengths:
        prefill_length = length - WARMUP_TOKENS
        context_length = prefill_length - QUERY_LENGTH

        for repetition in range(args.repetitions):
            context = input_ids[:context_length].unsqueeze(0).cuda()
            query = input_ids[context_length:prefill_length].cuda()
            warmup = input_ids[
                prefill_length : prefill_length + WARMUP_TOKENS
            ].cuda()
            measured = input_ids[
                prefill_length + WARMUP_TOKENS :
                prefill_length + WARMUP_TOKENS + MEASURED_TOKENS
            ].cuda()

            with torch.inference_mode():
                outputs = model(
                    input_ids=context,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values
                del outputs, context

                for token in query:
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = outputs.past_key_values
                    del outputs

                for token in warmup:
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = outputs.past_key_values
                    del outputs

                torch.cuda.synchronize()
                logical_cache_length_start = cache.get_seq_length()
                kv_cache_bytes = cache_bytes(cache)
                decode_start_allocated_bytes = torch.cuda.memory_allocated()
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

                elapsed = timed_decode(decode_one_token, measured)
                decode_peak_allocated_bytes = torch.cuda.max_memory_allocated()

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
                }
            )

            del cache, query, warmup, measured
            gc.collect()
            torch.cuda.empty_cache()

    write_results(records, args.output_dir)


if __name__ == "__main__":
    main()
