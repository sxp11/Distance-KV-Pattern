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
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM


EFFICIENCY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EFFICIENCY_ROOT.parent
DUO_ROOT = PROJECT_ROOT / "duo_attention"
sys.path.insert(0, str(EFFICIENCY_ROOT))
sys.path.insert(0, str(DUO_ROOT / "src"))
sys.path.insert(0, str(DUO_ROOT / "upstream/duo-attention"))
sys.path.insert(0, str(DUO_ROOT / "dependencies/tensor_parallel/src"))
sys.path.insert(0, str(DUO_ROOT / "dependencies/Block-Sparse-Attention"))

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
from duo_attention.qwen_inference import (  # noqa: E402
    QwenDuoAttentionCache,
    enable_qwen2_duo_attention_eval,
)


MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct')
INPUT_PATH = EFFICIENCY_ROOT / "qwen2.5" / "input_ids_seed42.pt"
PATTERN_DIR = (
    DUO_ROOT / "patterns/qwen25_7b_128k/native_sparsity_0.5_deploy64"
)
PATTERN_PATH = PATTERN_DIR / "full_attention_heads.tsv"
UPSTREAM_ROOT = DUO_ROOT / "upstream/duo-attention"
ROPE_SCALING = {"factor": 4.0, "type": "yarn"}
SPARSITY = 0.5
PATTERN_SEED = 42
SINK_SIZE = 64
RECENT_SIZE = 256


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pattern-dir", type=Path, default=PATTERN_DIR)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    return parser.parse_args()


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
    prepared = enable_qwen2_duo_attention_eval(
        model=model,
        continuous_pattern_dir=args.pattern_dir,
        upstream_root=UPSTREAM_ROOT,
        sparsity=SPARSITY,
        seed=PATTERN_SEED,
        sink_size=SINK_SIZE,
        recent_size=RECENT_SIZE,
    )
    torch.cuda.synchronize()
    model_allocated_bytes = torch.cuda.memory_allocated()

    common_metadata = {
        "model_id": "qwen2.5",
        "method": "duoattention",
        "method_config": "sparsity0.5_sink64_recent256",
        "model_path": args.model_path,
        "input_sha256": tensor_sha256(input_ids),
        "pattern_path": str(args.pattern_dir / "full_attention_heads.tsv"),
        "pattern_sha256": hashlib.sha256((args.pattern_dir / "full_attention_heads.tsv").read_bytes()).hexdigest(),
        "upstream_commit": prepared.upstream_commit,
        "rope_scaling": ROPE_SCALING,
        "sparsity": SPARSITY,
        "pattern_seed": PATTERN_SEED,
        "sink_size": SINK_SIZE,
        "recent_size": RECENT_SIZE,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": str(model.dtype),
        "attention_backend": "duo_attention_flash_attn_qwen_cache",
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
            query = input_ids[context_length:prefill_length].unsqueeze(0).cuda()
            warmup = input_ids[
                prefill_length : prefill_length + WARMUP_TOKENS
            ].cuda()
            measured = input_ids[
                prefill_length + WARMUP_TOKENS :
                prefill_length + WARMUP_TOKENS + MEASURED_TOKENS
            ].cuda()

            cache = QwenDuoAttentionCache(
                binary_pattern=prepared.binary_pattern,
                sink_size=SINK_SIZE,
                recent_size=RECENT_SIZE,
            )
            with torch.inference_mode():
                outputs = model(
                    input_ids=context,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    num_logits_to_keep=1,
                )
                cache = outputs.past_key_values
                del outputs, context

                outputs = model(
                    input_ids=query,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    num_logits_to_keep=1,
                )
                cache = outputs.past_key_values
                del outputs, query

                for token in warmup:
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                        num_logits_to_keep=1,
                    )
                    cache = outputs.past_key_values
                    del outputs

                torch.cuda.synchronize()
                logical_cache_length_start = cache.get_seq_length()
                kv_cache_bytes = cache.allocated_kv_bytes()
                decode_start_allocated_bytes = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()

                def decode_one_token(token):
                    nonlocal cache
                    outputs = model(
                        input_ids=token.view(1, 1),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                        num_logits_to_keep=1,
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

            del cache, warmup, measured
            gc.collect()
            torch.cuda.empty_cache()

    write_results(records, args.output_dir)


if __name__ == "__main__":
    main()
