import hashlib
import json
import statistics
import time
from pathlib import Path

import torch


LENGTHS = (4096, 8192, 16384, 32768, 65536, 128000)
QUERY_LENGTH = 128
WARMUP_TOKENS = 16
MEASURED_TOKENS = 128
REPETITIONS = 3


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def timed_decode(step, tokens):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for token in tokens:
        step(token)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def write_results(records, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "raw.jsonl").open("w") as f:
        for record in records:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    summary = []
    for length in sorted({record["decode_start_length"] for record in records}):
        group = [record for record in records if record["decode_start_length"] == length]
        summary.append(
            {
                "decode_start_length": length,
                "decode_ms_per_token": statistics.median(
                    record["decode_ms_per_token"] for record in group
                ),
                "kv_cache_bytes": statistics.median(
                    record["kv_cache_bytes"] for record in group
                ),
                "decode_start_allocated_bytes": statistics.median(
                    record["decode_start_allocated_bytes"] for record in group
                ),
                "decode_peak_allocated_bytes": statistics.median(
                    record["decode_peak_allocated_bytes"] for record in group
                ),
            }
        )

    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
