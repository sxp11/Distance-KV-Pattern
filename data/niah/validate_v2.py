#!/usr/bin/env python3
"""Validate the frozen controlled multi-needle NIAH v2 dataset."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "config_v2.json"
DATASET_DIR = HERE / "frozen_v2_multi_needle"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def common_prefix_length(left: list[int], right: list[int]) -> int:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return index
    return min(len(left), len(right))


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "frozen"
    assert manifest["config_sha256"] == sha256_file(CONFIG_PATH)
    assert manifest["generator_sha256"] == sha256_file(HERE / "generate_v2.py")

    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer_path"], local_files_only=True
    )
    tokenizer_path = Path(config["tokenizer_path"])
    for name, expected_hash in manifest["tokenizer"]["files"].items():
        assert sha256_file(tokenizer_path / name) == expected_hash
    for relative_path, expected_hash in manifest["source_files"].items():
        assert sha256_file(ROOT / relative_path) == expected_hash

    counts = Counter()
    sample_ids = set()
    rows = 0
    for file_record in manifest["files"]:
        path = DATASET_DIR / file_record["path"]
        assert path.stat().st_size == file_record["bytes"]
        assert sha256_file(path) == file_record["sha256"]
        file_rows = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                file_rows += 1
                rows += 1
                assert row["schema_version"] == 2
                assert row["sample_id"] not in sample_ids
                sample_ids.add(row["sample_id"])
                assert len(row["targets"]) == config["needles_per_sample"]
                assert row["input_token_length"] == (
                    row["nominal_context_length"] - config["max_new_tokens"]
                )

                prompt = row["prompt"]
                full_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
                query_char = prompt.rfind(config["query_prefix"])
                query_token = common_prefix_length(
                    full_ids,
                    tokenizer(prompt[:query_char], add_special_tokens=True)["input_ids"],
                )
                assert len(full_ids) == row["input_token_length"]
                assert query_token == row["query_start_token"]

                for target in row["targets"]:
                    counts[
                        (
                            row["nominal_context_length"],
                            target["needle_depth_percent"],
                        )
                    ] += 1
                    assert prompt.count(target["answer"]) == 1
                    assert prompt.count(target["needle"]) == 1
                    assert prompt.count(target["key"]) == 2
                    needle_char = prompt.index(target["needle"])
                    needle_token = common_prefix_length(
                        full_ids,
                        tokenizer(
                            prompt[:needle_char], add_special_tokens=True
                        )["input_ids"],
                    )
                    assert needle_token == target["needle_start_token"]
                    actual_depth = 100 * (
                        needle_token - row["context_start_token"]
                    ) / (query_token - row["context_start_token"])
                    assert abs(
                        actual_depth - target["actual_needle_depth_percent"]
                    ) < 1e-6
                    assert abs(
                        actual_depth - target["needle_depth_percent"]
                    ) <= config["depth_tolerance_percent"]
        assert file_rows == file_record["rows"]

    expected_cells = {
        (length, depth)
        for length in config["context_lengths"]
        for depth in config["needle_depth_percents"]
    }
    assert set(counts) == expected_cells
    assert set(counts.values()) == {config["replicates_per_cell"]}
    assert rows == manifest["total_samples"] == 70
    print(
        json.dumps(
            {
                "dataset_id": manifest["dataset_id"],
                "files": len(manifest["files"]),
                "grid_cells": len(counts),
                "samples": rows,
                "targets": sum(counts.values()),
                "status": "valid",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
