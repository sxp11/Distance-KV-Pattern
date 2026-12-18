#!/usr/bin/env python3
"""Generate the frozen controlled multi-needle NIAH v2 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config_v2.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def common_prefix_length(left: list[int], right: list[int]) -> int:
    length = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        length += 1
    return length


def derived_seed(master_seed: int, position_group: int, replicate: int) -> int:
    payload = (
        f"niah_position_multi_needle_v2|{master_seed}|"
        f"group={position_group}|replicate={replicate}"
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def make_targets(config: dict, position_group: int, replicate: int):
    seed = derived_seed(config["master_seed"], position_group, replicate)
    rng = random.Random(seed)
    keys = [
        f"{adjective}-{noun}"
        for adjective in config["key_adjectives"]
        for noun in config["key_nouns"]
    ]
    selected_keys = rng.sample(keys, config["needles_per_sample"])
    lower = 10 ** (config["value_digits"] - 1)
    upper = 10 ** config["value_digits"] - 1
    values = rng.sample(range(lower, upper + 1), config["needles_per_sample"])
    targets = [
        {
            "needle_depth_percent": depth,
            "key": key,
            "answer": str(value),
            "needle": config["needle_template"].format(key=key, value=value),
        }
        for depth, key, value in zip(
            config["position_groups"][position_group], selected_keys, values
        )
    ]
    query_order = list(range(config["needles_per_sample"]))
    rng.shuffle(query_order)
    return seed, targets, query_order


def make_prompt(
    config: dict,
    targets: list[dict],
    query_order: list[int],
    repeats: int,
    padding_words: int,
    insertions: list[int] | None = None,
):
    if insertions is None:
        insertions = [
            round(repeats * target["needle_depth_percent"] / 100)
            for target in targets
        ]
    insertion_map = {
        insertion: target for insertion, target in zip(insertions, targets)
    }
    units = []
    for index in range(repeats + 1):
        if index in insertion_map:
            units.append(insertion_map[index]["needle"])
        if index < repeats:
            units.append(config["haystack_sentence"])
    if padding_words:
        units.append(" ".join(["grass"] * padding_words))
    context = "\n".join(units)
    query = ", ".join(targets[index]["key"] for index in query_order)
    prompt = config["prompt_template"].format(context=context, query=query)
    context_start = prompt.index(context)
    query_start = prompt.rfind(config["query_prefix"])
    needle_starts = [prompt.index(target["needle"], context_start) for target in targets]
    return prompt, context_start, needle_starts, query_start, insertions


def token_length(tokenizer, prompt: str) -> int:
    return len(tokenizer(prompt, add_special_tokens=True)["input_ids"])


def fit_prompt(config: dict, tokenizer, targets, query_order, target_length: int):
    low, high = 0, max(1, target_length // 8)
    while token_length(
        tokenizer, make_prompt(config, targets, query_order, high, 0)[0]
    ) <= target_length:
        high *= 2
    while low <= high:
        middle = (low + high) // 2
        length = token_length(
            tokenizer, make_prompt(config, targets, query_order, middle, 0)[0]
        )
        if length <= target_length:
            low = middle + 1
        else:
            high = middle - 1

    repeats = max(0, high - 2)
    base = make_prompt(config, targets, query_order, repeats, 0)
    gap = target_length - token_length(tokenizer, base[0])
    for padding_words in range(max(0, gap - 8), gap + 9):
        candidate = make_prompt(
            config, targets, query_order, repeats, padding_words
        )
        if token_length(tokenizer, candidate[0]) == target_length:
            return candidate, repeats, padding_words
    raise RuntimeError(f"unable to fit prompt exactly to {target_length} tokens")


def measure(config: dict, tokenizer, candidate, targets):
    prompt, context_char, needle_chars, query_char, insertions = candidate
    full_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    context_ids = tokenizer(
        prompt[:context_char], add_special_tokens=True
    )["input_ids"]
    query_ids = tokenizer(prompt[:query_char], add_special_tokens=True)["input_ids"]
    context_token = common_prefix_length(full_ids, context_ids)
    query_token = common_prefix_length(full_ids, query_ids)
    needle_tokens = [
        common_prefix_length(
            full_ids,
            tokenizer(prompt[:needle_char], add_special_tokens=True)["input_ids"],
        )
        for needle_char in needle_chars
    ]
    actual_depths = [
        100.0 * (needle_token - context_token) / (query_token - context_token)
        for needle_token in needle_tokens
    ]
    error = max(
        abs(actual - target["needle_depth_percent"])
        for actual, target in zip(actual_depths, targets)
    )
    return (
        error,
        full_ids,
        context_token,
        needle_tokens,
        query_token,
        actual_depths,
        insertions,
    )


def build_sample(
    config: dict,
    tokenizer,
    nominal_length: int,
    position_group: int,
    replicate: int,
):
    seed, targets, query_order = make_targets(config, position_group, replicate)
    target_length = nominal_length - config["max_new_tokens"]
    candidate, repeats, padding_words = fit_prompt(
        config, tokenizer, targets, query_order, target_length
    )
    sentence_step_tokens = len(
        tokenizer(
            config["haystack_sentence"] + "\n", add_special_tokens=False
        )["input_ids"]
    )

    for _ in range(3):
        measurement = measure(config, tokenizer, candidate, targets)
        context_tokens = measurement[4] - measurement[2]
        insertions = [
            max(
                0,
                min(
                    repeats,
                    insertion
                    + round(
                        (target["needle_depth_percent"] - actual)
                        * context_tokens
                        / (100 * sentence_step_tokens)
                    ),
                ),
            )
            for insertion, target, actual in zip(
                measurement[6], targets, measurement[5]
            )
        ]
        candidate = make_prompt(
            config,
            targets,
            query_order,
            repeats,
            padding_words,
            insertions,
        )

    measurement = measure(config, tokenizer, candidate, targets)
    prompt = candidate[0]
    if len(measurement[1]) != target_length:
        raise AssertionError("input length contract failed")
    if measurement[0] > config["depth_tolerance_percent"]:
        raise AssertionError(
            (nominal_length, position_group, replicate, measurement[5])
        )

    frozen_targets = []
    for target, needle_token, actual_depth in zip(
        targets, measurement[3], measurement[5]
    ):
        if prompt.count(target["answer"]) != 1:
            raise AssertionError("answer must occur exactly once")
        frozen_targets.append(
            {
                **target,
                "actual_needle_depth_percent": round(actual_depth, 6),
                "needle_start_token": needle_token,
            }
        )

    return {
        "schema_version": 2,
        "sample_id": (
            f"niah_v2_l{nominal_length:06d}_g{position_group:02d}_"
            f"r{replicate:02d}"
        ),
        "nominal_context_length": nominal_length,
        "input_token_length": len(measurement[1]),
        "max_new_tokens": config["max_new_tokens"],
        "position_group": position_group,
        "replicate": replicate,
        "replicate_seed": seed,
        "query_order": query_order,
        "targets": frozen_targets,
        "prompt": prompt,
        "context_start_token": measurement[2],
        "query_start_token": measurement[4],
        "haystack_sentence_repeats": repeats,
        "padding_words": padding_words,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir", type=Path, default=HERE / "frozen_v2_multi_needle"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tokenizer_path = Path(config["tokenizer_path"])
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty frozen output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = []
    total = 0
    for nominal_length in config["context_lengths"]:
        output_path = args.output_dir / f"length_{nominal_length:06d}.jsonl"
        rows = 0
        with output_path.open("w", encoding="utf-8") as handle:
            for position_group in range(len(config["position_groups"])):
                for replicate in range(config["replicates_per_cell"]):
                    sample = build_sample(
                        config,
                        tokenizer,
                        nominal_length,
                        position_group,
                        replicate,
                    )
                    handle.write(
                        json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    rows += 1
                    total += 1
        files.append(
            {
                "path": output_path.name,
                "rows": rows,
                "bytes": output_path.stat().st_size,
                "sha256": sha256_file(output_path),
            }
        )

    manifest = {
        "schema_version": 2,
        "dataset_id": config["dataset_id"],
        "status": "frozen",
        "total_samples": total,
        "grid_cells": len(config["context_lengths"])
        * len(config["needle_depth_percents"]),
        "samples_per_cell": config["replicates_per_cell"],
        "targets_per_sample": config["needles_per_sample"],
        "config_path": str(args.config.relative_to(ROOT)),
        "config_sha256": sha256_file(args.config),
        "generator_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "generator_sha256": sha256_file(Path(__file__)),
        "tokenizer": {
            "path": str(tokenizer_path),
            "class": type(tokenizer).__name__,
            "vocab_size": tokenizer.vocab_size,
            "model_max_length": tokenizer.model_max_length,
            "files": {
                name: sha256_file(tokenizer_path / name)
                for name in TOKENIZER_FILES
            },
        },
        "source_files": {
            "benchmark/ruler/scripts/data/synthetic/niah.py": "019eef947568c722cb7968d137990a8a7c33003d36dc470293d80f078d737509",
            "benchmark/ruler/scripts/data/synthetic/constants.py": "6296e901d495ec6200dc3f68993ea13d8282e3c0dbe1a8c47967f111105d1fde",
            "benchmark/ruler/scripts/synthetic.yaml": "34bc71dcacdc41a829a170f04b528fbf48d62c616338005ab4991680fbf8cb0b",
        },
        "files": files,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"manifest": str(manifest_path), "samples": total, "files": len(files)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
