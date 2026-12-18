#!/usr/bin/env python3
"""Shuffle Step-44 distance bins while preserving GQA physical retention."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def physical_mask(pattern: torch.Tensor, q_heads_per_kv_head: int) -> torch.Tensor:
    layers, q_heads, distances = pattern.shape
    return pattern.reshape(
        layers,
        q_heads // q_heads_per_kv_head,
        q_heads_per_kv_head,
        distances,
    ).any(dim=2)


def distance_shuffle(
    pattern: torch.Tensor,
    *,
    seed: int,
    q_heads_per_kv_head: int,
) -> torch.Tensor:
    layers, q_heads, distances = pattern.shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shuffled = torch.empty_like(pattern)
    for layer in range(layers):
        for first_head in range(0, q_heads, q_heads_per_kv_head):
            permutation = torch.randperm(distances, generator=generator)
            head_slice = slice(first_head, first_head + q_heads_per_kv_head)
            shuffled[layer, head_slice] = pattern[layer, head_slice, permutation]
    return shuffled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--q-heads-per-kv-head", type=int, required=True)
    args = parser.parse_args()

    source_artifact = torch.load(args.source, map_location="cpu", weights_only=False)
    source = source_artifact["pattern"]
    if source.ndim != 3 or source.dtype != torch.uint8:
        raise ValueError("source pattern must be a uint8 [layers, q_heads, distances] tensor")
    if not torch.all((source == 0) | (source == 1)):
        raise ValueError("source pattern must be binary")
    if source.shape[1] % args.q_heads_per_kv_head:
        raise ValueError("q_heads_per_kv_head must divide the Q-head dimension")

    shuffled = distance_shuffle(
        source,
        seed=args.seed,
        q_heads_per_kv_head=args.q_heads_per_kv_head,
    )
    source_physical = physical_mask(source.bool(), args.q_heads_per_kv_head)
    shuffled_physical = physical_mask(shuffled.bool(), args.q_heads_per_kv_head)

    if not torch.equal(source.sum(dim=2), shuffled.sum(dim=2)):
        raise RuntimeError("per-head retained counts changed")
    if not torch.equal(source_physical.sum(dim=2), shuffled_physical.sum(dim=2)):
        raise RuntimeError("per-layer/KV-head physical retained counts changed")
    if torch.equal(source, shuffled):
        raise RuntimeError("shuffle did not change the pattern")

    logical_kept = int(shuffled.sum().item())
    physical_kept = int(shuffled_physical.sum().item())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "pattern": shuffled,
            "keep_ratio": source_artifact["keep_ratio"],
            "control": "distance_shuffled",
            "seed": args.seed,
            "q_heads_per_kv_head": args.q_heads_per_kv_head,
            "source_pattern": str(args.source.resolve()),
            "source_pattern_sha256": sha256(args.source),
            "shuffle_scope": "independent layer-by-physical-KV-head distance permutation shared by grouped Q heads",
            "logical_kept": logical_kept,
            "logical_total": shuffled.numel(),
            "physical_kept": physical_kept,
            "physical_total": shuffled_physical.numel(),
        },
        args.output,
    )

    print(
        {
            "output": str(args.output.resolve()),
            "seed": args.seed,
            "shape": list(shuffled.shape),
            "logical_retention": logical_kept / shuffled.numel(),
            "physical_retention": physical_kept / shuffled_physical.numel(),
        }
    )


if __name__ == "__main__":
    main()
