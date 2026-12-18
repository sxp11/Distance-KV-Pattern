#!/usr/bin/env python3
"""Fully shuffle a GQA pattern while exactly preserving logical and physical budgets."""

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


def to_physical_cells(pattern: torch.Tensor, group_size: int) -> torch.Tensor:
    layers, q_heads, distances = pattern.shape
    return (
        pattern.reshape(layers, q_heads // group_size, group_size, distances)
        .permute(0, 1, 3, 2)
        .reshape(-1, group_size)
    )


def from_physical_cells(
    cells: torch.Tensor,
    *,
    layers: int,
    q_heads: int,
    distances: int,
    group_size: int,
) -> torch.Tensor:
    return (
        cells.reshape(layers, q_heads // group_size, distances, group_size)
        .permute(0, 1, 3, 2)
        .reshape(layers, q_heads, distances)
    )


def full_shuffle(pattern: torch.Tensor, *, seed: int, group_size: int) -> torch.Tensor:
    layers, q_heads, distances = pattern.shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cells = to_physical_cells(pattern, group_size)
    retained_q_heads = cells.sum(dim=1)
    shuffled_counts = retained_q_heads[
        torch.randperm(cells.shape[0], generator=generator)
    ]
    random_order = torch.rand(
        cells.shape,
        generator=generator,
        dtype=torch.float32,
    ).argsort(dim=1)
    shuffled_cells = random_order < shuffled_counts.unsqueeze(1)
    return from_physical_cells(
        shuffled_cells,
        layers=layers,
        q_heads=q_heads,
        distances=distances,
        group_size=group_size,
    )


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

    shuffled = full_shuffle(
        source.bool(),
        seed=args.seed,
        group_size=args.q_heads_per_kv_head,
    ).to(torch.uint8)
    source_cells = to_physical_cells(source.bool(), args.q_heads_per_kv_head)
    shuffled_cells = to_physical_cells(shuffled.bool(), args.q_heads_per_kv_head)

    if not torch.equal(
        torch.bincount(source_cells.sum(1), minlength=args.q_heads_per_kv_head + 1),
        torch.bincount(shuffled_cells.sum(1), minlength=args.q_heads_per_kv_head + 1),
    ):
        raise RuntimeError("physical-cell Q-head-count histogram changed")

    logical_changed = int((source != shuffled).sum().item())
    physical_changed = int(
        (source_cells.any(1) != shuffled_cells.any(1)).sum().item()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "pattern": shuffled,
            "keep_ratio": source_artifact["keep_ratio"],
            "control": "full_joint_shuffle",
            "seed": args.seed,
            "q_heads_per_kv_head": args.q_heads_per_kv_head,
            "source_pattern": str(args.source.resolve()),
            "source_pattern_sha256": sha256(args.source),
            "shuffle_scope": "global layer-by-KV-head-by-distance physical-cell shuffle with randomized grouped Q-head positions",
            "logical_kept": int(shuffled.sum().item()),
            "logical_total": shuffled.numel(),
            "physical_kept": int(shuffled_cells.any(1).sum().item()),
            "physical_total": shuffled_cells.shape[0],
            "logical_changed": logical_changed,
            "physical_changed": physical_changed,
        },
        args.output,
    )

    print(
        {
            "output": str(args.output.resolve()),
            "logical_change_ratio": logical_changed / shuffled.numel(),
            "physical_change_ratio": physical_changed / shuffled_cells.shape[0],
        }
    )


if __name__ == "__main__":
    main()
