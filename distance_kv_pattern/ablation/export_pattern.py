#!/usr/bin/env python3
"""Export a structured-ablation checkpoint as a standard full-shape pattern."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ABLATION_ROOT = Path(__file__).resolve().parent
METHOD_ROOT = ABLATION_ROOT.parent
sys.path.insert(0, str(METHOD_ROOT / "src"))
sys.path.insert(0, str(METHOD_ROOT))

from ablation.structured_gates import StructuredQHeadHardConcreteGates  # noqa: E402
from distance_kv_pattern.training.pattern_learning.hard_concrete import (  # noqa: E402
    HardConcreteConfig,
)
from distance_kv_pattern.training.pattern_learning.q_head_trainer import (  # noqa: E402
    exact_topk_mask,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep-ratio", type=float, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    signature = checkpoint["signature"]
    structure = signature["pattern_structure"]
    full_shape = tuple(int(value) for value in signature["full_pattern_shape"])
    head_group_size = int(signature["head_group_size"])
    scores = checkpoint["keep_probability"].float()
    gates = StructuredQHeadHardConcreteGates(
        full_shape,
        pattern_structure=structure,
        head_group_size=head_group_size,
        initial_keep_probability=scores,
        config=HardConcreteConfig(),
    )
    pattern = gates.expand(exact_topk_mask(scores, args.keep_ratio)).to(torch.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "pattern": pattern,
            "keep_ratio": args.keep_ratio,
            "pattern_structure": structure,
            "head_group_size": head_group_size,
            "source_checkpoint": str(args.checkpoint.resolve()),
        },
        args.output,
    )

