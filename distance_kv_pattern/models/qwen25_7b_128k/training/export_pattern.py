#!/usr/bin/env python3
"""Export the one fixed-budget Qwen2.5 pattern owned by a formal config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


MODEL_ROOT = Path(__file__).resolve().parents[1]
METHOD_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(METHOD_ROOT / "src"))

from distance_kv_pattern.inference.static_q_head.export_topk_pattern import (  # noqa: E402
    export_topk_pattern,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    keep_ratio = float(config["st_topk_keep_ratios"][0])
    budget = round(keep_ratio * 100)
    step = int(config["max_optimizer_steps"])
    checkpoint = args.checkpoint or (Path(config["output_dir"]) / f"milestones/step_{step:04d}.pt")
    output = args.output or (MODEL_ROOT / "patterns" / f"budget{budget}_step{step:04d}.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    export_topk_pattern(str(checkpoint), str(output), keep_ratio)
