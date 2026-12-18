#!/usr/bin/env python3
"""Run an isolated Head-only or Distance-only Llama-3.1 ablation."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path


ABLATION_ROOT = Path(__file__).resolve().parent
METHOD_ROOT = ABLATION_ROOT.parent
MODEL_ROOT = METHOD_ROOT / "models" / "llama31_8b_128k"
sys.path.insert(0, str(METHOD_ROOT / "src"))
sys.path.insert(0, str(METHOD_ROOT))
sys.path.insert(0, str(MODEL_ROOT))

from backend.suffix_runner import (  # noqa: E402
    QHeadGatedSuffixRunner,
    validate_transformers_runtime,
)
from ablation.structured_gates import (  # noqa: E402
    initialize_structured_gates_from_retrieval,
    structured_shared_kv_gates,
    structured_exact_topk_mask,
)
from distance_kv_pattern.training.pattern_learning import (  # noqa: E402
    distributed_training,
)
from distance_kv_pattern.training.pattern_learning.scripts import (  # noqa: E402
    train_q_head_pattern_distributed as common_trainer,
)


def parse_entry_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def common_args_from_config(config: dict[str, object]) -> argparse.Namespace:
    argv: list[str] = []
    for name, value in config.items():
        if name in {"pattern_structure", "head_group_size"} or value is None:
            continue
        option = "--" + name.replace("_", "-")
        if name == "manifest_group":
            for group in value:
                argv.append(option)
                argv.extend(str(item) for item in group)
        elif isinstance(value, bool):
            argv.append(option if value else "--no-" + name.replace("_", "-"))
        elif isinstance(value, list) and value:
            argv.append(option)
            argv.extend(str(item) for item in value)
        elif not isinstance(value, list):
            argv.extend((option, str(value)))
    return common_trainer.parse_args(argv)


if __name__ == "__main__":
    entry_args = parse_entry_args()
    config = json.loads(entry_args.config.read_text(encoding="utf-8"))
    if "base_config" in config:
        base_path = entry_args.config.parent / str(config.pop("base_config"))
        base_config = json.loads(base_path.read_text(encoding="utf-8"))
        base_config.update(config)
        config = base_config
    pattern_structure = str(config["pattern_structure"])
    if pattern_structure not in {"head_only", "distance_only"}:
        raise ValueError("pattern_structure must be head_only or distance_only")
    head_group_size = int(config.get("head_group_size", 1))
    training_args = common_args_from_config(config)
    training_args.dry_run = entry_args.dry_run

    gate_state: dict[str, object] = {}

    def initialize_adapter(checkpoint: str | Path, **kwargs: object):
        initialization = initialize_structured_gates_from_retrieval(
            checkpoint,
            pattern_structure=pattern_structure,
            head_group_size=head_group_size,
            **kwargs,
        )
        gate_state["gates"] = initialization.gates
        gate_state["full_shape"] = list(initialization.gates.shape)
        return initialization

    original_training_signature = common_trainer.training_signature

    def training_signature_adapter(*args: object, **kwargs: object):
        signature = original_training_signature(*args, **kwargs)
        signature["trainer"] = "isolated_structural_ablation"
        signature["pattern_structure"] = pattern_structure
        signature["head_group_size"] = head_group_size
        signature["full_pattern_shape"] = gate_state["full_shape"]
        return signature

    def topk_adapter(scores, keep_ratio):
        return structured_exact_topk_mask(
            scores,
            keep_ratio,
            gates=gate_state["gates"],
        )

    common_trainer.initialize_q_head_gates_from_retrieval = initialize_adapter
    common_trainer.training_signature = training_signature_adapter
    common_trainer.exact_topk_mask = topk_adapter
    distributed_training._effective_q_head_gates = structured_shared_kv_gates
    common_trainer.main(
        runner_factory=QHeadGatedSuffixRunner,
        runtime_validator=validate_transformers_runtime,
        args=training_args,
    )
