#!/usr/bin/env python3
"""Audit step-1/step-5 Q-head training logs for the known V1 failure modes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-log", type=Path, required=True)
    parser.add_argument("--large-update-threshold", type=float, default=0.05)
    parser.add_argument("--l0-task-ratio-threshold", type=float, default=0.50)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"line {line_number} is not a JSON object")
        records.append(record)
    if not records:
        raise ValueError(f"training log contains no records: {path}")
    return records


def _finite(record: dict[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def audit_records(
    records: list[dict[str, Any]],
    *,
    large_update_threshold: float,
    l0_task_ratio_threshold: float,
) -> dict[str, Any]:
    records = sorted(records, key=lambda record: int(record["optimizer_step"]))
    by_step = {int(record["optimizer_step"]): record for record in records}
    missing_steps = [step for step in (0, 4) if step not in by_step]
    updates = [
        value
        for record in records
        if (value := _finite(record, "mean_abs_log_alpha_update")) is not None
    ]
    l0_ratios: list[float] = []
    for record in records:
        task = _finite(record, "task_gradient_norm")
        l0 = _finite(record, "l0_gradient_norm")
        if task is not None and l0 is not None and task > 0:
            l0_ratios.append(l0 / task)

    expected_keep = [
        _finite(record, "expected_keep_ratio_before_update")
        for record in records
    ]
    expected_keep = [value for value in expected_keep if value is not None]
    hard_keep = [
        _finite(record, "hard_keep_ratio_after_update")
        for record in records
    ]
    hard_keep = [value for value in hard_keep if value is not None]
    flags = {
        "missing_step_1_or_5": bool(missing_steps),
        "large_log_alpha_update": bool(
            updates and max(updates) >= large_update_threshold
        ),
        "l0_can_dominate_task": bool(
            l0_ratios and max(l0_ratios) >= l0_task_ratio_threshold
        ),
        "expected_keep_declines_while_hard_mask_stays_open": bool(
            len(expected_keep) >= 2
            and expected_keep[-1] < expected_keep[0] - 1e-4
            and hard_keep
            and min(hard_keep) >= 1.0 - 1e-6
        ),
    }
    def _step_view(record: dict[str, Any] | None) -> dict[str, Any] | None:
        if record is None:
            return None
        keys = (
            "optimizer_step",
            "weighted_task_loss",
            "task_gradient_norm",
            "l0_gradient_norm",
            "l0_lambda",
            "total_gradient_norm",
            "mean_abs_log_alpha_update",
            "max_abs_log_alpha_update",
            "expected_keep_ratio_before_update",
            "hard_keep_ratio_after_update",
            "hard_mask_change_ratio",
            "keep_probability_after_update",
        )
        return {key: record[key] for key in keys if key in record}

    return {
        "schema_version": 1,
        "num_records": len(records),
        "optimizer_steps": [int(record["optimizer_step"]) for record in records],
        "missing_required_steps": missing_steps,
        "metrics": {
            "max_mean_abs_log_alpha_update": max(updates) if updates else None,
            "max_l0_to_task_gradient_norm_ratio": max(l0_ratios) if l0_ratios else None,
            "step_1": _step_view(by_step.get(0)),
            "step_5": _step_view(by_step.get(4)),
        },
        "thresholds": {
            "large_update": large_update_threshold,
            "l0_task_ratio": l0_task_ratio_threshold,
        },
        "flags": flags,
        "status": "review_before_long_run" if any(flags.values()) else "no_known_v1_signal",
    }


def main() -> None:
    args = parse_args()
    if args.large_update_threshold <= 0 or args.l0_task_ratio_threshold <= 0:
        raise ValueError("audit thresholds must be positive")
    report = audit_records(
        _read_records(args.train_log),
        large_update_threshold=args.large_update_threshold,
        l0_task_ratio_threshold=args.l0_task_ratio_threshold,
    )
    report["train_log"] = str(args.train_log.resolve())
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        if args.output_json.exists():
            raise FileExistsError(f"refusing to overwrite {args.output_json}")
        args.output_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
