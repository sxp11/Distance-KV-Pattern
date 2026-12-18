#!/usr/bin/env python3
"""Deterministically merge fixed-parameter L0 audits across data rounds."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch


METHOD_ROOT = Path(__file__).resolve().parents[5]
SRC_ROOT = METHOD_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from distance_kv_pattern import l0_candidate_first_step_statistics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        action="append",
        required=True,
        help="Round audit directory; repeat once per independently collected round.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-tensors", type=Path, default=None)
    return parser.parse_args()


def _require_equal(label: str, values: list[Any]) -> Any:
    reference = values[0]
    if any(value != reference for value in values[1:]):
        raise ValueError(f"round audits disagree on {label}: {values!r}")
    return reference


def _candidate_by_lambda(statistics: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {
        float(record["l0_lambda"]): record
        for record in statistics["candidates"]
    }


def _round_robustness(
    per_round_statistics: list[dict[str, Any]],
    candidates: tuple[float, ...],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    by_round = [_candidate_by_lambda(statistics) for statistics in per_round_statistics]
    for candidate in candidates:
        round_records = [item[candidate] for item in by_round]
        competition = [record["gradient_competition"] for record in round_records]
        norm_ratios = [
            float(item["l0_to_task_gradient_norm_ratio"])
            for item in competition
        ]
        records.append(
            {
                "l0_lambda": candidate,
                "l0_to_task_gradient_norm_ratio_range": [
                    min(norm_ratios),
                    max(norm_ratios),
                ],
                "worst_round_l0_dominates_task_fraction": max(
                    float(item["l0_dominates_task_fraction"])
                    for item in competition
                ),
                "worst_round_composite_gradient_close_fraction": max(
                    float(item["composite_gradient_close_fraction"])
                    for item in competition
                ),
                "worst_round_l0_flips_task_open_to_close_fraction": max(
                    float(item["l0_flips_task_open_to_close_fraction"])
                    for item in competition
                ),
                "simulated_keep_probability_mean_range": [
                    min(
                        float(record["simulated_keep_probability_after_update"]["mean"])
                        for record in round_records
                    ),
                    max(
                        float(record["simulated_keep_probability_after_update"]["mean"])
                        for record in round_records
                    ),
                ],
                "simulated_hard_mask_change_ratio_max": max(
                    float(record["simulated_hard_mask_change_ratio"])
                    for record in round_records
                ),
            }
        )
    return records


def main() -> None:
    args = parse_args()
    audit_dirs = tuple(path.resolve() for path in args.audit_dir)
    if len(audit_dirs) < 2:
        raise ValueError("merging requires at least two independently collected rounds")
    if len(set(audit_dirs)) != len(audit_dirs):
        raise ValueError("audit directories must be unique")

    states: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for audit_dir in audit_dirs:
        tensor_path = audit_dir / "l0_candidate_audit.pt"
        report_path = audit_dir / "l0_candidate_audit.json"
        if not tensor_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(f"incomplete audit directory: {audit_dir}")
        state = torch.load(tensor_path, map_location="cpu", weights_only=False)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if int(state.get("schema_version", -1)) != 1:
            raise ValueError(f"unsupported tensor schema in {tensor_path}")
        if int(report.get("schema_version", -1)) != 1:
            raise ValueError(f"unsupported report schema in {report_path}")
        if report.get("optimizer_step_called") is not False:
            raise ValueError(f"audit unexpectedly performed an update: {report_path}")
        states.append(state)
        reports.append(report)

    candidates = tuple(
        float(value)
        for value in _require_equal(
            "L0 candidates",
            [state["l0_candidates"] for state in states],
        )
    )
    learning_rate = float(
        _require_equal("learning rate", [state["learning_rate"] for state in states])
    )
    gradient_clip_norm = float(
        _require_equal(
            "gradient clip norm",
            [state["gradient_clip_norm"] for state in states],
        )
    )
    hard_mask_threshold = float(
        _require_equal(
            "hard mask threshold",
            [state["hard_mask_threshold"] for state in states],
        )
    )
    reference_log_alpha = torch.as_tensor(states[0]["log_alpha"]).float()
    reference_unit_l0 = torch.as_tensor(states[0]["unit_l0_gradient"]).float()
    for index, state in enumerate(states[1:], start=1):
        if not torch.equal(reference_log_alpha, torch.as_tensor(state["log_alpha"]).float()):
            raise ValueError(f"round {index} does not use identical initialized gates")
        if not torch.equal(
            reference_unit_l0,
            torch.as_tensor(state["unit_l0_gradient"]).float(),
        ):
            raise ValueError(f"round {index} does not use identical unit L0 gradients")

    task_gradients = [torch.as_tensor(state["task_gradient"]).float() for state in states]
    if any(gradient.shape != reference_log_alpha.shape for gradient in task_gradients):
        raise ValueError("round task gradients do not match the gate shape")
    if any(not torch.isfinite(gradient).all() for gradient in task_gradients):
        raise ValueError("round task gradient contains NaN or infinity")
    aggregate_task_gradient = torch.stack(task_gradients, dim=0).mean(dim=0)
    aggregate_statistics = l0_candidate_first_step_statistics(
        aggregate_task_gradient,
        reference_unit_l0,
        reference_log_alpha,
        candidates=candidates,
        learning_rate=learning_rate,
        gradient_clip_norm=gradient_clip_norm,
        hard_mask_threshold=hard_mask_threshold,
    )
    per_round_statistics = [report["candidate_statistics"] for report in reports]
    manifest_collections = [report["plan"]["manifests"] for report in reports]
    flat_manifests = [manifest for collection in manifest_collections for manifest in collection]
    if len(set(flat_manifests)) != len(flat_manifests):
        raise ValueError("round audit manifest collections overlap")

    output = {
        "schema_version": 1,
        "aggregation": (
            "equal arithmetic mean of one full-condition task gradient per round; "
            "candidate L0 gradients are then added analytically"
        ),
        "num_rounds": len(states),
        "audit_directories": [str(path) for path in audit_dirs],
        "manifest_collections": manifest_collections,
        "weighted_task_loss_by_round": [
            float(report["weighted_task_loss"]) for report in reports
        ],
        "weighted_task_loss_mean": float(
            sum(float(report["weighted_task_loss"]) for report in reports)
            / len(reports)
        ),
        "task_gradient_norm_by_round": [
            float(statistics["task_gradient_norm"])
            for statistics in per_round_statistics
        ],
        "aggregate_candidate_statistics": aggregate_statistics,
        "round_robustness": _round_robustness(
            per_round_statistics,
            candidates,
        ),
        "optimizer_step_called": False,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    output_tensors = args.output_tensors
    if output_tensors is None:
        output_tensors = args.output_json.with_suffix(".pt")
    output_tensors.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "aggregation": "equal_round_mean",
            "task_gradient_by_round": torch.stack(task_gradients, dim=0),
            "aggregate_task_gradient": aggregate_task_gradient,
            "unit_l0_gradient": reference_unit_l0,
            "log_alpha": reference_log_alpha,
            "l0_candidates": list(candidates),
            "learning_rate": learning_rate,
            "gradient_clip_norm": gradient_clip_norm,
            "hard_mask_threshold": hard_mask_threshold,
        },
        output_tensors,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
