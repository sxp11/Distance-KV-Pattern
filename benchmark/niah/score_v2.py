#!/usr/bin/env python3

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-files", type=Path, nargs="+", required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()

    cells = defaultdict(lambda: [0, 0])
    for path in args.prediction_files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                prediction = row["prediction"].lower()
                for target in row["targets"]:
                    cell = (
                        row["nominal_context_length"],
                        target["needle_depth_percent"],
                    )
                    cells[cell][0] += target["answer"].lower() in prediction
                    cells[cell][1] += 1

    scores = {
        "metric": "target_answer_containment_accuracy",
        "cells": [
            {
                "nominal_context_length": length,
                "needle_depth_percent": depth,
                "correct": correct,
                "total": total,
                "accuracy": correct / total,
            }
            for (length, depth), (correct, total) in sorted(cells.items())
        ],
    }

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
