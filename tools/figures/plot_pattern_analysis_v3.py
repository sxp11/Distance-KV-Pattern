#!/usr/bin/env python3
"""Compare learned Distance-KV patterns across three backbone models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results/local/figure6"
NUM_DISTANCE_BINS = 16

MODELS = (
    {
        "label": "Llama-2",
        "path": PROJECT_ROOT
        / "distance_kv_pattern/models/llama2_7b_32k/patterns/budget20_step0060.pt",
        "color": "#D1495B",
        "marker": "o",
    },
    {
        "label": "Llama-3.1",
        "path": PROJECT_ROOT
        / "distance_kv_pattern/models/llama31_8b_128k/patterns/"
        "budget20_original_data_step0132.pt",
        "color": "#2F62B5",
        "marker": "s",
    },
    {
        "label": "Qwen2.5",
        "path": PROJECT_ROOT
        / "distance_kv_pattern/models/qwen25_7b_128k/patterns/budget20_step0080.pt",
        "color": "#2A9D8F",
        "marker": "D",
    },
)


def load_pattern(path: Path) -> np.ndarray:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["pattern"].cpu().numpy().astype(float)


def bin_last_axis(values: np.ndarray, num_bins: int) -> np.ndarray:
    return np.asarray(
        [part.mean() for part in np.array_split(values, num_bins)],
        dtype=float,
    )


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#777777")
    axis.spines["bottom"].set_color("#777777")
    axis.tick_params(axis="both", pad=1.3, colors="#333333")
    axis.grid(axis="y", color="#E2E6EB", linewidth=0.45, zorder=0)
    axis.set_axisbelow(True)


def plot_curve(
    axis: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    color: str,
    marker: str,
) -> None:
    markevery = max(1, len(x) // 5)
    axis.plot(
        x,
        y,
        color=color,
        linewidth=1.05,
        marker=marker,
        markersize=2.4,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=0.65,
        markevery=markevery,
        zorder=3,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 5.7,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.1,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "legend.fontsize": 5.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    patterns = []
    for model in MODELS:
        pattern = load_pattern(model["path"])
        patterns.append(pattern)
        coverage = pattern.mean(axis=2)
        partial = np.mean((coverage > 0) & (coverage < 1))
        print(
            f"{model['label']}: shape={pattern.shape}, "
            f"retention={100 * pattern.mean():.2f}%, "
            f"distance-selective={100 * partial:.1f}%"
        )

    figure, axes = plt.subplots(1, 3, figsize=(5.5, 1.82))
    figure.subplots_adjust(
        left=0.083,
        right=0.995,
        bottom=0.255,
        top=0.775,
        wspace=0.39,
    )

    reference_style = {
        "color": "#777777",
        "linestyle": (0, (3, 2)),
        "linewidth": 0.7,
        "zorder": 1,
    }
    for axis in axes:
        axis.axhline(20, **reference_style)
        style_axis(axis)

    for model, pattern in zip(MODELS, patterns):
        num_layers = pattern.shape[0]
        layer_x = np.linspace(0, 100, num_layers)
        layer_retention = 100 * pattern.mean(axis=(1, 2))
        plot_curve(
            axes[0],
            layer_x,
            layer_retention,
            color=model["color"],
            marker=model["marker"],
        )

        pair_coverage = 100 * np.sort(pattern.mean(axis=2).ravel())
        pair_x = np.linspace(0, 100, pair_coverage.size)
        plot_curve(
            axes[1],
            pair_x,
            pair_coverage,
            color=model["color"],
            marker=model["marker"],
        )

        distance_retention = 100 * pattern.mean(axis=(0, 1))
        distance_retention = bin_last_axis(distance_retention, NUM_DISTANCE_BINS)
        distance_x = np.linspace(0, 100, NUM_DISTANCE_BINS)
        plot_curve(
            axes[2],
            distance_x,
            distance_retention,
            color=model["color"],
            marker=model["marker"],
        )

    axes[0].set_title("(a) Across layers", pad=4.5)
    axes[0].set_xlabel("Normalized layer depth (%)", labelpad=2)
    axes[0].set_ylabel("Entries retained (%)", labelpad=2)
    axes[0].set_xlim(0, 100)
    axes[0].set_ylim(0, 72)
    axes[0].set_xticks((0, 50, 100))
    axes[0].set_yticks((0, 20, 40, 60))

    axes[1].set_title("(b) Across layer--head pairs", pad=4.5)
    axes[1].set_xlabel("Pair percentile (%)", labelpad=2)
    axes[1].set_ylabel("Distances retained (%)", labelpad=2)
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(0, 104)
    axes[1].set_xticks((0, 50, 100))
    axes[1].set_yticks((0, 20, 50, 100))

    axes[2].set_title("(c) Across relative distances", pad=4.5)
    axes[2].set_xlabel("Normalized relative distance (%)", labelpad=2)
    axes[2].set_ylabel("Entries retained (%)", labelpad=2)
    axes[2].set_xlim(0, 100)
    axes[2].set_ylim(0, 40)
    axes[2].set_xticks((0, 50, 100))
    axes[2].set_xticklabels(("Near", "50", "Far"))
    axes[2].set_yticks((0, 10, 20, 30, 40))

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=model["color"],
            linewidth=1.05,
            marker=model["marker"],
            markersize=2.8,
            markerfacecolor="white",
            markeredgewidth=0.65,
            label=model["label"],
        )
        for model in MODELS
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=reference_style["color"],
            linestyle=reference_style["linestyle"],
            linewidth=reference_style["linewidth"],
            label="Overall 20%",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=4,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.25,
        handletextpad=0.45,
    )

    output_stem = OUTPUT_DIR / "pattern_analysis_cross_model_v3"
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
