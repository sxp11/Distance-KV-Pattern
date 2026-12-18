#!/usr/bin/env python3
"""Publication-style cross-model analysis of learned Distance-KV patterns."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_pattern_analysis_v3 import MODELS, bin_last_axis, load_pattern


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results/local/figure6"
NUM_DISTANCE_BINS = 16

PALETTE = {
    "Llama-2": "#E69F00",
    "Llama-3.1": "#0072B2",
    "Qwen2.5": "#009E73",
}

PANEL_A_TITLE = "(a) Layer-wise allocation"
PANEL_A_XLABEL = "Normalized layer depth (%)"
PANEL_A_XTICKLABELS = None
PANEL_A_YLABEL = "Entries retained (%)"
PANEL_B_TITLE = "(b) Distance-selective pairs"
PANEL_B_XLABEL = "Layer--head pairs (%)"
PANEL_C_TITLE = "(c) Distance-wise allocation"
PANEL_C_XLABEL = "Normalized relative distance"
PANEL_C_YLABEL = "Entries retained (%)"
REFERENCE_LABEL = "20% overall"
OUTPUT_NAME = "pattern_analysis_cross_model_v5"
BASE_FONT_SIZE = 5.5
TITLE_SIZE = 6.8
LABEL_SIZE = 5.8
TICK_SIZE = 4.9
TITLE_WEIGHT = "normal"
LABEL_WEIGHT = "normal"
MODEL_LABEL_SIZE = 4.8
BAR_VALUE_SIZE = 5.1
CURVE_LABEL_SIZE = 4.8
REFERENCE_LABEL_SIZE = 4.4
SHOW_ALL_LAYER_Y_TICKS = False
CURVE_LABEL_X = 103
DISTANCE_XMAX = 122
FINAL_OFFSETS = {"Llama-2": 0.8, "Llama-3.1": 0.0, "Qwen2.5": -0.8}
LAYOUT_LEFT = 0.074
PANEL_WSPACE = 0.42
TITLE_PAD = 3.5
PANEL_A_TITLE_X = 0.5
PANEL_B_TITLE_X = 0.5
PANEL_A_YLABEL_X = 0.016
PANEL_A_YLABEL_PAD = 2.0


def style_axis(axis: plt.Axes, *, grid_axis: str = "y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#777777")
    axis.spines["bottom"].set_color("#777777")
    axis.tick_params(axis="both", pad=1.1, colors="#333333")
    axis.grid(axis=grid_axis, color="#E8EAED", linewidth=0.38, zorder=0)
    axis.set_axisbelow(True)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": BASE_FONT_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "axes.titleweight": TITLE_WEIGHT,
            "axes.labelsize": LABEL_SIZE,
            "axes.labelweight": LABEL_WEIGHT,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    patterns = [load_pattern(model["path"]) for model in MODELS]

    figure = plt.figure(figsize=(5.5, 1.72))
    outer = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.22, 0.88, 1.30),
        left=LAYOUT_LEFT,
        right=0.992,
        bottom=0.245,
        top=0.855,
        wspace=PANEL_WSPACE,
    )

    layer_grid = outer[0, 0].subgridspec(3, 1, hspace=0.12)
    layer_axes = [figure.add_subplot(layer_grid[index, 0]) for index in range(3)]
    bar_axis = figure.add_subplot(outer[0, 1])
    distance_axis = figure.add_subplot(outer[0, 2])

    for index, (axis, model, pattern) in enumerate(zip(layer_axes, MODELS, patterns)):
        label = model["label"]
        color = PALETTE[label]
        values = 100 * pattern.mean(axis=(1, 2))
        x = np.linspace(0, 100, len(values))

        axis.plot(x, values, color=color, linewidth=0.72, zorder=3)
        axis.fill_between(x, 0, values, color=color, alpha=0.09, linewidth=0, zorder=1)
        axis.axhline(20, color="#929292", linestyle=(0, (3, 2)), linewidth=0.48, zorder=2)
        axis.text(
            0.02,
            0.82,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            color=color,
            fontsize=MODEL_LABEL_SIZE,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35, "alpha": 0.82},
            zorder=4,
        )
        axis.set_xlim(0, 100)
        axis.set_ylim(0, 72)
        axis.set_xticks((0, 50, 100))
        axis.set_yticks((0, 20, 60))
        style_axis(axis)

        if index < 2:
            axis.tick_params(axis="x", bottom=False, labelbottom=False)
        else:
            axis.set_xlabel(PANEL_A_XLABEL, labelpad=1.4)
            if PANEL_A_XTICKLABELS is not None:
                axis.set_xticklabels(PANEL_A_XTICKLABELS)
        if not SHOW_ALL_LAYER_Y_TICKS and index != 1:
            axis.tick_params(axis="y", left=False, labelleft=False)

    layer_axes[0].set_title(PANEL_A_TITLE, pad=TITLE_PAD, x=PANEL_A_TITLE_X)
    if PANEL_A_YLABEL_X is None:
        layer_axes[1].set_ylabel(
            PANEL_A_YLABEL,
            labelpad=PANEL_A_YLABEL_PAD,
            fontsize=LABEL_SIZE,
            fontweight=LABEL_WEIGHT,
        )
    else:
        figure.text(
            PANEL_A_YLABEL_X,
            0.545,
            PANEL_A_YLABEL,
            rotation=90,
            ha="center",
            va="center",
            fontsize=LABEL_SIZE,
            fontweight=LABEL_WEIGHT,
        )

    selective_shares = []
    for pattern in patterns:
        coverage = pattern.mean(axis=2)
        selective_shares.append(100 * np.mean((coverage > 0) & (coverage < 1)))

    y_positions = np.arange(len(MODELS))[::-1]
    for y, model, share in zip(y_positions, MODELS, selective_shares):
        label = model["label"]
        color = PALETTE[label]
        bar_axis.barh(
            y,
            share,
            height=0.40,
            color=color,
            alpha=0.88,
            linewidth=0,
            zorder=2,
        )
        bar_axis.text(
            share + 2.0,
            y,
            f"{share:.1f}%",
            ha="left",
            va="center",
            color=color,
            fontsize=BAR_VALUE_SIZE,
            fontweight="bold",
        )

    style_axis(bar_axis, grid_axis="x")
    bar_axis.set_title(PANEL_B_TITLE, pad=TITLE_PAD, x=PANEL_B_TITLE_X)
    bar_axis.set_xlabel(PANEL_B_XLABEL, labelpad=1.4)
    bar_axis.set_xlim(0, 100)
    bar_axis.set_ylim(-0.55, 2.55)
    bar_axis.set_xticks((0, 50, 100))
    bar_axis.set_yticks(y_positions)
    bar_axis.set_yticklabels([model["label"] for model in MODELS])

    for model, pattern in zip(MODELS, patterns):
        label = model["label"]
        color = PALETTE[label]
        values = 100 * pattern.mean(axis=(0, 1))
        values = bin_last_axis(values, NUM_DISTANCE_BINS)
        x = np.linspace(0, 100, NUM_DISTANCE_BINS)

        distance_axis.plot(
            x,
            values,
            color=color,
            linewidth=0.82,
            marker=model["marker"],
            markersize=1.75,
            markerfacecolor=color,
            markeredgewidth=0,
            markevery=3,
            zorder=3,
        )
        distance_axis.text(
            CURVE_LABEL_X,
            values[-1] + FINAL_OFFSETS[label],
            label,
            ha="left",
            va="center",
            color=color,
            fontsize=CURVE_LABEL_SIZE,
            fontweight="bold",
        )

    distance_axis.axhline(
        20,
        color="#929292",
        linestyle=(0, (3, 2)),
        linewidth=0.55,
        zorder=1,
    )
    if REFERENCE_LABEL:
        distance_axis.text(
            51,
            20.65,
            REFERENCE_LABEL,
            ha="center",
            va="bottom",
            color="#777777",
            fontsize=REFERENCE_LABEL_SIZE,
        )
    style_axis(distance_axis)
    distance_axis.set_title(PANEL_C_TITLE, pad=TITLE_PAD)
    distance_axis.set_xlabel(PANEL_C_XLABEL, labelpad=1.4)
    distance_axis.set_ylabel(PANEL_C_YLABEL, labelpad=1.8)
    distance_axis.set_xlim(0, DISTANCE_XMAX)
    distance_axis.set_ylim(0, 40)
    distance_axis.set_xticks((0, 50, 100))
    distance_axis.set_xticklabels(("Near", "", "Far"))
    distance_axis.set_yticks((0, 10, 20, 30, 40))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_stem = OUTPUT_DIR / OUTPUT_NAME
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.015)
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
