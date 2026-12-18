#!/usr/bin/env python3
"""Render Figure 6 with small multiples and clearer panel terminology."""

import argparse
from pathlib import Path

import plot_pattern_analysis_v5 as figure


figure.PANEL_A_TITLE = "(a) Retention by layer"
figure.PANEL_A_XLABEL = "Layer depth"
figure.PANEL_A_XTICKLABELS = ("Shallow", "", "Deep")
figure.PANEL_A_YLABEL = "Retention rate (%)"

figure.PANEL_B_TITLE = "(b) Distance-dependent retention"
figure.PANEL_B_XLABEL = "Query heads (%)"

figure.PANEL_C_TITLE = "(c) Retention by distance"
figure.PANEL_C_XLABEL = "Relative distance"
figure.PANEL_C_YLABEL = "Retention rate (%)"

# The caption explains the dashed 20% reference line, so an in-panel label is
# unnecessary. Direct labels in panels (a) and (c) keep the figure self-contained.
figure.REFERENCE_LABEL = ""
figure.OUTPUT_NAME = "pattern_analysis_cross_model_v10"

figure.BASE_FONT_SIZE = 6.1
figure.TITLE_SIZE = 7.2
figure.LABEL_SIZE = 6.5
figure.TICK_SIZE = 5.8
figure.TITLE_WEIGHT = "bold"
figure.LABEL_WEIGHT = "normal"
figure.MODEL_LABEL_SIZE = 5.8
figure.BAR_VALUE_SIZE = 6.0
figure.CURVE_LABEL_SIZE = 5.8
figure.REFERENCE_LABEL_SIZE = 5.2

figure.SHOW_ALL_LAYER_Y_TICKS = True
figure.CURVE_LABEL_X = 106
figure.DISTANCE_XMAX = 126
figure.FINAL_OFFSETS = {"Llama-2": 1.2, "Llama-3.1": 0.0, "Qwen2.5": -1.0}

figure.LAYOUT_LEFT = 0.060
figure.PANEL_WSPACE = 0.46
figure.TITLE_PAD = 7.5
figure.PANEL_A_TITLE_X = 0.48
figure.PANEL_B_TITLE_X = 0.46
figure.PANEL_A_YLABEL_X = None
figure.PANEL_A_YLABEL_PAD = 2.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=figure.OUTPUT_DIR)
    args = parser.parse_args()
    figure.OUTPUT_DIR = args.output_dir
    figure.main()
