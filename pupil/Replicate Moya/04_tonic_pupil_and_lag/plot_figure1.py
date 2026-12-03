"""Figure 1: (A) tonic pupil-performance relationships, (B) bidirectional lag models."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from matplotlib.lines import Line2D

from gradcpt.config import FIGURE_DIR, OUTPUT_DIR, ensure_dir
from gradcpt.plotting import DIRECTION_COLORS, plt, style_ax

STEP = OUTPUT_DIR / "04_tonic_pupil_and_lag"
CURVES = [("rt", "RT (s)", "#1f77b4"), ("vtc", "VTC", "#ff7f0e"),
          ("omission", "Omission rate", "#2ca02c"), ("commission", "Commission rate", "#e41a1c")]
LAG_OUTCOMES = ["RT", "VTC", "Omission Error", "Commission Error"]


def main() -> None:
    curves = pd.read_csv(STEP / "aim1_prediction_curves.csv")
    lags = pd.read_csv(STEP / "lag_model_results.csv")

    fig = plt.figure(figsize=(13, 17))
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.28, top=0.95, bottom=0.06, left=0.08, right=0.97)
    top = grid[0].subgridspec(2, 2, hspace=0.35, wspace=0.22)
    bottom = grid[1].subgridspec(2, 2, hspace=0.35, wspace=0.22)

    for i, (name, label, color) in enumerate(CURVES):
        ax = fig.add_subplot(top[i // 2, i % 2])
        c = curves[curves["model_name"] == name].sort_values("pupil_z")
        ax.fill_between(c["pupil_z"], c["lower_cl"], c["upper_cl"], color=color, alpha=0.18, linewidth=0)
        ax.plot(c["pupil_z"], c["estimate"], color=color, linewidth=2.8)
        ax.axvline(0, color="#cfcfcf", linewidth=0.9)
        ax.set_title(label, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Pupil size at trial onset (within-participant z)")
        style_ax(ax)
    fig.text(0.02, 0.965, "A", fontsize=24, fontweight="bold")
    fig.text(0.06, 0.965, "Tonic pupil size and task performance (model estimates, 95% CI)", fontsize=14)

    for i, outcome in enumerate(LAG_OUTCOMES):
        ax = fig.add_subplot(bottom[i // 2, i % 2])
        for direction, color in DIRECTION_COLORS.items():
            d = lags[(lags["outcome"] == outcome) & (lags["direction"] == direction)].sort_values("lag_trials")
            ax.plot(d["lag_trials"], d["estimate"], marker="o", linewidth=2.2, color=color)
            ax.fill_between(d["lag_trials"], d["lower_cl"], d["upper_cl"], color=color, alpha=0.13, linewidth=0)
            for x, y, s in zip(d["lag_trials"], d["estimate"], d["stars_fdr"]):
                if s != "ns":
                    ax.text(x, y, s, color=color, fontsize=9, ha="center", va="bottom")
        ax.axhline(0, color="#777777", linewidth=0.9)
        ax.set_title(outcome, loc="left", fontsize=13, fontweight="bold")
        ax.set_xticks([1, 2, 3, 5, 10, 20])
        ax.set_xlabel("Lag (trials; 1 trial = 0.8 s)")
        ax.set_ylabel("Coefficient")
        style_ax(ax)
    fig.text(0.02, 0.475, "B", fontsize=24, fontweight="bold")
    fig.text(0.06, 0.475, "Bidirectional lag models (stars: BH-FDR q < .05, .01, .001)", fontsize=14)
    handles = [Line2D([0], [0], marker="o", color=c, lw=2.5, label=d.replace("->", "→")) for d, c in DIRECTION_COLORS.items()]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005))

    out = ensure_dir(FIGURE_DIR) / "Figure_1_tonic_pupil_and_lag_models.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
