"""Figure S1 (robustness of the commission-error response) and Figure S2 (four-condition timecourse)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from gradcpt.config import CONDITION_COLORS, CONDITION_LABELS, CONDITION_ORDER, FIGURE_DIR, OUTPUT_DIR, ensure_dir
from gradcpt.plotting import CLUSTER_EDGE, CLUSTER_FILL, add_cluster_bars, cluster_text, plt, style_ax

STEP = OUTPUT_DIR / "05_commission_error_response"
PURPLE, ORANGE = "#7b3294", "#e66101"


def finish_time_axis(ax: plt.Axes) -> None:
    style_ax(ax)
    ax.axhline(0, color="#777777", linewidth=0.9)
    ax.axvline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_xlim(-650, 6150)
    ax.set_xlabel("Time from trial fade-in onset (ms)")


def plot_conditions(ax: plt.Axes, group: pd.DataFrame) -> None:
    for condition in CONDITION_ORDER:
        d = group[group["condition"] == condition].sort_values("time_ms")
        ax.fill_between(d["time_ms"], d["mean_pupil"] - d["se_pupil"], d["mean_pupil"] + d["se_pupil"],
                        color=CONDITION_COLORS[condition], alpha=0.15, linewidth=0)
        ax.plot(d["time_ms"], d["mean_pupil"], color=CONDITION_COLORS[condition], linewidth=2.3,
                label=CONDITION_LABELS[condition])


def figure_s1() -> None:
    primary = pd.read_csv(STEP / "primary" / "primary_difference_curve.csv")
    motor = pd.read_csv(STEP / "primary" / "motor_difference_curve.csv")
    primary_cl = pd.read_csv(STEP / "primary" / "primary_clusters.csv")
    motor_cl = pd.read_csv(STEP / "primary" / "motor_clusters.csv")
    resid_group = pd.read_csv(STEP / "rhythm_residualized" / "group_condition_means.csv")
    resid_cl = pd.read_csv(STEP / "rhythm_residualized" / "primary_clusters.csv")

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 11.5))
    ax = axes[0]
    for df, color in [(primary, PURPLE), (motor, ORANGE)]:
        ax.fill_between(df["time_ms"], df["mean_difference"] - df["se_difference"],
                        df["mean_difference"] + df["se_difference"], color=color, alpha=0.16, linewidth=0)
        ax.plot(df["time_ms"], df["mean_difference"], color=color, linewidth=2.8)
    finish_time_axis(ax)
    add_cluster_bars(ax, primary_cl, row=0, facecolor="#e9ddf0", edgecolor=PURPLE)
    add_cluster_bars(ax, motor_cl, row=1, facecolor="#f9ddc5", edgecolor=ORANGE)
    ax.set_ylabel("Baseline-corrected pupil difference")
    ax.set_title("A. Commission errors vs correct withholds and vs correct key presses", loc="left",
                 fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.015, f"Mountain contrast: {cluster_text(primary_cl)};  motor contrast: {cluster_text(motor_cl)}",
            transform=ax.transAxes, fontsize=9.4)
    ax.legend(handles=[Line2D([0], [0], color=PURPLE, lw=2.8, label="Mountain incorrect − mountain correct"),
                       Line2D([0], [0], color=ORANGE, lw=2.8, label="Mountain incorrect − city correct (motor control)")],
              frameon=False, loc="upper right", fontsize=9.3)

    ax = axes[1]
    plot_conditions(ax, resid_group)
    finish_time_axis(ax)
    add_cluster_bars(ax, resid_cl)
    ax.set_ylabel("Baseline-corrected pupil diameter")
    ax.set_title("B. After removing the 1.25-Hz task rhythm and its harmonics", loc="left",
                 fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.015, f"Mountain incorrect − mountain correct: {cluster_text(resid_cl)}", transform=ax.transAxes, fontsize=9.4)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5)

    fig.legend(handles=[Patch(facecolor=CLUSTER_FILL, edgecolor=CLUSTER_EDGE, hatch="///",
                              label="Significant sign-flip cluster, $p$ < .05; shaded bands = ±1 SE")],
               frameon=False, loc="lower center", fontsize=10)
    fig.suptitle("Commission-Error Pupil Response: Specificity and Robustness", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = ensure_dir(FIGURE_DIR) / "Figure_S1_commission_error_robustness_checks.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")


def figure_s2() -> None:
    group = pd.read_csv(STEP / "primary" / "group_condition_means.csv")
    clusters = pd.read_csv(STEP / "primary" / "primary_clusters.csv")
    fig, ax = plt.subplots(figsize=(11.5, 6.3))
    plot_conditions(ax, group)
    finish_time_axis(ax)
    add_cluster_bars(ax, clusters)
    ax.set_ylabel("Baseline-corrected pupil diameter")
    handles = [Line2D([0], [0], color=CONDITION_COLORS[c], lw=3, label=CONDITION_LABELS[c]) for c in CONDITION_ORDER]
    handles.append(Patch(facecolor=CLUSTER_FILL, edgecolor=CLUSTER_EDGE, hatch="///",
                         label="Mountain incorrect − correct cluster, $p$ < .05"))
    ax.legend(handles=handles, frameon=False, loc="upper right", ncol=2)
    fig.suptitle("Baseline-Corrected Stimulus-Locked Pupil Timecourse by Trial Outcome", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.905, "Baseline = −200 to 0 ms before trial fade-in onset; shaded bands = ±1 SE across participants",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ensure_dir(FIGURE_DIR) / "Figure_S2_baseline_corrected_stimulus_locked_pupil_timecourse.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    figure_s1()
    figure_s2()
