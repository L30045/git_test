"""Figure 2 (rhythmicity vs behaviour) and Figure S3 (rhythmicity by VTC state and by run)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import FIGURE_DIR, OUTPUT_DIR, ensure_dir
from gradcpt.plotting import ZONE_COLORS, ZONE_LABELS, plt, style_ax

STEP = OUTPUT_DIR / "06_rhythmicity" / "primary"
OUTCOMES = [("rt_mean", "RT (s)"), ("rt_cv", "RT coefficient of variation"), ("dprime", "d′"),
            ("omission_rate_pct", "Omission rate (%)"), ("commission_rate_pct", "Commission rate (%)")]
RUN_COLORS = {1: "#4C78A8", 2: "#59A14F", 3: "#F28E2B", 4: "#B07AA1"}


def figure_2() -> None:
    subjects = pd.read_csv(STEP / "subject_behavior.csv")
    corr = pd.read_csv(STEP / "behavior_correlations.csv").set_index("outcome")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8))
    for ax, (outcome, label) in zip(axes.ravel(), OUTCOMES):
        x, y = subjects["mean_log_ratio"], subjects[outcome]
        ax.scatter(x, y, color="#2F6F9F", alpha=0.78, s=42, edgecolor="white", linewidth=0.5)
        row = corr.loc[outcome]
        xline = np.linspace(x.min(), x.max(), 100)
        ax.plot(xline, row["slope"] * xline + row["intercept"], color="#222222", linewidth=1.7)
        ax.set_title(label, loc="left", fontweight="bold", fontsize=11, pad=22)
        ax.text(0, 1.03, f"Spearman ρ = {row['spearman_rho']:.2f}, $p$ = {row['spearman_p']:.3g}",
                transform=ax.transAxes, fontsize=10)
        style_ax(ax)
    axes.ravel()[-1].axis("off")
    fig.supxlabel("Participant mean task-frequency rhythmicity (log peak-to-background power ratio at 1.25 Hz)")
    fig.supylabel("Behaviour across usable runs")
    fig.suptitle("Task-Frequency Pupil Rhythmicity and Behaviour", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.95))
    out = ensure_dir(FIGURE_DIR) / "Figure_2_task_frequency_rhythmicity_and_behavior.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")


def figure_s3() -> None:
    windows = pd.read_csv(STEP / "windows.csv")
    runs = pd.read_csv(STEP / "subject_run_summary.csv")
    zone = pd.read_csv(STEP / "vtc_zone_stats.csv").iloc[0]
    run_test = pd.read_csv(STEP / "run_effect_test.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2))

    ax = axes[0]
    zones = ["low_variability", "high_variability"]
    values = [windows.loc[windows["dominant_zone"] == z, "log_ratio"].to_numpy() for z in zones]
    box = ax.boxplot(values, positions=[0, 1], patch_artist=True, showfliers=False, widths=0.42, medianprops={"color": "#222222"})
    rng = np.random.default_rng(12)
    for i, z in enumerate(zones):
        box["boxes"][i].set(facecolor=ZONE_COLORS[z], alpha=0.18, edgecolor=ZONE_COLORS[z])
        ax.scatter(i + rng.normal(0, 0.055, len(values[i])), values[i], s=12, alpha=0.22, color=ZONE_COLORS[z], edgecolors="none")
    ax.set_xticks([0, 1], [ZONE_LABELS[z] for z in zones])
    ax.set_ylabel("Window rhythmicity (log ratio)")
    ax.set_title("A. Rhythmicity by dominant VTC zone", loc="left", fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.015, f"Participant-paired high − low: mean = {zone['mean_high_minus_low']:.3f}, "
            f"$t$({int(zone['df'])}) = {zone['t']:.2f}, $p$ = {zone['t_p']:.3f}", transform=ax.transAxes, fontsize=10)
    style_ax(ax)

    ax = axes[1]
    run_ids = sorted(runs["run"].unique())  # REPLICATE: runs present (Moya: [1, 2, 3, 4])
    values = [runs.loc[runs["run"] == r, "mean_log_ratio"].to_numpy() for r in run_ids]
    box = ax.boxplot(values, positions=run_ids, patch_artist=True, showfliers=False, widths=0.5, medianprops={"color": "#222222"})
    rng = np.random.default_rng(2409)
    for i, r in enumerate(run_ids):
        box["boxes"][i].set(facecolor=RUN_COLORS[r], alpha=0.18, edgecolor=RUN_COLORS[r])
        ax.scatter(r + rng.normal(0, 0.045, len(values[i])), values[i], s=28, color=RUN_COLORS[r],
                   alpha=0.65, edgecolor="white", linewidth=0.45, zorder=3)
    ax.set_xlabel("Run")
    ax.set_ylabel("Mean rhythmicity per participant and run")
    ax.set_title("B. Rhythmicity across runs", loc="left", fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.015, f"rhythmicity ~ run + (1 | participant): χ²({int(run_test['lrt_df'])}) = "
            f"{run_test['lrt_chisq']:.2f}, $p$ = {run_test['lrt_p']:.3f}", transform=ax.transAxes, fontsize=10)
    style_ax(ax)

    fig.suptitle("Task-Frequency Rhythmicity Does Not Reliably Vary With VTC State or Run", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ensure_dir(FIGURE_DIR) / "Figure_S3_rhythmicity_state_and_run_checks.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    figure_2()
    figure_s3()
