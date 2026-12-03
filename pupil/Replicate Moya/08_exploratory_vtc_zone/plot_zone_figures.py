"""EXPLORATORY figures: performance by VTC zone, and pupil-performance curves by zone."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import FIGURE_DIR, OUTPUT_DIR, TABLE_DIR, ensure_dir
from gradcpt.plotting import ZONE_COLORS, ZONE_LABELS, plt, style_ax

STEP = OUTPUT_DIR / "08_exploratory_vtc_zone"
OUTCOMES = [("rt_mean", "RT (s)"), ("dprime", "d′"), ("oe_rate_pct", "Omission rate (%)"), ("ce_rate_pct", "Commission rate (%)")]
ZONES = ["low_variability", "high_variability"]


def zone_performance() -> None:
    subjects = pd.read_csv(TABLE_DIR / "zone_subject_metrics.csv")
    models = pd.read_csv(STEP / "zone_performance_models.csv").set_index("outcome")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    rng = np.random.default_rng(7)
    for ax, (outcome, label) in zip(axes.ravel(), OUTCOMES):
        data = [subjects.loc[subjects["zone"] == z, outcome].dropna().to_numpy() for z in ZONES]
        box = ax.boxplot(data, positions=[0, 1], widths=0.48, patch_artist=True, showfliers=False, medianprops={"color": "#222222"})
        for patch, z in zip(box["boxes"], ZONES):
            patch.set(facecolor=ZONE_COLORS[z], alpha=0.22, edgecolor=ZONE_COLORS[z])
        wide = subjects.pivot(index="subject", columns="zone", values=outcome).dropna()
        for _, row in wide.iterrows():
            jitter = rng.normal(0, 0.025, 2)
            ax.plot(np.array([0, 1]) + jitter, row[ZONES], color="#8c8c8c", alpha=0.3, linewidth=0.7)
            ax.scatter(np.array([0, 1]) + jitter, row[ZONES], s=14, c=[ZONE_COLORS[z] for z in ZONES], alpha=0.55)
        m = models.loc[outcome]
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold", pad=22)
        ax.text(0, 1.03, f"low − high = {m['estimate_low_minus_high']:.3g}, $p$ = {m['p_value']:.2g}",
                transform=ax.transAxes, fontsize=10)
        ax.set_xticks([0, 1], [ZONE_LABELS[z] for z in ZONES], fontsize=9)
        style_ax(ax)
    fig.suptitle("Exploratory: Performance During Low- vs High-VTC Periods", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ensure_dir(FIGURE_DIR) / "Exploratory_performance_by_VTC_zone.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def zone_pupil_curves() -> None:
    df = pd.read_csv(STEP / "zone_pupil_model_data.csv")
    lrt = pd.read_csv(STEP / "zone_pupil_interaction_lrt.csv").set_index("outcome")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
    for ax, (outcome, label) in zip(axes.ravel(), OUTCOMES):
        for z in ZONES:
            sub = df[(df["zone"] == z)].dropna(subset=["pupil_z_mean", outcome])
            ax.scatter(sub["pupil_z_mean"], sub[outcome], color=ZONE_COLORS[z], alpha=0.35, s=20,
                       label=ZONE_LABELS[z].replace("\n", " "))
            coef = np.polyfit(sub["pupil_z_mean"], sub[outcome], deg=2)
            x = np.linspace(sub["pupil_z_mean"].quantile(0.02), sub["pupil_z_mean"].quantile(0.98), 120)
            ax.plot(x, np.polyval(coef, x), color=ZONE_COLORS[z], linewidth=2.3)
        r = lrt.loc[outcome]
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=20)
        ax.text(0, 1.02, f"zone × pupil: χ²({int(r['df'])}) = {r['chisq']:.2f}, $p$ = {r['p_value']:.3g}",
                transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("Mean pupil size within zone (z)")
        style_ax(ax)
    axes[0, 0].legend(frameon=False, loc="best", fontsize=9)
    fig.suptitle("Exploratory: Pupil-Performance Relationships by VTC Zone", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ensure_dir(FIGURE_DIR) / "Exploratory_pupil_by_VTC_zone_interaction.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    zone_performance()
    zone_pupil_curves()
