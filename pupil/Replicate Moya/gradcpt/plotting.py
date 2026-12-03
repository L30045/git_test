"""Shared figure styling."""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.expanduser("~"), ".cache", "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CLUSTER_FILL = "#FFE0B5"
CLUSTER_EDGE = "#cc8c44"
ZONE_COLORS = {"low_variability": "#2ca02c", "high_variability": "#d62728"}
ZONE_LABELS = {"low_variability": "Low VTC\n(in the zone)", "high_variability": "High VTC\n(out of the zone)"}
DIRECTION_COLORS = {"Earlier pupil -> later performance": "#4c78a8", "Performance -> later pupil": "#d95f02"}


def style_ax(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)


def add_cluster_bars(ax: plt.Axes, clusters, row: int = 0, facecolor: str = CLUSTER_FILL,
                     edgecolor: str = CLUSTER_EDGE) -> None:
    """Hatched bars marking significant clusters along the bottom of an axis."""
    if clusters is None or len(clusters) == 0:
        return
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    for _, c in clusters[clusters["significant_cluster_p05"].astype(bool)].iterrows():
        ax.add_patch(Rectangle((c["start_time_ms"], ymin + (0.035 + row * 0.045) * span),
                               c["end_time_ms"] - c["start_time_ms"], 0.025 * span,
                               facecolor=facecolor, edgecolor=edgecolor, hatch="///",
                               alpha=0.9, linewidth=0.8, zorder=1))


def cluster_text(clusters) -> str:
    sig = clusters[clusters["significant_cluster_p05"].astype(bool)] if len(clusters) else clusters
    if len(sig) == 0:
        return "no significant cluster"
    return "; ".join(f"{c.start_time_ms:.0f}–{c.end_time_ms:.0f} ms, $p$ = {c.cluster_p_value:.4f}".replace("0.", ".", 1)
                     for c in sig.itertuples())
