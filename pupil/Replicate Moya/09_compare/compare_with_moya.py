"""Step 9 (ours): put our results next to the values Moya's README reports for the full data set.

Outputs (outputs/09_compare/): comparison_with_moya.csv, comparison_with_moya.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import OUTPUT_DIR, RUN_QC_CSV, TABLE_DIR, ensure_dir

# "Expected results (full data set)" in Moya's README
MOYA = {
    ("Sample", "runs recorded / passing QC / entering models"): "146 / 115 / 113",
    ("Sample", "participants"): "33",
    ("Behaviour", "d′"): "3.31 (0.74)",
    ("Behaviour", "RT (s)"): "0.688 (0.080)",
    ("Behaviour", "RT CV"): "0.213 (0.044)",
    ("Behaviour", "omissions (%)"): "2.16 (3.65)",
    ("Behaviour", "commissions (%)"): "18.96 (9.89)",
    ("Aim 1", "RT: pupil_z"): "β = −0.028, p < .001",
    ("Aim 1", "Omission: pupil_z"): "b = −0.038, p = .22",
    ("Aim 1", "Commission: pupil_z"): "b = 0.014, p = .67",
    ("Aim 1", "Commission: pupil_z²"): "b = 0.050, p = .005",
    ("Aim 1", "VTC: pupil_z"): "β = 0.050, p < .001",
    ("Event-locked", "commission error − correct withhold"): "cluster 850–6000 ms, p = .0002",
    ("Event-locked", "commission error − correct key press"): "cluster 750–6000 ms, p = .0002",
    ("Rhythmicity × behaviour (Spearman)", "RT"): "ρ = −.39 (p = .023)",
    ("Rhythmicity × behaviour (Spearman)", "omissions"): "ρ = −.43 (p = .013)",
    ("Rhythmicity × behaviour (Spearman)", "d′"): "ρ = .43 (p = .012)",
    ("Rhythmicity × behaviour (Spearman)", "commissions"): "ρ = −.20 (p = .26)",
    ("Rhythmicity × behaviour (Spearman)", "RT CV"): "ρ = −.12 (p = .50)",
}


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".", 1) if p >= 0.01 else f"p = {p:.4f}".replace("0.", ".", 1)


def fmt_num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace("-", "−")


def ours() -> dict:
    out = {}
    qc = pd.read_csv(RUN_QC_CSV)
    trials = pd.read_csv(TABLE_DIR / "trial_table.csv")
    in_models = trials[np.isfinite(trials["pupil_z"])].groupby(["subject", "run"]).ngroups
    out[("Sample", "runs recorded / passing QC / entering models")] = \
        f"{len(qc)} / {int(qc['included'].sum())} / {in_models}"
    out[("Sample", "participants")] = str(trials.loc[np.isfinite(trials["pupil_z"]), "subject"].nunique())

    beh = pd.read_csv(OUTPUT_DIR / "03_behavior" / "behavior_summary.csv").set_index("measure")
    for key, m, nd in [("d′", "dprime", 2), ("RT (s)", "rt_mean", 3), ("RT CV", "rt_cv", 3),
                       ("omissions (%)", "omission_rate_pct", 2), ("commissions (%)", "commission_rate_pct", 2)]:
        out[("Behaviour", key)] = f"{beh.loc[m, 'mean']:.{nd}f} ({beh.loc[m, 'std']:.{nd}f})"

    aim1 = pd.read_csv(OUTPUT_DIR / "04_tonic_pupil_and_lag" / "aim1_terms.csv")
    for _, r in aim1.iterrows():
        term = "pupil_z²" if r["term"].startswith("I(") else "pupil_z"
        sym = "β" if r["outcome"] in ("RT", "VTC") else "b"
        out[("Aim 1", f"{r['outcome']}: {term}")] = f"{sym} = {fmt_num(r['estimate'])}, {fmt_p(r['p_value'])}"

    clusters = pd.read_csv(OUTPUT_DIR / "05_commission_error_response" / "primary" / "cluster_summary.csv")
    for name, label in [("primary", "commission error − correct withhold"), ("motor", "commission error − correct key press")]:
        c = clusters[(clusters["contrast"] == name) & clusters["significant_cluster_p05"].astype(bool)]
        out[("Event-locked", label)] = ("; ".join(f"cluster {r.start_time_ms:.0f}–{r.end_time_ms:.0f} ms, {fmt_p(r.cluster_p_value)}"
                                                  for r in c.itertuples()) or "no significant cluster")

    corr = pd.read_csv(OUTPUT_DIR / "06_rhythmicity" / "primary" / "behavior_correlations.csv").set_index("outcome")
    n = int(corr["n"].max())
    for key, m in [("RT", "rt_mean"), ("omissions", "omission_rate_pct"), ("d′", "dprime"),
                   ("commissions", "commission_rate_pct"), ("RT CV", "rt_cv")]:
        r = corr.loc[m]
        out[("Rhythmicity × behaviour (Spearman)", key)] = f"ρ = {fmt_num(r['spearman_rho'], 2)} ({fmt_p(r['spearman_p'])}), n = {n}"
    return out


def main() -> None:
    out_dir = ensure_dir(OUTPUT_DIR / "09_compare")
    o = ours()
    table = pd.DataFrame([{"section": s, "result": k, "moya": v, "ours": o.get((s, k), "NA")} for (s, k), v in MOYA.items()])
    table.to_csv(out_dir / "comparison_with_moya.csv", index=False)
    lines = ["| Section | Result | Moya (reported) | Ours |", "|---|---|---|---|"]
    lines += [f"| {r.section} | {r.result} | {r.moya} | {r.ours} |" for r in table.itertuples()]
    (out_dir / "comparison_with_moya.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
