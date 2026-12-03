"""Behavioural performance of the pupil-analysis sample (Results: behavioural performance).

Each participant's RT, RT coefficient of variation, omission rate, commission
rate and d' are computed across their included runs, then summarized across
participants.

Outputs (outputs/03_behavior/): subject_behavior.csv, behavior_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from gradcpt.behavior import summarize_behavior
from gradcpt.config import OUTPUT_DIR, TABLE_DIR, ensure_dir


def main() -> None:
    out_dir = ensure_dir(OUTPUT_DIR / "03_behavior")
    trials = pd.read_csv(TABLE_DIR / "trial_table.csv")
    subjects = pd.DataFrame([{"subject": s, "n_runs": g["run"].nunique(), **summarize_behavior(g)}
                             for s, g in trials.groupby("subject")])
    subjects.to_csv(out_dir / "subject_behavior.csv", index=False)
    measures = ["dprime", "rt_mean", "rt_cv", "omission_rate_pct", "commission_rate_pct"]
    summary = subjects[measures].agg(["mean", "std", "min", "max"]).T.reset_index(names="measure")
    summary.insert(1, "n_participants", len(subjects))
    summary.to_csv(out_dir / "behavior_summary.csv", index=False)
    print(f"{len(subjects)} participants, {trials.groupby(['subject', 'run']).ngroups} runs")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
