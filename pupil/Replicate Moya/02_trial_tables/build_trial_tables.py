"""Step 2: align pupil to trial onsets and build the analysis tables.

Trial onset is the start of the image fade-in (ttt(:,1) in the task output).
Pupil is taken from the within-run linearly detrended trace.

Outputs (in outputs/02_trial_tables/), restricted to runs that passed pupil QC:
  trial_table.csv        one row per trial: behaviour, pupil at onset, VTC zone, z-scores
  interval_table.csv     one row per inter-trial interval: VTC and pupil at the interval midpoint
  zone_run_metrics.csv   performance per participant x run x VTC zone
  zone_subject_metrics.csv  the same, pooled over runs
  alignment_log.csv      per-run alignment checks
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.behavior import (
    behavior_run_files,
    dprime_loglinear,
    load_response_matrix,
    load_trial_onsets,
    trial_behavior,
)
from gradcpt.config import TABLE_DIR, ensure_dir
from gradcpt.pupil import included_runs, load_trace, sample_at_times
from gradcpt.stats import z_within
from gradcpt.vtc import interval_vtc, trial_vtc_zones


def build_trials(behavior: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = behavior_run_files()
    parts, log = [], []
    for (subject, run), trials in behavior.groupby(["subject", "run"]):
        path = files.get((subject, run))
        if path is None:
            log.append({"subject": subject, "run": run, "status": "missing_task_file"})
            continue
        onsets = load_trial_onsets(path)
        if len(onsets) != len(trials):
            log.append({"subject": subject, "run": run, "status": "trial_count_mismatch"})
            continue
        trace = load_trace(subject, run, "detrended")
        pupil = sample_at_times(*trace, onsets) if trace is not None else np.full(len(onsets), np.nan)
        parts.append(trials.sort_values("trial_index").assign(trial_onset_s=onsets, pupil_at_trial=pupil))
        log.append({"subject": subject, "run": run, "status": "ok" if trace is not None else "missing_pupil",
                    "task_file": path.name, "n_trials": len(onsets),
                    "n_pupil_at_onset": int(np.isfinite(pupil).sum())})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


def build_intervals(trials: pd.DataFrame, vtc: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (subject, run), grp in trials.groupby(["subject", "run"]):
        trace = load_trace(subject, run, "detrended")
        run_vtc = vtc[(vtc["subject"] == subject) & (vtc["run"] == run)].sort_values("interval_index")
        if trace is None or run_vtc.empty:
            continue
        onsets = grp.sort_values("trial_index")["trial_onset_s"].to_numpy(dtype=float)
        midpoints = (onsets[:-1] + onsets[1:]) / 2.0
        n = min(len(run_vtc), len(midpoints))
        parts.append(run_vtc.iloc[:n].assign(interval_midpoint_s=midpoints[:n],
                                             pupil_at_interval=sample_at_times(*trace, midpoints[:n])))
    return pd.concat(parts, ignore_index=True)


def zone_metrics(labelled: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in labelled.groupby(group_cols):
        city = grp["is_city"] == 1
        mountain = grp["is_mountain"] == 1
        responded = grp["has_response"] == 1
        n_city, n_mountain = int(city.sum()), int(mountain.sum())
        n_hits, n_commissions = int((city & responded).sum()), int((mountain & responded).sum())
        rt = grp.loc[city & responded, "rt"]
        rows.append({
            **dict(zip(group_cols, keys)),
            "n_trials": len(grp),
            "n_city": n_city,
            "n_mountain": n_mountain,
            "oe_rate_pct": 100.0 * (n_city - n_hits) / n_city if n_city else np.nan,
            "ce_rate_pct": 100.0 * n_commissions / n_mountain if n_mountain else np.nan,
            "rt_mean": rt.mean() if rt.notna().any() else np.nan,
            "dprime": dprime_loglinear(n_hits, n_city, n_commissions, n_mountain),
            "vtc_mean": grp["vtc_smoothed_trial"].mean(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dir(TABLE_DIR)
    behavior = trial_behavior(load_response_matrix())
    keep = included_runs()

    # VTC between trials uses every run's RTs; zones use the runs that passed pupil QC
    vtc = interval_vtc(behavior)
    behavior_kept = behavior.merge(keep, on=["subject", "run"])
    zones = trial_vtc_zones(behavior_kept)
    labelled = behavior_kept.merge(zones, on=["subject", "run", "trial_index"])
    zone_metrics(labelled, ["subject", "run", "zone"]).to_csv(TABLE_DIR / "zone_run_metrics.csv", index=False)
    zone_metrics(labelled, ["subject", "zone"]).to_csv(TABLE_DIR / "zone_subject_metrics.csv", index=False)

    trials, log = build_trials(behavior)
    log.to_csv(TABLE_DIR / "alignment_log.csv", index=False)
    intervals = build_intervals(trials, vtc)

    trials = trials.merge(keep, on=["subject", "run"]).merge(zones, on=["subject", "run", "trial_index"], how="left")
    trials = trials.sort_values(["subject", "run", "trial_index"]).reset_index(drop=True)
    trials["pupil_z"] = z_within(trials["pupil_at_trial"], trials["subject"])
    trials["rt_z"] = z_within(trials["rt"], trials["subject"])
    trials["vtc_trial_z"] = z_within(trials["vtc_smoothed_trial"], trials["subject"])
    # Trial position within run, standardized (time-on-task covariate)
    trials["trial_z"] = z_within(trials["trial_index"], [trials["subject"], trials["run"]])
    trials.to_csv(TABLE_DIR / "trial_table.csv", index=False)

    intervals = intervals.merge(keep, on=["subject", "run"]).sort_values(["subject", "run", "interval_index"])
    intervals["pupil_z"] = z_within(intervals["pupil_at_interval"], intervals["subject"])
    intervals["vtc_z"] = z_within(intervals["vtc_interval"], intervals["subject"])
    intervals.to_csv(TABLE_DIR / "interval_table.csv", index=False)

    n_runs = trials.groupby(["subject", "run"]).ngroups
    print(f"Trial table: {len(trials)} trials from {n_runs} runs, {trials['subject'].nunique()} participants")
    print(f"Interval table: {len(intervals)} intervals")


if __name__ == "__main__":
    main()
