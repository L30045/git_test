"""Aim 2: event-locked pupil response to commission errors (Figures S1 and S2).

For every trial, detrended pupil is sampled from -500 to 6000 ms around trial
onset in 50-ms steps and baseline-corrected by subtracting the mean of the
-200 to 0 ms window. Condition means are formed per participant x run, then
averaged over runs per participant. Participant-level difference curves are
tested against zero with sign-flip cluster permutation tests (5000 permutations).

Contrasts
  primary      mountain incorrect - mountain correct (commission error vs correct withhold)
  motor        mountain incorrect - city correct (both involve a key press)
  no_response  city incorrect - mountain correct (both involve no key press)

With --residualize-rhythm the 1.25-Hz task rhythm and its first three harmonics
are regressed out of each participant x run's trial matrix before averaging
(sensitivity analysis).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import OUTPUT_DIR, TABLE_DIR, TASK_FREQUENCY_HZ, ensure_dir
from gradcpt.pupil import load_trace, sample_at_times
from gradcpt.stats import cluster_permutation

REL_TIMES_S = np.arange(-0.5, 6.0001, 0.05)
BASELINE = (REL_TIMES_S >= -0.2) & (REL_TIMES_S <= 0)

CONTRASTS = {
    "primary": ("mountain_incorrect", "mountain_correct"),
    "motor": ("mountain_incorrect", "city_correct"),
    "no_response": ("city_incorrect", "mountain_correct"),
}
SEEDS = {
    False: {"primary": 20260809, "motor": 20260918, "no_response": 20260919},
    True: {"primary": 20260920, "motor": 20260921, "no_response": 20260922},
}


def classify(trials: pd.DataFrame) -> pd.Series:
    city, mountain, responded = trials["is_city"] == 1, trials["is_mountain"] == 1, trials["has_response"] == 1
    return pd.Series(np.select(
        [city & responded, city & ~responded, mountain & ~responded, mountain & responded],
        ["city_correct", "city_incorrect", "mountain_correct", "mountain_incorrect"], default=None),
        index=trials.index)


def rhythm_design(n_harmonics: int = 3) -> np.ndarray:
    cols = [np.ones_like(REL_TIMES_S)]
    for h in range(1, n_harmonics + 1):
        angle = 2 * np.pi * TASK_FREQUENCY_HZ * h * REL_TIMES_S
        cols += [np.sin(angle), np.cos(angle)]
    return np.column_stack(cols)


def remove_task_rhythm(matrix: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Fit sine/cosine regressors to all trials of a run jointly and subtract the periodic part."""
    y = matrix.reshape(-1)
    x = np.tile(design, (matrix.shape[0], 1))
    valid = np.isfinite(y)
    if valid.sum() < design.shape[1] * 5:
        return matrix.copy()
    beta, *_ = np.linalg.lstsq(x[valid], y[valid], rcond=None)
    return matrix - (design[:, 1:] @ beta[1:])[None, :]


def subject_run_means(trials: pd.DataFrame, residualize: bool) -> pd.DataFrame:
    design = rhythm_design()
    rows = []
    for (subject, run), grp in trials.groupby(["subject", "run"], sort=True):
        trace = load_trace(subject, run, "detrended")
        if trace is None:
            continue
        epochs, conditions = [], []
        for onset, condition in zip(grp["trial_onset_s"], grp["condition"]):
            epoch = sample_at_times(*trace, onset + REL_TIMES_S)
            baseline = np.nanmean(epoch[BASELINE]) if np.isfinite(epoch[BASELINE]).any() else np.nan
            if not np.isfinite(baseline):
                continue
            epochs.append(epoch - baseline)
            conditions.append(condition)
        if not epochs:
            continue
        matrix = np.vstack(epochs)
        if residualize:
            matrix = remove_task_rhythm(matrix, design)
        conditions = np.asarray(conditions)
        for condition in np.unique(conditions):
            values = matrix[conditions == condition]
            counts = np.isfinite(values).sum(axis=0)
            mean = np.divide(np.nansum(values, axis=0), counts, out=np.full(len(REL_TIMES_S), np.nan), where=counts > 0)
            rows.append(pd.DataFrame({
                "subject": subject, "run": run, "condition": condition,
                "time_ms": np.round(REL_TIMES_S * 1000.0, 3), "pupil": mean,
                "n_samples": counts, "n_trials": len(values),
            }))
    return pd.concat(rows, ignore_index=True)


def subject_means(run_means: pd.DataFrame) -> pd.DataFrame:
    return (run_means.dropna(subset=["pupil"])
            .groupby(["subject", "condition", "time_ms"], as_index=False)["pupil"].mean())


def group_means(subj: pd.DataFrame) -> pd.DataFrame:
    out = subj.groupby(["condition", "time_ms"], as_index=False).agg(
        mean_pupil=("pupil", "mean"), sd_subject=("pupil", "std"), n_subjects=("subject", "nunique"))
    out["se_pupil"] = out["sd_subject"] / np.sqrt(out["n_subjects"])
    return out


def difference_matrix(subj: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    wide = subj.pivot_table(index=["subject", "time_ms"], columns="condition", values="pupil")
    diff = (wide[a] - wide[b]).rename("difference").reset_index()
    matrix = diff.pivot(index="subject", columns="time_ms", values="difference")
    return np.asarray(matrix.columns, dtype=float), matrix.to_numpy(dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--residualize-rhythm", action="store_true")
    args = parser.parse_args()
    residualize = args.residualize_rhythm
    out_dir = ensure_dir(OUTPUT_DIR / "05_commission_error_response" / ("rhythm_residualized" if residualize else "primary"))

    trials = pd.read_csv(TABLE_DIR / "trial_table.csv")
    trials["condition"] = classify(trials)
    trials = trials.dropna(subset=["condition", "trial_onset_s"])

    run_means = subject_run_means(trials, residualize)
    run_means.to_csv(out_dir / "subject_run_condition_means.csv", index=False)
    subj = subject_means(run_means)
    group_means(subj).to_csv(out_dir / "group_condition_means.csv", index=False)

    summary = []
    for name, (a, b) in CONTRASTS.items():
        times, matrix = difference_matrix(subj, a, b)
        points, clusters = cluster_permutation(matrix, times, n_perm=5000, alpha=0.05, seed=SEEDS[residualize][name])
        points.to_csv(out_dir / f"{name}_difference_curve.csv", index=False)
        clusters.to_csv(out_dir / f"{name}_clusters.csv", index=False)
        for _, row in clusters.iterrows():
            summary.append({"contrast": name, "difference": f"{a} - {b}", **row.to_dict()})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "cluster_summary.csv", index=False)
    print(summary[summary["significant_cluster_p05"]].to_string(index=False))


if __name__ == "__main__":
    main()
