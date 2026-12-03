"""Variance time course (VTC; Esterman et al., 2013) and in-/out-of-the-zone labels.

Correct go-trial RTs are z-scored within participant, absolute deviations are
linearly interpolated over trials without a valid RT, and the result is
smoothed with a Gaussian kernel (FWHM = 9 trials, half-width = 10 trials).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FWHM_TRIALS = 9.0
HALF_WIDTH_TRIALS = 10


def gaussian_kernel(fwhm_trials: float = FWHM_TRIALS, half_width_trials: int = HALF_WIDTH_TRIALS) -> np.ndarray:
    sigma = fwhm_trials / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    x = np.arange(-half_width_trials, half_width_trials + 1, dtype=float)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def interpolate_internal(values: np.ndarray) -> np.ndarray:
    """Linear interpolation over missing trials; leading/trailing gaps take the nearest value."""
    return pd.Series(values, dtype="float64").interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)


def correct_go_rt(trials: pd.DataFrame) -> np.ndarray:
    correct = (trials["is_city"] == 1) & (trials["has_response"] == 1)
    return np.where(correct, trials["rt"].to_numpy(dtype=float), np.nan)


def interval_vtc(behavior: pd.DataFrame) -> pd.DataFrame:
    """VTC between consecutive trials (the mean of the smoothed VTC at trials t and t+1).

    RTs are standardized with the participant's mean and SD across all runs.
    One value per inter-trial interval; used for the VTC models.
    """
    kernel = gaussian_kernel()
    rows = []
    for subject, subj in behavior.groupby("subject"):
        subj = subj.sort_values(["run", "trial_index"])
        rt = correct_go_rt(subj)
        mu, sigma = np.nanmean(rt), np.nanstd(rt)
        if not np.isfinite(sigma) or sigma == 0:
            continue
        subj = subj.assign(valid_rt=rt)
        for run, run_df in subj.groupby("run"):
            z = (interpolate_internal(run_df.sort_values("trial_index")["valid_rt"].to_numpy()) - mu) / sigma
            smooth = np.convolve(np.abs(z), kernel, mode="same")
            values = (smooth[:-1] + smooth[1:]) / 2.0
            rows.append(pd.DataFrame({
                "subject": int(subject),
                "run": int(run),
                "interval_index": np.arange(1, len(values) + 1),
                "vtc_interval": values,
            }))
    return pd.concat(rows, ignore_index=True)


def trial_vtc_zones(behavior: pd.DataFrame) -> pd.DataFrame:
    """Trial-level smoothed VTC and a within-run median split into zones.

    RTs are standardized with the participant's mean and SD across the runs in
    `behavior` (the runs that passed pupil QC). Trials at or below the run
    median are 'low_variability' (in the zone); the rest are 'high_variability'.
    """
    kernel = gaussian_kernel()
    parts = []
    for _, subj in behavior.sort_values(["subject", "run", "trial_index"]).groupby("subject"):
        rt = correct_go_rt(subj)
        mu, sigma = np.nanmean(rt), np.nanstd(rt, ddof=1)
        if not np.isfinite(sigma) or sigma == 0:
            continue
        subj = subj.assign(valid_rt=rt)
        for _, run_df in subj.groupby("run"):
            z = (interpolate_internal(run_df["valid_rt"].to_numpy()) - mu) / sigma
            smooth = np.convolve(np.nan_to_num(np.abs(z), nan=0.0), kernel, mode="same")
            median = np.nanmedian(smooth)
            parts.append(run_df[["subject", "run", "trial_index"]].assign(
                vtc_smoothed_trial=smooth,
                vtc_run_median=median,
                zone=np.where(smooth <= median, "low_variability", "high_variability"),
            ))
    return pd.concat(parts, ignore_index=True)
