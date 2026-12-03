"""Aim 4: task-frequency pupil rhythmicity and its relation to behaviour (Figures 2 and S3).

Each run's cleaned pupil trace (not the linearly detrended one) is resampled
to a 50-ms grid and cut into 40-s windows stepped by 20 s. Within each window,
slow drift is removed by subtracting a centred rolling mean (4 s by default),
the residual is linearly detrended and z-scored, and a Hann-tapered FFT is
computed. Rhythmicity is the log ratio of the peak power within 1.25 +/- 0.15 Hz
to the median power at 0.75-1.10 and 1.40-1.75 Hz.

A window is kept only if >= 75% of its 50-ms grid points lie on valid
(non-artefact) data and it contains >= 20 trial onsets; remaining gaps inside a
kept window are filled by linear interpolation. Each window is also labelled by
its dominant VTC zone (the zone of most of its trials).

Outputs (outputs/06_rhythmicity/<label>/):
  windows.csv                 one row per window
  subject_run_summary.csv     mean rhythmicity per participant x run
  subject_behavior.csv        participant mean rhythmicity and behaviour across usable runs
  behavior_correlations.csv   Pearson and Spearman correlations (Figure 2)
  vtc_zone_stats.csv          paired high- vs low-VTC window comparison (Figure S3A)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from gradcpt.behavior import summarize_behavior
from gradcpt.config import OUTPUT_DIR, TABLE_DIR, TASK_FREQUENCY_HZ, ensure_dir
from gradcpt.pupil import load_trace

GRID_MS = 50.0
WINDOW_S = 40.0
STEP_S = 20.0
MIN_TRIALS_PER_WINDOW = 20
MIN_VALID_FRACTION = 0.75
PEAK_HALF_WIDTH_HZ = 0.15
BACKGROUND_HALF_WIDTH_HZ = 0.50


def regularize_trace(system_s: np.ndarray, pupil: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample the trace onto a 50-ms grid (ms from the first valid sample).

    Returns the grid, the trace linearly interpolated over all gaps, and a mask
    marking grid points that fall between two valid samples (i.e. not inside a
    gap left by artefact removal). The mask is used for the coverage criterion.
    """
    empty = np.array([], dtype=float)
    has_time = np.isfinite(system_s)
    valid = has_time & np.isfinite(pupil)
    if valid.sum() < 10:
        return empty, empty, empty.astype(bool)
    origin = system_s[valid][0]
    t_ms = (system_s[valid] - origin) * 1000.0
    order = np.argsort(t_ms)
    t_ms, y = t_ms[order], pupil[valid][order].astype(float)
    grid = np.arange(0.0, float(t_ms[-1]), GRID_MS)
    if grid.size < 10:
        return empty, empty, empty.astype(bool)
    t_all = (system_s[has_time] - origin) * 1000.0
    order_all = np.argsort(t_all)
    is_valid = np.isfinite(pupil[has_time])[order_all].astype(float)
    observed = np.interp(grid, t_all[order_all], is_valid) == 1.0
    return grid, np.interp(grid, t_ms, y), observed


def detrend_and_standardize(values: np.ndarray) -> np.ndarray:
    x = np.arange(values.size, dtype=float)
    mask = np.isfinite(values)
    out = np.full(values.shape, np.nan, dtype=float)
    if mask.sum() < 10:
        return out
    slope, intercept = np.polyfit(x[mask], values[mask], deg=1)
    detrended = values - (slope * x + intercept)
    sd = np.nanstd(detrended)
    if not np.isfinite(sd) or sd == 0:
        return out
    out[mask] = (detrended[mask] - np.nanmean(detrended[mask])) / sd
    return out


def slow_drift_residual(values: np.ndarray, window_ms: float) -> np.ndarray:
    bins = max(3, int(round(window_ms / GRID_MS)))
    if bins % 2 == 0:
        bins += 1
    slow = pd.Series(values, dtype="float64").rolling(window=bins, center=True, min_periods=max(3, bins // 4)).mean()
    return detrend_and_standardize(values - slow.to_numpy(dtype=float))


def task_frequency_ratio(values: np.ndarray, slow_window_ms: float) -> dict[str, float] | None:
    z = slow_drift_residual(values, slow_window_ms)
    z = z[np.isfinite(z)]
    if z.size < 128:
        return None
    z = z - np.mean(z)
    taper = np.hanning(z.size)
    power = np.abs(np.fft.rfft(z * taper)) ** 2 / np.sum(taper ** 2)
    freq = np.fft.rfftfreq(z.size, d=GRID_MS / 1000.0)
    peak_band = np.abs(freq - TASK_FREQUENCY_HZ) <= PEAK_HALF_WIDTH_HZ
    background = (np.abs(freq - TASK_FREQUENCY_HZ) <= BACKGROUND_HALF_WIDTH_HZ) & ~peak_band
    if not peak_band.any() or not background.any():
        return None
    peak_idx = np.flatnonzero(peak_band)[np.argmax(power[peak_band])]
    background_power = float(np.median(power[background]))
    if background_power <= 0:
        return None
    ratio = float(power[peak_idx] / background_power)
    if not np.isfinite(ratio) or ratio <= 0:
        return None
    return {
        "peak_frequency_hz": float(freq[peak_idx]),
        "peak_power": float(power[peak_idx]),
        "background_power": background_power,
        "peak_to_background_ratio": ratio,
        "log_ratio": float(np.log(ratio)),
    }


def build_windows(trials: pd.DataFrame, slow_window_ms: float) -> pd.DataFrame:
    rows = []
    min_samples = int(round(WINDOW_S * 1000.0 / GRID_MS * MIN_VALID_FRACTION))
    for (subject, run), run_trials in trials.groupby(["subject", "run"], sort=True):
        trace = load_trace(subject, run, "cleaned")
        if trace is None:
            continue
        system_s, pupil = trace
        grid_ms, y, observed = regularize_trace(system_s, pupil)
        if y.size == 0:
            continue
        grid_s = system_s[np.isfinite(system_s)][0] + grid_ms / 1000.0
        run_start, run_end = float(grid_s.min()), float(grid_s.max())
        for window_index, start in enumerate(np.arange(run_start, run_end - WINDOW_S + 0.001, STEP_S), start=1):
            end = start + WINDOW_S
            in_window = (grid_s >= start) & (grid_s < end)
            if int(observed[in_window].sum()) < min_samples:
                continue
            win_trials = run_trials[(run_trials["trial_onset_s"] >= start) & (run_trials["trial_onset_s"] < end)]
            if len(win_trials) < MIN_TRIALS_PER_WINDOW:
                continue
            rhythm = task_frequency_ratio(y[in_window], slow_window_ms)
            if rhythm is None:
                continue
            high_fraction = float((win_trials["zone"] == "high_variability").mean())
            rows.append({
                "subject": subject, "run": run, "window_index": window_index,
                "window_start_relative_s": float(start - run_start), "n_trials": len(win_trials),
                "high_vtc_fraction": high_fraction,
                "dominant_zone": "high_variability" if high_fraction >= 0.5 else "low_variability",
                **rhythm,
            })
    return pd.DataFrame(rows)


def correlations(df: pd.DataFrame, outcomes: list[str]) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        d = df[["mean_log_ratio", outcome]].dropna()
        r = stats.pearsonr(d["mean_log_ratio"], d[outcome])
        rho = stats.spearmanr(d["mean_log_ratio"], d[outcome])
        fit = stats.linregress(d["mean_log_ratio"], d[outcome])
        rows.append({"outcome": outcome, "n": len(d), "pearson_r": r.statistic, "pearson_p": r.pvalue,
                     "spearman_rho": rho.statistic, "spearman_p": rho.pvalue,
                     "slope": fit.slope, "intercept": fit.intercept})
    return pd.DataFrame(rows)


def paired_zone_test(windows: pd.DataFrame) -> pd.DataFrame:
    """Participant-level paired comparison of high- vs low-VTC-dominated windows."""
    per_run = windows.groupby(["subject", "run", "dominant_zone"], as_index=False)["log_ratio"].mean()
    per_subject = per_run.groupby(["subject", "dominant_zone"], as_index=False)["log_ratio"].mean()
    wide = per_subject.pivot(index="subject", columns="dominant_zone", values="log_ratio")
    diff = (wide["high_variability"] - wide["low_variability"]).dropna().to_numpy()
    t = stats.ttest_1samp(diff, 0.0)
    w = stats.wilcoxon(diff)
    return pd.DataFrame([{
        "n_pairs": diff.size, "mean_high_minus_low": diff.mean(), "median_high_minus_low": np.median(diff),
        "t": t.statistic, "df": diff.size - 1, "t_p": t.pvalue, "wilcoxon_statistic": w.statistic, "wilcoxon_p": w.pvalue,
    }])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slow-window-ms", type=float, default=4000.0,
                        help="rolling-mean window for slow-drift removal (sensitivity: 1333)")
    parser.add_argument("--label", default="primary")
    args = parser.parse_args()
    out_dir = ensure_dir(OUTPUT_DIR / "06_rhythmicity" / args.label)

    trials = pd.read_csv(TABLE_DIR / "trial_table.csv")
    windows = build_windows(trials, args.slow_window_ms)
    windows.to_csv(out_dir / "windows.csv", index=False)

    run_summary = windows.groupby(["subject", "run"], as_index=False).agg(
        n_windows=("window_index", "count"), mean_log_ratio=("log_ratio", "mean"))
    run_summary.to_csv(out_dir / "subject_run_summary.csv", index=False)

    # Participant rhythmicity (mean over all windows) and behaviour over the same runs
    usable = trials.merge(run_summary[["subject", "run"]], on=["subject", "run"])
    behavior = pd.DataFrame([{"subject": s, "n_runs": g["run"].nunique(), **summarize_behavior(g)}
                             for s, g in usable.groupby("subject")])
    rhythm = windows.groupby("subject", as_index=False).agg(
        n_windows=("window_index", "count"), mean_log_ratio=("log_ratio", "mean"))
    subject_df = rhythm.merge(behavior, on="subject")
    subject_df.to_csv(out_dir / "subject_behavior.csv", index=False)

    corr = correlations(subject_df, ["rt_mean", "rt_cv", "omission_rate_pct", "commission_rate_pct", "dprime"])
    corr.to_csv(out_dir / "behavior_correlations.csv", index=False)
    zone = paired_zone_test(windows)
    zone.to_csv(out_dir / "vtc_zone_stats.csv", index=False)

    print(f"{len(windows)} windows, {len(run_summary)} runs, {subject_df['subject'].nunique()} participants")
    print(corr[["outcome", "n", "spearman_rho", "spearman_p"]].to_string(index=False))
    print(zone.to_string(index=False))


if __name__ == "__main__":
    main()
