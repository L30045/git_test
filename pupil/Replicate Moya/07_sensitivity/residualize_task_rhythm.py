"""Sensitivity: remove the 1.25-Hz task rhythm from each run's detrended pupil trace.

For every participant x run, the detrended trace is regressed on sine and cosine
terms at 1.25 Hz and its 2nd and 3rd harmonics (phase referenced to the first
trial onset); the fitted periodic component is subtracted. The residual trace is
then sampled at trial onsets and interval midpoints exactly like the primary pupil
measure and z-scored within participant.

Outputs (outputs/07_sensitivity/):
  trial_table_rhythm_residualized.csv
  interval_table_rhythm_residualized.csv
  task_rhythm_coefficients.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import OUTPUT_DIR, TABLE_DIR, TASK_FREQUENCY_HZ, ensure_dir
from gradcpt.pupil import load_trace, sample_at_times
from gradcpt.stats import z_within


def main() -> None:
    out_dir = ensure_dir(OUTPUT_DIR / "07_sensitivity")
    trials = pd.read_csv(TABLE_DIR / "trial_table.csv")
    intervals = pd.read_csv(TABLE_DIR / "interval_table.csv")
    trials["pupil_rhythm_resid"] = np.nan
    intervals["pupil_rhythm_resid"] = np.nan
    coefficients = []

    for (subject, run), grp in trials.groupby(["subject", "run"], sort=True):
        trace = load_trace(subject, run, "detrended")
        if trace is None:
            continue
        system_s, signal = trace
        phase_time = system_s - grp["trial_onset_s"].min()
        columns = [np.ones_like(phase_time)]
        for harmonic in (1, 2, 3):
            angle = 2 * np.pi * TASK_FREQUENCY_HZ * harmonic * phase_time
            columns += [np.sin(angle), np.cos(angle)]
        design = np.column_stack(columns)
        valid = np.isfinite(signal) & np.isfinite(phase_time)
        beta, *_ = np.linalg.lstsq(design[valid], signal[valid], rcond=None)
        residual = signal - design[:, 1:] @ beta[1:]

        t_mask = (trials["subject"] == subject) & (trials["run"] == run)
        trials.loc[t_mask, "pupil_rhythm_resid"] = sample_at_times(system_s, residual, trials.loc[t_mask, "trial_onset_s"].to_numpy(float))
        i_mask = (intervals["subject"] == subject) & (intervals["run"] == run)
        intervals.loc[i_mask, "pupil_rhythm_resid"] = sample_at_times(system_s, residual, intervals.loc[i_mask, "interval_midpoint_s"].to_numpy(float))
        coefficients.append({"subject": subject, "run": run, **{f"beta_{i}": b for i, b in enumerate(beta)}})

    trials["pupil_rhythm_resid_z"] = z_within(trials["pupil_rhythm_resid"], trials["subject"])
    intervals["pupil_rhythm_resid_z"] = z_within(intervals["pupil_rhythm_resid"], intervals["subject"])
    trials.to_csv(out_dir / "trial_table_rhythm_residualized.csv", index=False)
    intervals.to_csv(out_dir / "interval_table_rhythm_residualized.csv", index=False)
    pd.DataFrame(coefficients).to_csv(out_dir / "task_rhythm_coefficients.csv", index=False)
    print(f"Residualized {len(coefficients)} runs")


if __name__ == "__main__":
    main()
