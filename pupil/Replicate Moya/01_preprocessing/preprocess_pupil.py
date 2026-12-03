"""Step 1: clean every raw pupil run, apply the run-exclusion criterion and detrend.

Outputs (in outputs/01_preprocessing/):
  run_qc.csv            one row per run with the valid-sample fraction and inclusion flag
  traces/*.npz          system time, cleaned trace and within-run linearly detrended trace
  qc_example_run.png    raw vs cleaned trace for one included run
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradcpt.config import PREPROCESSING_DIR, RAW_PUPIL_DIR, RUN_QC_CSV, TRACE_DIR, ensure_dir
from gradcpt.pupil import (
    PreprocessConfig,
    clean_trace,
    linear_detrend,
    load_raw_run,
    raw_run_files,
    subject_run_from_path,
    trace_path,
)


def plot_example(raw: dict, cleaned: np.ndarray, label: str, out_path: Path) -> None:
    t = raw["system_s"] - raw["system_s"][0]
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    ax.plot(t, raw["pupil"], color="0.65", linewidth=0.7, label="Raw")
    ax.plot(t, cleaned, color="#0d4f8b", linewidth=1.0, label="Cleaned")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pupil diameter (mm)")
    ax.set_title(f"{label}: raw and cleaned pupil trace", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_dir(TRACE_DIR)
    config = PreprocessConfig()
    rows = []
    example = None
    for path in raw_run_files(RAW_PUPIL_DIR):
        subject, run = subject_run_from_path(path)
        raw = load_raw_run(path)
        result = clean_trace(raw["device_ms"], raw["pupil"], config)
        detrended = linear_detrend(raw["system_s"], result["cleaned"])
        np.savez_compressed(trace_path(subject, run), system_s=raw["system_s"],
                            cleaned=result["cleaned"], detrended=detrended)
        included = int(result["valid_fraction"] >= config.min_valid_fraction)
        rows.append({
            "subject": subject,
            "run": run,
            "n_samples": len(raw["pupil"]),
            "sample_rate_hz": round(result["sample_rate_hz"], 3),
            "valid_fraction": result["valid_fraction"],
            "interpolated_fraction": result["interpolated_fraction"],
            "included": included,
        })
        if included and example is None:
            example = (raw, result["cleaned"], f"Participant {subject:03d}, run {run}")

    qc = pd.DataFrame(rows)
    qc.to_csv(RUN_QC_CSV, index=False)
    if example is not None:
        plot_example(*example, PREPROCESSING_DIR / "qc_example_run.png")

    kept = qc[qc["included"] == 1]
    print(f"Runs recorded: {len(qc)}; included: {len(kept)}; "
          f"participants with >= 1 included run: {kept['subject'].nunique()}")


if __name__ == "__main__":
    main()
