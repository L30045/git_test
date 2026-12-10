"""Step 1: clean every raw pupil run, apply the run-exclusion criterion and detrend.

Outputs (in outputs/01_preprocessing/):
  run_qc.csv            one row per run with the valid-sample fraction and inclusion flag
  traces/*.npz          system time, cleaned trace and within-run linearly detrended trace
  qc_example_run.png    raw vs cleaned trace for one included run

REPLICATE: --tobii-velocity-mad-multiplier N (sensitivity variant, ours) applies a
different blink-velocity multiplier to Tobii runs only (device from
data/conversion_log.csv); Neon runs keep Moya's 8. Omitted = Moya's rule for all runs.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradcpt.config import DATA_DIR, PREPROCESSING_DIR, RAW_PUPIL_DIR, RUN_QC_CSV, TRACE_DIR, ensure_dir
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


def run_devices() -> dict[tuple[int, int], str]:
    """(subject, run) -> 'tobii' / 'neon' from the step-0 conversion log (empty if absent)."""
    log_path = DATA_DIR / "conversion_log.csv"
    if not log_path.exists():
        return {}
    log = pd.read_csv(log_path)
    return {(int(str(s).replace("sub-", "")), int(r)): str(d)
            for s, r, d in zip(log["subject"], log["run"], log["device"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tobii-velocity-mad-multiplier", type=float, default=None,
                        help="REPLICATE sensitivity: velocity MAD multiplier for Tobii runs only")
    args = parser.parse_args()
    ensure_dir(TRACE_DIR)
    config = PreprocessConfig()
    devices = run_devices()
    if args.tobii_velocity_mad_multiplier is not None and not devices:
        raise SystemExit("--tobii-velocity-mad-multiplier needs data/conversion_log.csv with a device column")
    rows = []
    example = None
    for path in raw_run_files(RAW_PUPIL_DIR):
        subject, run = subject_run_from_path(path)
        raw = load_raw_run(path)
        device = devices.get((subject, run), "")
        run_config = config
        if args.tobii_velocity_mad_multiplier is not None and device == "tobii":
            run_config = replace(config, velocity_mad_multiplier=args.tobii_velocity_mad_multiplier)
        result = clean_trace(raw["device_ms"], raw["pupil"], run_config)
        detrended = linear_detrend(raw["system_s"], result["cleaned"])
        np.savez_compressed(trace_path(subject, run), system_s=raw["system_s"],
                            cleaned=result["cleaned"], detrended=detrended)
        included = int(result["valid_fraction"] >= config.min_valid_fraction)
        rows.append({
            "subject": subject,
            "run": run,
            "device": device,
            "velocity_mad_multiplier": run_config.velocity_mad_multiplier,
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
