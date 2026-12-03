"""Pupil artefact removal, run QC, linear detrending and trace sampling."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RUN_QC_CSV, TRACE_DIR


@dataclass
class PreprocessConfig:
    max_gap_ms: float = 1000.0          # gaps up to this length are linearly interpolated
    blink_pad_ms: float = 150.0         # padding on both sides of blink/artefact segments
    rolling_window_s: float = 1.5       # rolling-median baseline for local artefacts
    smooth_window_s: float = 0.15       # moving-average smoothing of the cleaned trace
    global_mad_multiplier: float = 6.0
    local_mad_multiplier: float = 6.0
    velocity_mad_multiplier: float = 8.0
    min_valid_pupil_mm: float = 1.0
    max_valid_pupil_mm: float = 9.0
    min_valid_fraction: float = 0.6     # runs below this fraction of valid samples are excluded


RUN_FILE_PATTERN = re.compile(r"participant_(\d+)_run_(\d+)")


def raw_run_files(raw_dir: Path) -> list[Path]:
    """Raw pupil files laid out as <raw_dir>/<subject>/participant_<subject>_run_<run>.csv."""
    files = list(raw_dir.glob("[0-9][0-9][0-9]/participant_*_run_*.csv"))
    return sorted(files, key=lambda p: tuple(int(x) for x in RUN_FILE_PATTERN.search(p.name).groups()))


def subject_run_from_path(path: Path) -> tuple[int, int]:
    subject, run = RUN_FILE_PATTERN.search(path.name).groups()
    return int(subject), int(run)


def robust_mad(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    med = np.median(finite)
    return 1.4826 * np.median(np.abs(finite - med))


def contiguous_true_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.diff(padded.astype(int))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def expand_mask(mask: np.ndarray, pad_samples: int) -> np.ndarray:
    if pad_samples <= 0 or not mask.any():
        return mask.copy()
    expanded = mask.copy()
    for start, end in contiguous_true_segments(mask):
        expanded[max(0, start - pad_samples): min(mask.size, end + pad_samples)] = True
    return expanded


def interpolate_short_gaps(times_ms: np.ndarray, values: np.ndarray, max_gap_ms: float) -> np.ndarray:
    """Linearly interpolate interior gaps whose duration is at most max_gap_ms."""
    filled = values.copy()
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return filled
    for start, end in contiguous_true_segments(~valid):
        if start == 0 or end == values.size:
            continue
        left, right = start - 1, end
        if times_ms[right] - times_ms[left] <= max_gap_ms:
            filled[start:end] = np.interp(times_ms[start:end], times_ms[[left, right]], values[[left, right]])
    return filled


def load_raw_run(path: Path) -> dict[str, np.ndarray]:
    """Read one Tobii export.

    DeviceTimeStamp and SystemTimeStamp are in microseconds. Device time (in ms)
    drives the cleaning parameters; system time (in s) is the clock shared with
    the task's trial timestamps and is used for all trial alignment.
    """
    frame = pd.read_csv(path)
    device_us = pd.to_numeric(frame["DeviceTimeStamp"], errors="coerce").to_numpy(dtype=float)
    system_us = pd.to_numeric(frame["SystemTimeStamp"], errors="coerce").to_numpy(dtype=float)
    right = pd.to_numeric(frame["RightEyeDiameter"], errors="coerce").to_numpy(dtype=float)
    left = pd.to_numeric(frame["LeftEyeDiameter"], errors="coerce").to_numpy(dtype=float)
    # Use the eye with more valid samples
    pupil = right.copy() if np.isfinite(right).sum() >= np.isfinite(left).sum() else left.copy()
    return {"device_ms": device_us / 1000.0, "system_s": system_us / 1e6, "pupil": pupil}


def clean_trace(times_ms: np.ndarray, pupil: np.ndarray, config: PreprocessConfig) -> dict[str, np.ndarray | float]:
    """Mask artefacts, interpolate short gaps and smooth one run.

    Returns the smoothed native-rate trace and the fraction of samples that
    remained valid after artefact masking (before interpolation), which is the
    run-exclusion criterion.
    """
    cleaned = pupil.astype(float).copy()
    median_dt_ms = float(np.nanmedian(np.diff(times_ms)))
    sample_rate_hz = 1000.0 / median_dt_ms

    # 1. Missing and physiologically implausible values
    implausible = (cleaned < config.min_valid_pupil_mm) | (cleaned > config.max_valid_pupil_mm)
    cleaned[implausible] = np.nan

    # 2. Global outliers: more than 6 MADs from the run median
    finite = cleaned[np.isfinite(cleaned)]
    global_med = np.median(finite) if finite.size else np.nan
    global_mad = robust_mad(cleaned)
    if np.isfinite(global_med) and np.isfinite(global_mad) and global_mad > 0:
        cleaned[np.abs(cleaned - global_med) > config.global_mad_multiplier * global_mad] = np.nan

    # 3. Blinks: invalid samples plus fast velocity changes (> 8 MADs), padded by 150 ms
    pad_samples = max(1, int(round(config.blink_pad_ms / median_dt_ms)))
    blink_seed = ~np.isfinite(cleaned)
    velocity = np.diff(cleaned) / (np.diff(times_ms) / 1000.0)
    velocity_mad = robust_mad(velocity)
    if np.isfinite(velocity_mad) and velocity_mad > 0:
        fast = np.abs(velocity) > config.velocity_mad_multiplier * velocity_mad
        blink_seed[:-1] |= fast
        blink_seed[1:] |= fast
    cleaned[expand_mask(blink_seed, pad_samples)] = np.nan

    # 4. Local artefacts: more than 6 local MADs from a 1.5-s rolling median, padded by ~75 ms
    baseline_window = max(3, int(round(config.rolling_window_s * sample_rate_hz)))
    if baseline_window % 2 == 0:
        baseline_window += 1
    rolling_baseline = pd.Series(cleaned).rolling(window=baseline_window, center=True, min_periods=1).median().to_numpy()
    residual = cleaned - rolling_baseline
    local_mad = robust_mad(residual)
    if np.isfinite(local_mad) and local_mad > 0:
        local = expand_mask(np.abs(residual) > config.local_mad_multiplier * local_mad, max(1, pad_samples // 2))
        cleaned[local] = np.nan

    valid_fraction = float(np.isfinite(cleaned).mean())

    # 5. Interpolate gaps <= 1000 ms and smooth with a 0.15-s moving average
    interpolated = interpolate_short_gaps(times_ms, cleaned, config.max_gap_ms)
    smooth_window = max(1, int(round(config.smooth_window_s * sample_rate_hz)))
    smoothed = (
        pd.Series(interpolated).rolling(window=smooth_window, center=True, min_periods=1).mean().to_numpy()
        if smooth_window > 1
        else interpolated
    )
    return {
        "cleaned": smoothed,
        "valid_fraction": valid_fraction,
        "sample_rate_hz": sample_rate_hz,
        "interpolated_fraction": float((np.isfinite(interpolated) & ~np.isfinite(cleaned)).mean()),
    }


def linear_detrend(time_s: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Residuals of a straight-line fit of pupil size on recording time (one run)."""
    valid = np.isfinite(time_s) & np.isfinite(values)
    residual = np.full(values.shape, np.nan, dtype=float)
    if valid.sum() >= 3:
        slope, intercept = np.polyfit(time_s[valid], values[valid], deg=1)
        residual[valid] = values[valid] - (slope * time_s[valid] + intercept)
    return residual


def sample_at_times(system_s: np.ndarray, trace: np.ndarray, sample_times_s: np.ndarray) -> np.ndarray:
    """Linearly interpolate a trace at arbitrary system times (NaN outside the recording)."""
    valid = np.isfinite(system_s) & np.isfinite(trace)
    if valid.sum() < 2:
        return np.full(np.shape(sample_times_s), np.nan, dtype=float)
    return np.interp(sample_times_s, system_s[valid], trace[valid], left=np.nan, right=np.nan)


# ---------------------------------------------------------------------------
# Access to the outputs of 01_preprocessing
# ---------------------------------------------------------------------------

def trace_path(subject: int, run: int) -> Path:
    return TRACE_DIR / f"sub-{subject:03d}_run-{run}.npz"


def load_trace(subject: int, run: int, kind: str = "detrended") -> tuple[np.ndarray, np.ndarray] | None:
    """Return (system_s, trace) for kind 'detrended' or 'cleaned', or None if missing."""
    path = trace_path(subject, run)
    if not path.exists():
        return None
    with np.load(path) as data:
        return data["system_s"], data[kind]


def included_runs() -> pd.DataFrame:
    """Participant/run pairs that passed the valid-sample criterion."""
    qc = pd.read_csv(RUN_QC_CSV)
    return qc.loc[qc["included"] == 1, ["subject", "run"]].reset_index(drop=True)
