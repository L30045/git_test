"""Loading behavioural data and computing behavioural summaries."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat

from .config import BEHAVIOR_RUN_DIR, RESPONSE_MATRIX_CSV

BEHAVIOR_FILE_PATTERN = re.compile(r"id_(\d+)_run_(\d+)_")


def load_response_matrix() -> pd.DataFrame:
    """Scored trial-by-trial responses (one row per trial).

    Columns c1-c7 follow the gradCPT response matrix: c1 = trial type
    (2 = city/go, 1 = mountain/no-go), c3 = key-press time (0 = no response),
    c5 = reaction time in seconds.
    """
    resp = pd.read_csv(RESPONSE_MATRIX_CSV)
    return resp.sort_values(["subject", "run", "trial_index"]).reset_index(drop=True)


def trial_behavior(resp: pd.DataFrame) -> pd.DataFrame:
    """Trial type, response and RT coding used throughout the analyses."""
    out = resp[["subject", "run", "trial_index"]].copy()
    is_city = resp["c1"].to_numpy(dtype=float) == 2
    is_mountain = resp["c1"].to_numpy(dtype=float) == 1
    has_response = resp["c3"].to_numpy(dtype=float) > 0
    rt = resp["c5"].to_numpy(dtype=float).copy()
    rt[~has_response] = np.nan
    out["trial_type"] = np.where(is_city, "city", np.where(is_mountain, "mountain", "other"))
    out["is_city"] = is_city.astype(int)
    out["is_mountain"] = is_mountain.astype(int)
    out["has_response"] = has_response.astype(int)
    out["rt"] = rt
    out["omission_city"] = (is_city & ~has_response).astype(int)
    out["commission_mountain"] = (is_mountain & has_response).astype(int)
    return out


def behavior_run_files() -> dict[tuple[int, int], Path]:
    """One task output file per participant/run (practice run 0 skipped).

    When a run has several exports, the first non-SceneVector file in
    alphabetical order is used.
    """
    candidates: dict[tuple[int, int], list[Path]] = {}
    for path in sorted(BEHAVIOR_RUN_DIR.glob("id_*_run_*.mat")):
        match = BEHAVIOR_FILE_PATTERN.match(path.name)
        if not match or int(match.group(2)) == 0:
            continue
        candidates.setdefault((int(match.group(1)), int(match.group(2))), []).append(path)
    selected = {}
    for key, paths in candidates.items():
        non_scene = [p for p in paths if "SceneVector" not in p.name]
        selected[key] = sorted(non_scene or paths)[0]
    return selected


def load_trial_onsets(path: Path) -> np.ndarray:
    """Trial onset (start of the image fade-in) in system time, from ttt(:,1)."""
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    return np.asarray(mat["ttt"], dtype=float)[:, 0]


def dprime_loglinear(hits: int, signal_n: int, false_alarms: int, noise_n: int) -> float:
    """d' with the log-linear correction (go hits vs no-go false alarms)."""
    if signal_n <= 0 or noise_n <= 0:
        return np.nan
    hit_rate = (hits + 0.5) / (signal_n + 1.0)
    fa_rate = (false_alarms + 0.5) / (noise_n + 1.0)
    return float(stats.norm.ppf(hit_rate) - stats.norm.ppf(fa_rate))


def summarize_behavior(trials: pd.DataFrame) -> dict[str, float]:
    """RT, RT variability, error rates and d' for a set of trials."""
    city = trials["is_city"] == 1
    mountain = trials["is_mountain"] == 1
    responded = trials["has_response"] == 1
    n_city, n_mountain = int(city.sum()), int(mountain.sum())
    n_hits = int((city & responded).sum())
    n_commissions = int((mountain & responded).sum())
    rt = trials.loc[city & responded, "rt"].to_numpy(dtype=float)
    rt = rt[np.isfinite(rt)]
    rt_mean = float(np.mean(rt)) if rt.size else np.nan
    rt_sd = float(np.std(rt, ddof=1)) if rt.size > 1 else np.nan
    return {
        "n_city": n_city,
        "n_mountain": n_mountain,
        "rt_mean": rt_mean,
        "rt_cv": rt_sd / rt_mean if np.isfinite(rt_sd) and rt_mean else np.nan,
        "omission_rate_pct": 100.0 * (n_city - n_hits) / n_city if n_city else np.nan,
        "commission_rate_pct": 100.0 * n_commissions / n_mountain if n_mountain else np.nan,
        "dprime": dprime_loglinear(n_hits, n_city, n_commissions, n_mountain),
    }
