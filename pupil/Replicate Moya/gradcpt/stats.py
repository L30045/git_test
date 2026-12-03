"""Statistical helpers: standardization and sign-flip cluster permutation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def z_within(values: pd.Series, groups: pd.Series | list[pd.Series]) -> pd.Series:
    """z-score within groups (SD with ddof = 1); groups with < 3 values or SD = 0 give NaN."""
    def z(v: pd.Series) -> pd.Series:
        good = v.notna()
        out = pd.Series(np.nan, index=v.index)
        if good.sum() < 3:
            return out
        sd = v[good].std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return out
        out[good] = (v[good] - v[good].mean()) / sd
        return out

    return values.astype(float).groupby(groups).transform(z)


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def one_sample_t(values: np.ndarray) -> np.ndarray:
    means = np.nanmean(values, axis=0)
    se = np.nanstd(values, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(values), axis=0))
    return np.divide(means, se, out=np.zeros_like(means), where=np.isfinite(se) & (se > 0))


def cluster_permutation(values: np.ndarray, times: np.ndarray, n_perm: int = 5000,
                        alpha: float = 0.05, seed: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sign-flip cluster-mass permutation test of participant-level differences against zero.

    values: participants x time points. Time points with |t| above the two-tailed
    critical t (df = n - 1) form clusters; cluster mass is the sum of |t|. The
    null distribution is the maximum cluster mass after randomly flipping the
    sign of each participant's difference curve.
    """
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    values = values[np.isfinite(values).sum(axis=1) >= max(5, values.shape[1] // 2)]
    n_subjects = values.shape[0]

    t_obs = one_sample_t(values)
    threshold = float(stats.t.ppf(1.0 - alpha / 2.0, max(n_subjects - 1, 1)))
    obs_runs = contiguous_true_runs(np.abs(t_obs) >= threshold)

    rng = np.random.default_rng(seed)
    max_masses = np.zeros(n_perm, dtype=float)
    for i in range(n_perm):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_subjects, 1))
        t_perm = one_sample_t(values * signs)
        masses = [np.sum(np.abs(t_perm[s:e])) for s, e in contiguous_true_runs(np.abs(t_perm) >= threshold)]
        max_masses[i] = max(masses) if masses else 0.0

    cluster_rows = []
    significant = np.zeros(values.shape[1], dtype=bool)
    for cluster_id, (s, e) in enumerate(obs_runs, start=1):
        mass = float(np.sum(np.abs(t_obs[s:e])))
        p_value = float((np.sum(max_masses >= mass) + 1) / (n_perm + 1))
        if p_value < alpha:
            significant[s:e] = True
        cluster_rows.append({
            "cluster_id": cluster_id,
            "start_time_ms": times[s],
            "end_time_ms": times[e - 1],
            "n_timepoints": e - s,
            "cluster_mass": mass,
            "cluster_p_value": p_value,
            "significant_cluster_p05": p_value < alpha,
        })

    ns = np.sum(np.isfinite(values), axis=0)
    point_df = pd.DataFrame({
        "time_ms": times,
        "mean_difference": np.nanmean(values, axis=0),
        "se_difference": np.nanstd(values, axis=0, ddof=1) / np.sqrt(ns),
        "n_subjects": ns,
        "t_observed": t_obs,
        "cluster_significant_p05": significant,
    })
    return point_df, pd.DataFrame(cluster_rows)
