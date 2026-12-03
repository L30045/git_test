"""Step 0 (ours, not in Moya's pipeline): write our BIDS gradCPT data in the input
layout that Moya's code expects, so that steps 1-8 run unchanged.

Reads, per subject and run (runs 1-3):
  sub-XXX/nirs/sub-XXX_task-gradCPT_run-0R_recording-eyetracking_physio{_latest,}.tsv
  sub-XXX/nirs/sub-XXX_task-gradCPT_run-0R_events.tsv
  participants.tsv
and for Neon runs the raw Neon recording (sourcedata/raw/sub-XXX/eye_tracking/) for blinks.

Writes into $GRADCPT_DATA_DIR (see gradcpt/config.py):
  raw_pupil/<sss>/participant_<sss>_run_<r>.csv     LeftEyeDiameter, RightEyeDiameter (mm),
                                                    DeviceTimeStamp, SystemTimeStamp (microseconds)
  behavior/runs/id_<sss>_run_<r>_bids_beh_fMRI.mat  ttt(:,1) = trial onset (image fade-in), s
  behavior/response_matrix_long.csv                 subject, run, trial_index, c1-c7
  demographics.csv                                  subject, age, gender
  conversion_log.csv                                one row per subject x run

Mapping (ours -> Moya)
  events.onset  (= ttt(:,1) of the task, fade-in start, shifted onto the
                 eye-tracking/fNIRS clock by gradCPT_data2events.m)  -> ttt(:,1)
  physio.timestamps (s, same clock as events.onset)                  -> Device/SystemTimeStamp (us)
  trial_type city / mnt                                              -> c1 = 2 / 1
  reaction_time (s; NaN = no key press)                              -> c5 = RT, c3 = onset + RT (0 if none)
  response_code (1 hit, -1 miss, 0 CR, -2 FA)                       -> c7
Only city / mnt rows are kept ('Resting State' rows are dropped).

Deviations (also listed in the README)
  * Neon does not export blinks as missing samples, Tobii does. Moya's cleaning
    seeds blink masks on missing samples, so for Neon runs the samples inside
    Neon's own blink detections (rec.blinks) are set to NaN here (--no-neon-blinks
    to skip). Tobii runs are passed through as exported.
  * Only subjects with at least one eye-tracking file are written (Moya takes the
    participant list from the raw pupil folders). A pupil run without an events
    file is skipped; a behaviour run without pupil is kept (it still enters the
    interval VTC standardization, as in Moya's step 2).
  * Any pair of runs built from the same Neon recording is printed as a warning
    (sub-751 run 1 _latest used to duplicate run 2; fixed in the BIDS files 2026-12-03).
  * Runs 1-3 only (our protocol). sub-644 also has a run 4; it is skipped and logged.

Sensitivity option (off by default): --fill-tobii-dropouts-ms N linearly interpolates
interior Tobii dropouts shorter than N ms before Moya's cleaning. Our Tobii exports
drop samples every ~0.5 s (mostly 10-55 ms, far shorter than a blink); Moya's cleaning
treats every missing sample as a blink seed and pads it by 150 ms on both sides,
which removes most of these runs. Write such a variant to its own folders via
GRADCPT_DATA_DIR / GRADCPT_OUTPUT_DIR. Tested with 75 ms: the same 46 runs pass,
because most Tobii data are removed by Moya's velocity criterion (spiky samples), not
by the dropouts.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradcpt.config import BEHAVIOR_RUN_DIR, DATA_DIR, DEMOGRAPHICS_CSV, RAW_PUPIL_DIR, RESPONSE_MATRIX_CSV, ensure_dir

PROJECT = Path(os.environ.get("GRADCPT_BIDS_DIR", "/projectnb/nphfnirs/s/datasets/gradCPT_NN24"))
RUNS = (1, 2, 3)
PHYSIO_VARIANTS = ["_latest", ""]   # same preference as reproduce_Brink_2016.py


def physio_file(subj: str, run: int) -> Path | None:
    for v in PHYSIO_VARIANTS:
        f = PROJECT / subj / "nirs" / f"{subj}_task-gradCPT_run-{run:02d}_recording-eyetracking_physio{v}.tsv"
        if f.is_file():
            return f
    return None


def source_neon_rec(path: Path) -> str | None:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return None
    import json
    return json.loads(sidecar.read_text()).get("SourceNeonRec")


def events_file(subj: str, run: int) -> Path | None:
    f = PROJECT / subj / "nirs" / f"{subj}_task-gradCPT_run-{run:02d}_events.tsv"
    return f if f.is_file() else None


_neon_cache: dict[str, list] = {}


def neon_blinks(subj: str, t_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Blink start/stop (ns) from the Neon recording whose time span contains this run."""
    from pupil_labs import neon_recording as nr
    neon_dir = PROJECT / "sourcedata" / "raw" / subj / "eye_tracking"
    if not neon_dir.is_dir():
        return None
    if subj not in _neon_cache:
        recs = []
        for d in sorted(os.listdir(neon_dir)):
            if re.match(r"\d{4}-", d):
                try:
                    recs.append(nr.open(str(neon_dir / d)))
                except Exception:
                    pass
        _neon_cache[subj] = recs
    mid = int(np.median(t_ns))
    for rec in _neon_cache[subj]:
        try:
            if rec.start_time <= mid <= rec.stop_time:
                b = rec.blinks
                return np.asarray(b["start_time"]), np.asarray(b["stop_time"])
        except Exception:
            continue
    return None


def fill_short_gaps(t_s: np.ndarray, x: np.ndarray, max_ms: float) -> tuple[np.ndarray, int]:
    """Linearly interpolate interior NaN runs lasting < max_ms (duration = missing samples x median dt)."""
    x = x.copy()
    dt = float(np.median(np.diff(t_s)))
    bad = ~np.isfinite(x)
    edges = np.diff(np.r_[0, bad.astype(int), 0])
    n = 0
    for b, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b == 0 or e == len(x) or (e - b) * dt * 1000.0 >= max_ms:
            continue
        x[b:e] = np.interp(t_s[b:e], t_s[[b - 1, e]], x[[b - 1, e]])
        n += 1
    return x, n


def convert_pupil(subj: str, run: int, path: Path, use_neon_blinks: bool, fill_tobii_ms: float = 0.0) -> dict:
    d = pd.read_csv(path, sep="\t")
    d = d.sort_values("timestamps").drop_duplicates("timestamps").reset_index(drop=True)
    left = pd.to_numeric(d["eyeleft_pupilDiameter"], errors="coerce").to_numpy(float)
    right = pd.to_numeric(d["eyeright_pupilDiameter"], errors="coerce").to_numpy(float)
    left[~(left > 0)] = np.nan
    right[~(right > 0)] = np.nan
    device = "neon" if "time" in d.columns else "tobii"
    info = {"device": device, "physio_file": path.name, "n_samples": len(d),
            "sample_rate_hz": round(1.0 / np.median(np.diff(d["timestamps"])), 2), "neon_blinks": ""}
    if device == "tobii" and fill_tobii_ms > 0:
        t_s = d["timestamps"].to_numpy(float)
        left, n_left = fill_short_gaps(t_s, left, fill_tobii_ms)
        right, n_right = fill_short_gaps(t_s, right, fill_tobii_ms)
        info["tobii_gaps_filled"] = f"L {n_left}, R {n_right}"
    if device == "neon" and use_neon_blinks:
        t_ns = d["time"].to_numpy()
        blinks = neon_blinks(subj, t_ns)
        if blinks is None:
            info["neon_blinks"] = "recording not found"
        else:
            i0 = np.searchsorted(t_ns, blinks[0], "left")
            i1 = np.searchsorted(t_ns, blinks[1], "right")
            mask = np.zeros(len(d), bool)
            for a, z in zip(i0, i1):
                mask[a:z] = True
            left[mask] = np.nan
            right[mask] = np.nan
            info["neon_blinks"] = int(((i1 - i0) > 0).sum())
            info["neon_blink_fraction"] = float(mask.mean())
    t_us = d["timestamps"].to_numpy(float) * 1e6
    sid = int(subj.split("-")[1])
    out = ensure_dir(RAW_PUPIL_DIR / f"{sid:03d}") / f"participant_{sid:03d}_run_{run}.csv"
    pd.DataFrame({"DeviceTimeStamp": t_us, "SystemTimeStamp": t_us,
                  "LeftEyeDiameter": left, "RightEyeDiameter": right}).to_csv(out, index=False)
    info["valid_left"] = float(np.isfinite(left).mean())
    info["valid_right"] = float(np.isfinite(right).mean())
    info["pupil_t0_s"] = float(d["timestamps"].iloc[0])
    info["pupil_t1_s"] = float(d["timestamps"].iloc[-1])
    return info


def convert_events(subj: str, run: int, path: Path) -> tuple[pd.DataFrame, dict]:
    ev = pd.read_csv(path, sep="\t")
    ev = ev[ev["trial_type"].isin(["city", "mnt"])].sort_values("onset").reset_index(drop=True)
    sid = int(subj.split("-")[1])
    onset = ev["onset"].to_numpy(float)
    rt = pd.to_numeric(ev["reaction_time"], errors="coerce").to_numpy(float)
    responded = np.isfinite(rt) & (rt > 0)
    ttt = np.column_stack([onset, onset + ev["duration"].to_numpy(float), np.arange(1, len(ev) + 1)])
    savemat(ensure_dir(BEHAVIOR_RUN_DIR) / f"id_{sid:03d}_run_{run}_bids_beh_fMRI.mat", {"ttt": ttt})
    resp = pd.DataFrame({
        "subject": sid, "run": run, "trial_index": np.arange(1, len(ev) + 1),
        "c1": np.where(ev["trial_type"] == "city", 2, 1),
        "c2": ev["exemplar"].to_numpy() if "exemplar" in ev else 0,
        "c3": np.where(responded, onset + np.nan_to_num(rt), 0.0),
        "c4": 0,
        "c5": np.where(responded, rt, 0.0),
        "c6": 0,
        "c7": ev["response_code"].to_numpy(),
    })
    return resp, {"n_trials": len(ev), "first_onset_s": float(onset[0]), "last_onset_s": float(onset[-1])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-neon-blinks", action="store_true", help="do not mask Neon blink detections")
    parser.add_argument("--fill-tobii-dropouts-ms", type=float, default=0.0,
                        help="sensitivity: interpolate interior Tobii dropouts shorter than this (ms); 0 = off")
    args = parser.parse_args()

    subjects = sorted(d.name for d in PROJECT.glob("sub-*") if d.is_dir())
    subjects = [s for s in subjects if any(physio_file(s, r) for r in RUNS)]
    log, responses = [], []
    for subj in subjects:
        extra = [f.name for f in (PROJECT / subj / "nirs").glob(f"{subj}_task-gradCPT_run-0[4-9]_events.tsv")]
        for name in extra:
            log.append({"subject": subj, "run": int(name.split("run-")[1][:2]), "status": "skipped: run > 3"})
        for run in RUNS:
            ph, ev = physio_file(subj, run), events_file(subj, run)
            if ph is None and ev is None:
                continue
            row = {"subject": subj, "run": run}
            if ev is None:
                log.append({**row, "status": "skipped: pupil without events", "physio_file": ph.name})
                continue
            resp, ev_info = convert_events(subj, run, ev)
            responses.append(resp)
            row.update(ev_info)
            if ph is None:
                log.append({**row, "status": "behaviour only (no pupil file)"})
                continue
            row.update(convert_pupil(subj, run, ph, not args.no_neon_blinks, args.fill_tobii_dropouts_ms))
            row["source_neon_rec"] = source_neon_rec(ph)
            # How much of the task (first onset .. last onset + 0.8 s) the pupil recording covers
            cover = (min(row["pupil_t1_s"], row["last_onset_s"] + 0.8) - max(row["pupil_t0_s"], row["first_onset_s"]))
            row["task_coverage"] = max(0.0, cover) / (row["last_onset_s"] + 0.8 - row["first_onset_s"])
            log.append({**row, "status": "ok"})
            print(f"{subj} run {run}: {row['device']} {row['sample_rate_hz']} Hz, {row['n_trials']} trials, "
                  f"coverage {row['task_coverage']:.2f}, neon blinks {row['neon_blinks']}", flush=True)

    pd.concat(responses, ignore_index=True).to_csv(ensure_dir(RESPONSE_MATRIX_CSV.parent) / RESPONSE_MATRIX_CSV.name, index=False)

    demo = pd.read_csv(PROJECT / "participants.tsv", sep="\t")
    demo = demo[demo["participant_id"].isin(subjects)]
    pd.DataFrame({"subject": demo["participant_id"].str.split("-").str[1].astype(int),
                  "age": demo["age"], "gender": demo["sex"]}).to_csv(DEMOGRAPHICS_CSV, index=False)

    log = pd.DataFrame(log)
    if "source_neon_rec" in log:
        dup = log[log["source_neon_rec"].notna() & log.duplicated(["subject", "source_neon_rec"], keep=False)]
        if len(dup):
            print("WARNING: runs built from the same Neon recording:\n" + dup[["subject", "run", "physio_file", "source_neon_rec"]].to_string())
    log.to_csv(DATA_DIR / "conversion_log.csv", index=False)
    print(f"\n{len(subjects)} subjects; {(log['status'] == 'ok').sum()} runs with pupil + events; "
          f"{log['status'].str.startswith('behaviour').sum()} behaviour-only runs; "
          f"{log['status'].str.startswith('skipped').sum()} skipped")
    print(f"Wrote {DATA_DIR}")


if __name__ == "__main__":
    main()
