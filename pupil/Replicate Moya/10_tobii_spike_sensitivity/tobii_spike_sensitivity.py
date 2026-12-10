"""Step 10 (REPLICATE, ours): Tobii spike-threshold sensitivity summary.

Moya's blink rule flags samples whose |velocity| exceeds 8 x the run's velocity MAD.
On our Tobii exports the velocity MAD is tiny (~0.4-2 mm/s, vs 6-10 mm/s on Neon),
so 8 x MAD is ~5 mm/s and most Tobii runs fail the 60 % valid-sample criterion.
The sensitivity variant (run with run_all.sh, see README) fills Tobii dropouts
<= 75 ms and uses 16 x MAD (Kret & Sjak-Shie, 2019, default) on Tobii runs only.

This script needs no pipeline rerun. It writes, to <root>/replicate_Moya_tobii16/outputs/10_tobii_spike_sensitivity/:
  tobii_velocity_sweep.csv   valid fraction of every Tobii run for several multipliers,
                             on the unfilled and the 75-ms-filled inputs
  tobii_velocity_sweep.md    runs / participants passing QC per multiplier
  variants_side_by_side.md   Moya vs primary vs fill75 vs tobii16 (from each 09_compare csv)
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from gradcpt.config import REPLICATE_ROOT, ensure_dir
from gradcpt.pupil import PreprocessConfig, clean_trace, load_raw_run, raw_run_files, subject_run_from_path

ROOT = REPLICATE_ROOT.parent
VARIANTS = {"primary": ROOT / "replicate_Moya", "fill75": ROOT / "replicate_Moya_fill75",
            "tobii16": ROOT / "replicate_Moya_tobii16"}
MULTIPLIERS = [8, 12, 16, 24, 32, np.inf]
OUT = ROOT / "replicate_Moya_tobii16" / "outputs" / "10_tobii_spike_sensitivity"


def tobii_runs(data_dir: Path) -> set[tuple[int, int]]:
    log = pd.read_csv(data_dir / "conversion_log.csv")
    log = log[log["device"] == "tobii"]
    return {(int(str(s).replace("sub-", "")), int(r)) for s, r in zip(log["subject"], log["run"])}


def sweep() -> pd.DataFrame:
    base = PreprocessConfig()
    rows = []
    for input_name, variant in [("unfilled", "primary"), ("fill75", "fill75")]:
        data_dir = VARIANTS[variant] / "data"
        keep = tobii_runs(data_dir)
        for path in raw_run_files(data_dir / "raw_pupil"):
            subject, run = subject_run_from_path(path)
            if (subject, run) not in keep:
                continue
            raw = load_raw_run(path)
            for m in MULTIPLIERS:
                cfg = replace(base, velocity_mad_multiplier=float(m) if np.isfinite(m) else 1e12)
                vf = clean_trace(raw["device_ms"], raw["pupil"], cfg)["valid_fraction"]
                rows.append({"input": input_name, "subject": subject, "run": run,
                             "raw_valid_fraction": float(np.isfinite(raw["pupil"]).mean()),
                             "multiplier": "off" if not np.isfinite(m) else int(m),
                             "valid_fraction": vf, "passes": int(vf >= base.min_valid_fraction)})
    return pd.DataFrame(rows)


def sweep_summary(df: pd.DataFrame) -> str:
    lines = ["| Tobii input | velocity multiplier | Tobii runs passing (of 21) | Tobii participants with ≥ 1 run | which |",
             "|---|---|---|---|---|"]
    for (inp, m), g in df.groupby(["input", "multiplier"], sort=False):
        ok = g[g["passes"] == 1]
        which = ", ".join(f"{s}-r{r}" for s, r in zip(ok["subject"], ok["run"]))
        lines.append(f"| {inp} | {m} | {len(ok)} | {ok['subject'].nunique()} | {which} |")
    return "\n".join(lines) + "\n"


def side_by_side() -> str:
    frames = []
    for name, root in VARIANTS.items():
        path = root / "outputs" / "09_compare" / "comparison_with_moya.csv"
        if path.exists():
            f = pd.read_csv(path)
            if not frames:
                frames.append(f[["section", "result", "moya"]])
            frames.append(f[["ours"]].rename(columns={"ours": name}))
    table = pd.concat(frames, axis=1)
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    return header + "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in table.itertuples(index=False))


def main() -> None:
    ensure_dir(OUT)
    df = sweep()
    df.to_csv(OUT / "tobii_velocity_sweep.csv", index=False)
    (OUT / "tobii_velocity_sweep.md").write_text(sweep_summary(df))
    (OUT / "variants_side_by_side.md").write_text(side_by_side())
    print(sweep_summary(df))
    print(side_by_side())


if __name__ == "__main__":
    main()
