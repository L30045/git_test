"""Paths and analysis constants shared by every Python script.

Set GRADCPT_DATA_DIR to the folder that holds the input data and
GRADCPT_OUTPUT_DIR to where results should be written.

REPLICATE: both default to derivatives/eye_tracking/replicate_Moya/{data,outputs}
of our gradCPT_NN24 dataset (Moya: folders next to this package). data/ is
written by 00_convert_inputs/convert_bids_to_moya.py.
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPLICATE_ROOT = Path("/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/eye_tracking/replicate_Moya")
DATA_DIR = Path(os.environ.get("GRADCPT_DATA_DIR", REPLICATE_ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.environ.get("GRADCPT_OUTPUT_DIR", REPLICATE_ROOT / "outputs")).resolve()

RAW_PUPIL_DIR = DATA_DIR / "raw_pupil"
BEHAVIOR_RUN_DIR = DATA_DIR / "behavior" / "runs"
RESPONSE_MATRIX_CSV = DATA_DIR / "behavior" / "response_matrix_long.csv"
DEMOGRAPHICS_CSV = DATA_DIR / "demographics.csv"

PREPROCESSING_DIR = OUTPUT_DIR / "01_preprocessing"
TRACE_DIR = PREPROCESSING_DIR / "traces"
RUN_QC_CSV = PREPROCESSING_DIR / "run_qc.csv"
TABLE_DIR = OUTPUT_DIR / "02_trial_tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

# Task timing
TRIAL_S = 0.8
TASK_FREQUENCY_HZ = 1.0 / TRIAL_S
N_RUNS = 3  # REPLICATE: our protocol has 3 runs (Moya: 4)

# Condition labels used for the event-locked analyses
CONDITION_ORDER = ["city_correct", "city_incorrect", "mountain_correct", "mountain_incorrect"]
CONDITION_LABELS = {
    "city_correct": "City correct",
    "city_incorrect": "City incorrect",
    "mountain_correct": "Mountain correct",
    "mountain_incorrect": "Mountain incorrect",
}
CONDITION_COLORS = {
    "city_correct": "#4c78a8",
    "city_incorrect": "#9ecae1",
    "mountain_correct": "#54a24b",
    "mountain_incorrect": "#e45756",
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
