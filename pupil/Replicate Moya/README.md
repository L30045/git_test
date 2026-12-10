# Replicate Moya

Moya's gradCPT pupillometry pipeline ([../Moya pupil code/](../Moya%20pupil%20code/)) run on our gradCPT_NN24 data.

Their analysis code (`gradcpt/`, `R/`, steps `01`–`08`) is copied here unchanged, except for a few lines marked `REPLICATE:` (listed below). We added two steps:

- `00_convert_inputs/convert_bids_to_moya.py` writes our BIDS data in the input layout their code reads.
- `09_compare/compare_with_moya.py` puts our results next to the values their README reports.

The untouched original stays in `../Moya pupil code/`.

## Run

```bash
bash run_all.sh        # about 10 minutes
```

The defaults are the cedalion Python env and SCC R 4.4.0 (`/share/pkg.8/r/4.4.0/install/bin/Rscript`, lme4 1.1-35.3; Moya used 1.1-35.5). Override them with `PYTHON` / `RSCRIPT`.

Inputs and results go to `derivatives/eye_tracking/replicate_Moya/`:

- `data/`: the converted inputs, plus `conversion_log.csv` (one row per subject × run: device, physio file, Neon blinks, task coverage).
- `outputs/`: Moya's step folders, `figures/`, and `09_compare/comparison_with_moya.md`.

Sensitivity variant that fills short Tobii dropouts before cleaning (see deviation 2; it does not change which runs pass):

```bash
V=/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/eye_tracking/replicate_Moya_fill75
GRADCPT_DATA_DIR=$V/data GRADCPT_OUTPUT_DIR=$V/outputs CONVERT_ARGS="--fill-tobii-dropouts-ms 75" bash run_all.sh
```

Tobii spike-threshold sensitivity variant (see "Sensitivity: Tobii spike threshold" below), then the step-10 summary:

```bash
V=/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/eye_tracking/replicate_Moya_tobii16
GRADCPT_DATA_DIR=$V/data GRADCPT_OUTPUT_DIR=$V/outputs CONVERT_ARGS="--fill-tobii-dropouts-ms 75" \
  PREPROCESS_ARGS="--tobii-velocity-mad-multiplier 16" bash run_all.sh
python 10_tobii_spike_sensitivity/tobii_spike_sensitivity.py   # needs the primary, fill75 and tobii16 runs
```

## Pipeline (Moya's steps; see their README for the methods)

| Step | Script(s) | Their paper item |
|---|---|---|
| 0 (ours) | `00_convert_inputs/convert_bids_to_moya.py` | none |
| 1 | `01_preprocessing/preprocess_pupil.py`: artefact removal, run QC (≥ 60% valid), linear detrend | Methods |
| 2 | `02_trial_tables/build_trial_tables.py`: pupil at trial onset, VTC, zones, z-scores | Methods |
| 3 | `03_behavior/behavior_summary.py` | Behavioural results |
| 4 | `04_tonic_pupil_and_lag/*`: trial-level mixed models, lag models | Figure 1 |
| 5 | `05_commission_error_response/*`: event-locked response, cluster tests | Figures S1, S2 |
| 6 | `06_rhythmicity/*`: 1.25 Hz pupil rhythmicity vs behaviour | Figures 2, S3 |
| 7 | `07_sensitivity/*`: age, time on task, task-rhythm removal, 1.33 s slow-drift window | Sensitivity |
| 8 | `08_exploratory_vtc_zone/*` | Exploratory |
| 9 (ours) | `09_compare/compare_with_moya.py` | README "Expected results" |

## How our data map onto theirs (step 0)

| Moya input | From our data |
|---|---|
| `ttt(:,1)`: trial onset (image fade-in) | `events.tsv` `onset` (`gradCPT_data2events.m` sets it to `ttt(:,1)` on the fNIRS/eye-tracking clock) |
| `SystemTimeStamp`, `DeviceTimeStamp` (µs) | physio `timestamps` (s, same clock as `onset`) × 1e6 |
| `LeftEyeDiameter`, `RightEyeDiameter` | `eyeleft_pupilDiameter`, `eyeright_pupilDiameter` (≤ 0 → NaN) |
| response matrix `c1` (2 city, 1 mountain) | `trial_type` city / mnt ("Resting State" rows dropped) |
| `c3` key-press time, `c5` RT | `reaction_time` (NaN = no press) |
| `demographics.csv` | `participants.tsv` (`age`, `sex`) |

Physio file per run: `_latest`, then the file without a suffix (the same order as `reproduce_Brink_2016.py`).

## Deviations from Moya

1. **Three runs, not four.** Runs 1–3 only (our protocol). sub-644 run 4 is skipped. `N_RUNS`, the Figure S3 run axis and the Friedman test's "all runs" use the runs present (`REPLICATE:` edits in `gradcpt/config.py`, `06_rhythmicity/plot_figures_2_S3.py`, `06_rhythmicity/rhythmicity_run_effect.R`). Their runs have 600 trials; ours have ~449.
2. **Two eye trackers.** Moya used a Tobii at 60 Hz. We have Tobii at 100 Hz (sub-629 to sub-644) and Neon at 94–125 Hz (sub-661 onward). All of their cleaning windows are in time units, so they carry over unchanged.
   - **Neon** never exports missing samples during blinks. Step 0 sets the samples inside Neon's own blink detections (`rec.blinks`) to NaN, so that Moya's blink masking starts from missing samples as it does with Tobii. sub-721 run 2 has no matching Neon recording, so its blinks are not masked.
   - **Our Tobii runs mostly fail Moya's run QC**: 18 of 21 fail the ≥ 60% valid criterion; only sub-637 runs 2–3 and sub-642 run 1 pass. No single step is responsible, and the failures fall into three groups (percent of samples removed per step, applied in Moya's order):
     1. **Data missing in the export (8 runs):** sub-629 run 1, all sub-634 runs, sub-643 runs 2–3, sub-644 runs 2–3. 40–100% of samples are absent before any cleaning. These runs fail at any QC setting.
     2. **Velocity rule (5 runs):** sub-636 runs 1–3, sub-642 runs 2–3. The data are nearly complete, but the 8 × MAD velocity rule removes 26–58% of samples (Neon runs lose 0–2% to it). The Tobii velocity MAD is small (0.4–2 mm/s, against 6–10 mm/s on Neon), so 8 × MAD is about 5 mm/s and flags ordinary sample-to-sample jitter.
     3. **Padding plus velocity (5 runs):** sub-629 runs 2–3, sub-637 run 1, sub-643 run 1, sub-644 run 1. The Tobii exports drop a sample or a few samples about every 0.5 s (mostly 10–55 ms). Moya pads every missing sample by 150 ms on both sides, which removes another 13–29%, on top of 7–24% from the velocity rule.
     - The local rolling-median rule removes 0–1% everywhere; the range and global-outlier rules matter only for sub-629 run 3 (10%).
     - The primary run keeps Moya's rules as written.
   - The `--fill-tobii-dropouts-ms 75` variant interpolates the short dropouts first. On its own it recovers no runs (still 46 runs / 18 participants), because the velocity rule still removes the data. Combined with a looser velocity rule, the fill does help (see "Sensitivity: Tobii spike threshold").
3. **Behaviour runs without pupil** (sub-655 to sub-659, sub-671, sub-695, sub-750, sub-755, and some single runs) are not included. Moya takes the participant list from the raw pupil folders. A subject with at least one pupil run keeps all its behaviour runs, which still enter the interval-VTC standardization as in Moya's step 2.
4. **Pupil runs without events** (sub-641, sub-763, sub-662 run 1, sub-746 runs 1–2) are skipped.
5. **sub-751 run 1**: its `physio_latest` file used to be built from Neon recording 2026-03-23-18-23-35, the source of run 2 as well (the same samples, shifted by 33 s). It was replaced on 2026-12-03 with the version built from 18-07-36, the run 1 recording. Step 0 warns if any two runs come from the same Neon recording.
6. **Partial recordings.** Some Neon recordings cover only part of the task (`task_coverage` in `conversion_log.csv`; e.g. sub-733 run 1 0.50, sub-751 run 3 0.47). Moya's code handles these as-is: trials outside the recording get NaN pupil, and QC is on valid samples within the recording.

## Sensitivity: Tobii spike threshold (ours, not Moya's method)

On our Tobii exports the velocity MAD is small (0.4–2 mm/s, against 6–10 mm/s on Neon), so Moya's 8 × MAD blink threshold is about 5 mm/s and flags ordinary sample-to-sample jitter. The variant changes only the Tobii runs: dropouts ≤ 75 ms are filled first, and the velocity rule uses 16 × MAD, the default dilation-speed multiplier of Kret & Sjak-Shie (2019, *Behav Res Methods*). Everything else (global and local MAD rules, 150 ms padding, the 60% criterion) is Moya's. Neon runs are unchanged. The multiplier used per run is recorded in `run_qc.csv`.

`10_tobii_spike_sensitivity/tobii_velocity_sweep.md` shows how many of the 21 Tobii runs pass for each multiplier (8, 12, 16, 24, 32, off), with and without the dropout fill. At 16 with the fill, 8 runs from 5 participants pass, against 3 runs from 2 participants under Moya's rule. More lenient settings add at most 3 more runs and no new participants. sub-634 and sub-643 cannot be recovered at any setting, because most of their samples are missing in the export.

Result (`variants_side_by_side.md`): 51 runs from 21 participants (sub-629, 636 and 644 added). Every conclusion of the primary run holds:

- Aim 1:
  - RT ~ pupil: β −0.051, p < .001.
  - VTC ~ pupil: β 0.038, p < .001.
  - Omission ~ pupil: p = .69.
  - Commission ~ pupil²: p = .35.
- Event-locked tests: no significant cluster.
  - Error − correct withhold: largest-cluster p = .23.
  - Error − correct key press: largest-cluster p = .050 (1250–2050 ms), against .10 in the primary run.
- Rhythmicity: only the RT correlation is significant.
  - RT: ρ −.50, p = .022, n = 21.
  - Omissions and d′: n.s.
- Figure S3:
  - VTC zone: t(20) = 1.36, p = .19.
  - Run: χ²(2) = 1.04, p = .60.
- Exploratory zones: the low-VTC zone advantage stays significant; zone × pupil is n.s.
  - Omissions: −0.9 points, p = .002.
  - Commissions: −7.9 points, p < .001.
  - d′: +0.50, p < .001.
