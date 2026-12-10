#!/usr/bin/env bash
# Run the full Moya pipeline on our gradCPT_NN24 data:  bash run_all.sh
# REPLICATE: step 0 (BIDS -> Moya input layout) and step 9 (comparison with Moya's
# reported values) are ours; steps 1-8 are Moya's run_all.sh unchanged.
# Uses GRADCPT_DATA_DIR / GRADCPT_OUTPUT_DIR if set (defaults in gradcpt/config.py:
# derivatives/eye_tracking/replicate_Moya/{data,outputs}).
# PYTHON / RSCRIPT choose the interpreters (defaults: cedalion env, SCC R 4.4.0 with lme4 1.1-35).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/projectnb/stephenlab/cchang1/.conda/envs/cedalion/bin/python}"
RS="${RSCRIPT:-/share/pkg.8/r/4.4.0/install/bin/Rscript}"
Rscript() { "$RS" "$@"; }

# CONVERT_ARGS passes options to step 0, e.g. the Tobii dropout sensitivity variant:
#   GRADCPT_DATA_DIR=.../replicate_Moya_fill75/data GRADCPT_OUTPUT_DIR=.../replicate_Moya_fill75/outputs \
#   CONVERT_ARGS="--fill-tobii-dropouts-ms 75" bash run_all.sh
# PREPROCESS_ARGS passes options to step 1, e.g. the Tobii spike-threshold sensitivity variant
# (fill75 dropouts + 16 x MAD velocity rule on Tobii runs only; see README):
#   GRADCPT_DATA_DIR=.../replicate_Moya_tobii16/data GRADCPT_OUTPUT_DIR=.../replicate_Moya_tobii16/outputs \
#   CONVERT_ARGS="--fill-tobii-dropouts-ms 75" PREPROCESS_ARGS="--tobii-velocity-mad-multiplier 16" bash run_all.sh
echo "== 0. Convert BIDS data to Moya's input layout"; "$PY" 00_convert_inputs/convert_bids_to_moya.py ${CONVERT_ARGS:-}
echo "== 1. Pupil preprocessing and run QC";        "$PY" 01_preprocessing/preprocess_pupil.py ${PREPROCESS_ARGS:-}
echo "== 2. Trial and interval tables";             "$PY" 02_trial_tables/build_trial_tables.py
echo "== 3. Behavioural summary";                   "$PY" 03_behavior/behavior_summary.py
echo "== 4. Aim 1 and lag models (Figure 1)"
Rscript 04_tonic_pupil_and_lag/aim1_models.R
Rscript 04_tonic_pupil_and_lag/lag_models.R
"$PY" 04_tonic_pupil_and_lag/plot_figure1.py
echo "== 5. Commission-error response (Figures S1, S2)"
"$PY" 05_commission_error_response/event_locked_analysis.py
"$PY" 05_commission_error_response/event_locked_analysis.py --residualize-rhythm
"$PY" 05_commission_error_response/plot_figures_S1_S2.py
echo "== 6. Rhythmicity (Figures 2, S3)"
"$PY" 06_rhythmicity/rhythmicity.py
Rscript 06_rhythmicity/rhythmicity_run_effect.R primary
"$PY" 06_rhythmicity/plot_figures_2_S3.py
echo "== 7. Sensitivity analyses"
Rscript 07_sensitivity/age_and_time_on_task.R
"$PY" 07_sensitivity/residualize_task_rhythm.py
Rscript 07_sensitivity/task_rhythm_models.R
"$PY" 06_rhythmicity/rhythmicity.py --slow-window-ms 1333.3333333 --label slow_window_1330ms
Rscript 06_rhythmicity/rhythmicity_run_effect.R slow_window_1330ms
echo "== 8. Exploratory VTC-zone analyses"
Rscript 08_exploratory_vtc_zone/zone_models.R
"$PY" 08_exploratory_vtc_zone/plot_zone_figures.py
echo "== 9. Comparison with Moya's reported results"
"$PY" 09_compare/compare_with_moya.py
echo "Done. Results are in ${GRADCPT_OUTPUT_DIR:-derivatives/eye_tracking/replicate_Moya/outputs}/"
