# Aim 3: bidirectional lag models between pupil and behaviour (Figure 1B).
# Lags of 1, 2, 3, 5, 10 and 20 trials; BH-FDR across lags within outcome x direction.
#
# Output: outputs/04_tonic_pupil_and_lag/lag_model_results.csv

source("R/helpers.R")
out_dir <- step_dir("04_tonic_pupil_and_lag")

trials <- read_table("trial_table.csv")
results <- fit_lag_models(trials)
write_csv(results, file.path(out_dir, "lag_model_results.csv"))
print(results %>% select(outcome, direction, lag_trials, estimate, q_fdr, stars_fdr), n = Inf, width = Inf)
