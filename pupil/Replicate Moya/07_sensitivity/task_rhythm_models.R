# Sensitivity: refit the Aim 1, lag and (exploratory) zone-interaction models with
# the task-rhythm-residualized pupil measure. Run residualize_task_rhythm.py first.
#
# Outputs (outputs/07_sensitivity/):
#   task_rhythm_aim1_terms.csv
#   task_rhythm_lag_results.csv
#   task_rhythm_zone_interaction_lrt.csv

source("R/helpers.R")
out_dir <- step_dir("07_sensitivity")

read_resid <- function(name) {
  read_csv(file.path(out_dir, name), show_col_types = FALSE) %>%
    mutate(subject = factor(subject), run = factor(run))
}
trials <- read_resid("trial_table_rhythm_residualized.csv")
intervals <- read_resid("interval_table_rhythm_residualized.csv")
pupil <- "pupil_rhythm_resid_z"

aim1 <- fit_aim1(trials, intervals, pupil = pupil, label = "rhythm_residualized") %>% mutate(stars = stars(p_value))
write_csv(aim1, file.path(out_dir, "task_rhythm_aim1_terms.csv"))
print(aim1 %>% select(outcome, term, estimate, p_value), width = Inf)

lags <- fit_lag_models(trials, pupil = pupil) %>% mutate(analysis = "rhythm_residualized", .before = 1)
write_csv(lags, file.path(out_dir, "task_rhythm_lag_results.csv"))

zone <- fit_zone_interactions(zone_pupil_data(trials, pupil = pupil), label = "rhythm_residualized")
write_csv(zone, file.path(out_dir, "task_rhythm_zone_interaction_lrt.csv"))
print(zone, width = Inf)
