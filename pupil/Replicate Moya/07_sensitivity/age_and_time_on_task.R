# Sensitivity of the Aim 1 pupil effects to (a) age as a between-participant
# covariate and (b) a 3-df natural spline of relative position within the run.
#
# Input: data/demographics.csv with columns subject, age
# Output: outputs/07_sensitivity/aim1_age_and_time_on_task.csv

source("R/helpers.R")
suppressPackageStartupMessages(library(splines))
out_dir <- step_dir("07_sensitivity")

demographics <- read_csv(file.path(data_dir, "demographics.csv"), show_col_types = FALSE) %>%
  transmute(subject = factor(subject), age = as.numeric(age))

trials <- read_table("trial_table.csv") %>%
  group_by(subject, run) %>%
  mutate(time_in_run = (trial_index - min(trial_index)) / (max(trial_index) - min(trial_index))) %>%
  ungroup()
intervals <- read_table("interval_table.csv") %>%
  group_by(subject, run) %>%
  mutate(time_in_run = (interval_index - min(interval_index)) / (max(interval_index) - min(interval_index))) %>%
  ungroup()

# Age standardized across the participants in the analysis sample
age_z <- demographics %>%
  filter(subject %in% unique(trials$subject)) %>%
  mutate(age_z = (age - mean(age, na.rm = TRUE)) / sd(age, na.rm = TRUE)) %>%
  select(subject, age_z)
missing_age <- setdiff(levels(droplevels(trials$subject)), as.character(age_z$subject[is.finite(age_z$age_z)]))
if (length(missing_age) > 0) warning("No age for participants: ", paste(missing_age, collapse = ", "))

results <- bind_rows(
  fit_aim1(trials, intervals, label = "primary"),
  fit_aim1(left_join(trials, age_z, by = "subject"), left_join(intervals, age_z, by = "subject"),
           extra = " + age_z", label = "age_adjusted"),
  fit_aim1(trials, intervals, extra = " + ns(time_in_run, df = 3)", label = "time_on_task_adjusted")
) %>% mutate(stars = stars(p_value))

write_csv(results, file.path(out_dir, "aim1_age_and_time_on_task.csv"))
print(results %>% select(analysis, outcome, term, estimate, p_value, n_obs), n = Inf, width = Inf)
