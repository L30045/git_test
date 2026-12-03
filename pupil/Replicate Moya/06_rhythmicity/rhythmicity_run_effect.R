# Does rhythmicity change across runs? (Figure S3B)
# LRT of mean_log_ratio ~ run + (1|subject) against the intercept-only model,
# plus a Friedman test on participants with all runs (REPLICATE: 3 runs for us).
#
# Usage: Rscript 06_rhythmicity/rhythmicity_run_effect.R [label]   (default label: primary)

source("R/helpers.R")
args <- commandArgs(trailingOnly = TRUE)
label <- if (length(args) >= 1) args[1] else "primary"
dir <- file.path(output_dir, "06_rhythmicity", label)

runs <- read_csv(file.path(dir, "subject_run_summary.csv"), show_col_types = FALSE) %>%
  mutate(subject = factor(subject), run = factor(run))
m0 <- lmer(mean_log_ratio ~ 1 + (1|subject), data = runs, REML = FALSE)
m1 <- lmer(mean_log_ratio ~ run + (1|subject), data = runs, REML = FALSE)
cmp <- anova(m0, m1)

# REPLICATE: "all runs" = every run level present (3 for us; Moya: hard-coded 4)
n_run_levels <- n_distinct(runs$run)
complete <- runs %>% group_by(subject) %>% filter(n_distinct(run) == n_run_levels) %>% ungroup() %>% droplevels()
fr <- friedman.test(mean_log_ratio ~ run | subject, data = complete)

out <- tibble(
  n_subject_runs = nrow(runs), n_subjects = n_distinct(runs$subject),
  lrt_chisq = cmp[2, "Chisq"], lrt_df = cmp[2, "Df"], lrt_p = cmp[2, "Pr(>Chisq)"],
  friedman_n_complete_subjects = n_distinct(complete$subject),
  friedman_chisq = unname(fr$statistic), friedman_p = fr$p.value
)
write_csv(out, file.path(dir, "run_effect_test.csv"))
print(out, width = Inf)
