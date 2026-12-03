# Aim 1: trial-level pupil-performance mixed models (Figure 1A).
#
# Outputs (outputs/04_tonic_pupil_and_lag/):
#   aim1_terms.csv                pupil terms of the four primary models
#   aim1_random_slope_tests.csv   random pupil slope vs random intercept (LRT)
#   aim1_prediction_curves.csv    model-implied outcome across pupil size, with 95% CIs

source("R/helpers.R")
out_dir <- step_dir("04_tonic_pupil_and_lag")

trials <- read_table("trial_table.csv")
intervals <- read_table("interval_table.csv")

terms <- fit_aim1(trials, intervals) %>% mutate(stars = stars(p_value))
write_csv(terms, file.path(out_dir, "aim1_terms.csv"))
print(terms %>% select(outcome, term, estimate, std_error, p_value, n_obs), width = Inf)

# Sensitivity: does a by-participant random pupil slope improve fit?
specs <- aim1_specs(trials, intervals)
slope_tests <- bind_rows(lapply(names(specs), function(name) {
  s <- specs[[name]]
  d <- complete_rows(s$data, s$formula)
  m0 <- fit_mixed(s$formula, d, s$binomial)
  m1 <- fit_mixed(sub("(1|subject)", "(1 + pupil_z|subject)", s$formula, fixed = TRUE), d, s$binomial)
  cmp <- anova(m0, m1, test = "Chisq")
  tibble(outcome = name, n_obs = nrow(d), chisq = cmp[2, "Chisq"], df = cmp[2, "Df"],
         p_value = cmp[2, "Pr(>Chisq)"], singular_random_slope = isSingular(m1))
}))
write_csv(slope_tests, file.path(out_dir, "aim1_random_slope_tests.csv"))

# Prediction curves on the raw outcome scale (RT in s, error probability, VTC),
# averaged over runs; CIs from 1,200 draws of the fixed effects.
set.seed(20261121)
curve_for <- function(formula, data, binomial, name) {
  data <- complete_rows(data, formula)
  model <- fit_mixed(formula, data, binomial)
  rng <- quantile(data$pupil_z, c(0.02, 0.98))
  grid <- expand.grid(pupil_z = seq(rng[1], rng[2], length.out = 160), run = levels(droplevels(data$run)))
  grid$run <- factor(grid$run, levels = levels(droplevels(data$run)))
  X <- model.matrix(delete.response(terms(nobars(formula(model)))), grid)
  draws <- MASS::mvrnorm(1200, fixef(model), as.matrix(vcov(model)))
  link <- if (binomial) plogis else identity
  pred <- link(X %*% t(draws))
  est <- link(as.vector(X %*% fixef(model)))
  tibble(pupil_z = grid$pupil_z, est = est) %>%
    bind_cols(as_tibble(pred, .name_repair = "minimal") %>% setNames(paste0("d", seq_len(ncol(pred))))) %>%
    group_by(pupil_z) %>%
    summarise(across(everything(), mean), .groups = "drop") %>%
    rowwise() %>%
    mutate(lower_cl = quantile(c_across(starts_with("d")), 0.025),
           upper_cl = quantile(c_across(starts_with("d")), 0.975)) %>%
    ungroup() %>%
    transmute(model_name = name, pupil_z, estimate = est, lower_cl, upper_cl)
}
curves <- bind_rows(
  curve_for("rt ~ pupil_z + run + (1|subject)", rt_trials(trials), FALSE, "rt"),
  curve_for("omission_city ~ pupil_z + run + (1|subject)", go_trials(trials), TRUE, "omission"),
  curve_for("commission_mountain ~ pupil_z + I(pupil_z^2) + run + (1|subject)", nogo_trials(trials), TRUE, "commission"),
  curve_for("vtc_interval ~ pupil_z + run + (1|subject)", intervals, FALSE, "vtc")
)
write_csv(curves, file.path(out_dir, "aim1_prediction_curves.csv"))
cat("Wrote Aim 1 outputs to", out_dir, "\n")
