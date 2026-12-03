# Shared paths and model helpers for the R scripts.
# Run every script from the code root, e.g. Rscript 04_tonic_pupil_and_lag/aim1_models.R

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(lme4)
})

code_root <- normalizePath(".")
# REPLICATE: defaults point at our derivatives folder (Moya: ./outputs and ./data)
replicate_root <- "/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/eye_tracking/replicate_Moya"
output_dir <- normalizePath(Sys.getenv("GRADCPT_OUTPUT_DIR", file.path(replicate_root, "outputs")), mustWork = FALSE)
data_dir <- normalizePath(Sys.getenv("GRADCPT_DATA_DIR", file.path(replicate_root, "data")), mustWork = FALSE)
table_dir <- file.path(output_dir, "02_trial_tables")

step_dir <- function(name) {
  path <- file.path(output_dir, name)
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  path
}

read_table <- function(name) {
  read_csv(file.path(table_dir, name), show_col_types = FALSE) %>%
    mutate(subject = factor(subject), run = factor(run))
}

# z-score within participant (SD with n - 1); fewer than 3 values or SD = 0 give NA
z_by_subject <- function(x, subject) {
  ave(x, subject, FUN = function(v) {
    good <- is.finite(v)
    out <- rep(NA_real_, length(v))
    if (sum(good) < 3) return(out)
    s <- sd(v[good])
    if (!is.finite(s) || s == 0) return(out)
    out[good] <- (v[good] - mean(v[good])) / s
    out
  })
}

glmer_control <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))

# Keep complete cases of the model variables so that compared models use identical rows
complete_rows <- function(data, formula) {
  vars <- unique(c(all.vars(as.formula(formula)), "subject", "run"))
  data[complete.cases(data[, intersect(vars, names(data))]), ]
}

fit_mixed <- function(formula, data, binomial = FALSE) {
  formula <- as.formula(formula)
  if (binomial) {
    glmer(formula, data = data, family = binomial(), control = glmer_control)
  } else {
    lmer(formula, data = data, REML = FALSE)
  }
}

# Fixed-effect rows with Wald z p-values and 95% Wald CIs
term_table <- function(model, terms = NULL) {
  co <- as.data.frame(summary(model)$coefficients)
  out <- tibble(
    term = rownames(co),
    estimate = co[[1]],
    std_error = co[[2]],
    statistic = co[[3]],
    p_value = 2 * pnorm(abs(co[[3]]), lower.tail = FALSE),
    lower_cl = co[[1]] - 1.96 * co[[2]],
    upper_cl = co[[1]] + 1.96 * co[[2]],
    n_obs = nobs(model)
  )
  if (!is.null(terms)) out <- filter(out, term %in% terms)
  out
}

stars <- function(p) {
  case_when(!is.finite(p) ~ "", p < 0.001 ~ "***", p < 0.01 ~ "**", p < 0.05 ~ "*", TRUE ~ "ns")
}

# Outcome data sets for the trial-level models
rt_trials <- function(trials) filter(trials, is_city == 1, has_response == 1)
go_trials <- function(trials) filter(trials, is_city == 1)
nogo_trials <- function(trials) filter(trials, is_mountain == 1)

# Aim 1 model specification: linear pupil term for RT, omission and VTC;
# linear + quadratic pupil terms for commission errors.
aim1_specs <- function(trials, intervals, pupil = "pupil_z", extra = "") {
  q <- paste0("I(", pupil, "^2)")
  list(
    RT = list(data = rt_trials(trials), binomial = FALSE, terms = pupil,
              formula = paste0("rt_z ~ ", pupil, " + run", extra, " + (1|subject)")),
    Omission = list(data = go_trials(trials), binomial = TRUE, terms = pupil,
                    formula = paste0("omission_city ~ ", pupil, " + run", extra, " + (1|subject)")),
    Commission = list(data = nogo_trials(trials), binomial = TRUE, terms = c(pupil, q),
                      formula = paste0("commission_mountain ~ ", pupil, " + ", q, " + run", extra, " + (1|subject)")),
    VTC = list(data = intervals, binomial = FALSE, terms = pupil,
               formula = paste0("vtc_z ~ ", pupil, " + run", extra, " + (1|subject)"))
  )
}

fit_aim1 <- function(trials, intervals, pupil = "pupil_z", extra = "", label = "primary") {
  specs <- aim1_specs(trials, intervals, pupil, extra)
  bind_rows(lapply(names(specs), function(name) {
    s <- specs[[name]]
    model <- fit_mixed(s$formula, complete_rows(s$data, s$formula), s$binomial)
    term_table(model, s$terms) %>% mutate(analysis = label, outcome = name, .before = 1)
  }))
}

# Bidirectional lag models (one row per outcome x direction x lag).
# Forward: outcome_t ~ pupil_(t-k). Reverse: pupil_(t+k) ~ outcome_t + pupil_t.
# VTC enters the lag models z-scored within participant and run.
fit_lag_models <- function(trials, pupil = "pupil_z", lags = c(1, 2, 3, 5, 10, 20)) {
  base <- trials %>%
    arrange(subject, run, trial_index) %>%
    group_by(subject, run) %>%
    mutate(vtc_z = z_by_subject(vtc_smoothed_trial, subject), pupil_now = .data[[pupil]]) %>%
    ungroup()
  rows <- list()
  for (k in lags) {
    d <- base %>%
      group_by(subject, run) %>%
      arrange(trial_index, .by_group = TRUE) %>%
      mutate(pupil_lag = lag(pupil_now, k), pupil_lead = lead(pupil_now, k)) %>%
      ungroup()
    fwd <- "Earlier pupil -> later performance"
    rev <- "Performance -> later pupil"
    specs <- list(
      list("RT", fwd, rt_trials(d), "rt_z ~ pupil_lag + run + trial_z + (1|subject)", "pupil_lag", FALSE),
      list("Omission Error", fwd, go_trials(d), "omission_city ~ pupil_lag + run + trial_z + (1|subject)", "pupil_lag", TRUE),
      list("Commission Error", fwd, nogo_trials(d), "commission_mountain ~ pupil_lag + run + trial_z + (1|subject)", "pupil_lag", TRUE),
      list("VTC", fwd, d, "vtc_z ~ pupil_lag + run + trial_z + (1|subject)", "pupil_lag", FALSE),
      list("RT", rev, rt_trials(d), "pupil_lead ~ rt_z + pupil_now + run + trial_z + (1|subject)", "rt_z", FALSE),
      list("Omission Error", rev, go_trials(d), "pupil_lead ~ omission_city + pupil_now + run + trial_z + (1|subject)", "omission_city", FALSE),
      list("Commission Error", rev, nogo_trials(d), "pupil_lead ~ commission_mountain + pupil_now + run + trial_z + (1|subject)", "commission_mountain", FALSE),
      list("VTC", rev, d, "pupil_lead ~ vtc_z + pupil_now + run + trial_z + (1|subject)", "vtc_z", FALSE)
    )
    for (s in specs) {
      model <- fit_mixed(s[[4]], complete_rows(s[[3]], s[[4]]), s[[6]])
      rows[[length(rows) + 1]] <- term_table(model, s[[5]]) %>%
        mutate(outcome = s[[1]], direction = s[[2]], lag_trials = k, .before = 1)
    }
  }
  bind_rows(rows) %>%
    group_by(outcome, direction) %>%
    mutate(q_fdr = p.adjust(p_value, method = "BH"), stars_fdr = stars(q_fdr)) %>%
    ungroup()
}

# Exploratory pupil x VTC-zone interaction: 2-df likelihood-ratio test per outcome
fit_zone_interactions <- function(zone_data, pupil_col = "pupil_z_mean", label = "primary") {
  dat <- zone_data %>%
    mutate(
      subject = factor(subject), run = factor(run),
      zone = factor(zone, levels = c("high_variability", "low_variability")),
      pupil_c = .data[[pupil_col]] - mean(.data[[pupil_col]], na.rm = TRUE),
      pupil_c2 = pupil_c^2
    )
  bind_rows(lapply(c("oe_rate_pct", "ce_rate_pct", "rt_mean", "dprime"), function(y) {
    d <- dat %>% select(subject, run, zone, pupil_c, pupil_c2, all_of(y)) %>% filter(complete.cases(.))
    m0 <- lmer(as.formula(paste0(y, " ~ zone + pupil_c + pupil_c2 + run + (1|subject)")), data = d, REML = FALSE)
    m1 <- lmer(as.formula(paste0(y, " ~ zone * (pupil_c + pupil_c2) + run + (1|subject)")), data = d, REML = FALSE)
    cmp <- anova(m0, m1, test = "Chisq")
    tibble(analysis = label, outcome = y, n_obs = nrow(d), chisq = cmp[2, "Chisq"],
           df = cmp[2, "Df"], p_value = cmp[2, "Pr(>Chisq)"], stars = stars(cmp[2, "Pr(>Chisq)"]))
  }))
}

# Mean pupil per participant x run x zone, joined to the zone performance metrics
zone_pupil_data <- function(trials, pupil = "pupil_z") {
  pupil_means <- trials %>%
    filter(is.finite(.data[[pupil]]), !is.na(zone)) %>%
    group_by(subject, run, zone) %>%
    summarise(pupil_z_mean = mean(.data[[pupil]]), n_pupil_trials = n(), .groups = "drop") %>%
    mutate(subject = as.integer(as.character(subject)), run = as.integer(as.character(run)))
  read_csv(file.path(table_dir, "zone_run_metrics.csv"), show_col_types = FALSE) %>%
    left_join(pupil_means, by = c("subject", "run", "zone"))
}
