# EXPLORATORY: performance and pupil-performance relationships in low- vs high-VTC zones.
#
# Outputs (outputs/08_exploratory_vtc_zone/):
#   zone_performance_models.csv      low - high zone difference per outcome (participant x run x zone metrics)
#   zone_pupil_model_data.csv        zone metrics with mean pupil per zone
#   zone_pupil_interaction_lrt.csv   2-df LRT for zone x (pupil + pupil^2)

source("R/helpers.R")
out_dir <- step_dir("08_exploratory_vtc_zone")

metrics <- read_csv(file.path(table_dir, "zone_run_metrics.csv"), show_col_types = FALSE) %>%
  mutate(subject = factor(subject), run = factor(run),
         zone = factor(zone, levels = c("high_variability", "low_variability")))

zone_effects <- bind_rows(lapply(c("oe_rate_pct", "ce_rate_pct", "rt_mean", "dprime"), function(y) {
  d <- metrics %>% select(subject, run, zone, all_of(y)) %>% filter(complete.cases(.))
  model <- lmer(as.formula(paste0(y, " ~ zone + run + (1|subject)")), data = d, REML = FALSE)
  term_table(model, "zonelow_variability") %>%
    transmute(outcome = y, estimate_low_minus_high = estimate, std_error, statistic, p_value, n_obs)
}))
write_csv(zone_effects, file.path(out_dir, "zone_performance_models.csv"))
print(zone_effects, width = Inf)

trials <- read_table("trial_table.csv")
zone_data <- zone_pupil_data(trials)
write_csv(zone_data, file.path(out_dir, "zone_pupil_model_data.csv"))
lrt <- fit_zone_interactions(zone_data)
write_csv(lrt, file.path(out_dir, "zone_pupil_interaction_lrt.csv"))
print(lrt, width = Inf)
