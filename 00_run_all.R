# =============================================================================
# 00_run_all.R  —  Master Runner
# =============================================================================
# source("00_run_all.R")               — full pipeline, no GBM
# source("00_run_all.R"); run_with_gbm() — include M5 ensemble (~2 min extra)
#
# Outputs written to output/:
#   backtest_summary.csv    per-model per-WC scores
#   backtest_overall.csv    aggregated across all WCs
#   wc2026_predictions.csv  win probabilities by model and team
#   plots/                  ggplot PNGs
# =============================================================================

library(tidyverse)
library(lubridate)
library(scales)

source("01_data.R")
source("02_models.R")
source("03_backtest.R")
source("04_simulate.R")

dir.create("output/plots", recursive = TRUE, showWarnings = FALSE)

# ── Step 1: Load data ─────────────────────────────────────────────────────────
cat("\n── Step 1: Load data\n")
data     <- load_all(from_year = 1994)
results  <- data$results
rankings <- data$rankings
groups   <- data$groups

cat(sprintf("   %d international results  |  %d ranked teams  |  %d groups\n",
            nrow(results), nrow(rankings), n_distinct(groups$group)))

# ── Step 2: Fit models ────────────────────────────────────────────────────────
cat("\n── Step 2: Fit models\n")

# Set include_gbm = TRUE to also fit M5 (~2 min extra, requires gbm + zoo packages)
# install.packages(c("gbm", "zoo"))
models <- fit_all_models(results, rankings,
                         include_gbm            = FALSE,
                         include_hierarchical   = TRUE)

# Show what the models actually compute — goals first, outcomes second
cat("  Sample predictions — Argentina vs France (neutral venue):\n\n")
cat("  The Poisson models (M2/M3/M4/M4b) work by predicting expected goals\n")
cat("  for each team, then deriving win/draw/lose from the full scoreline\n")
cat("  distribution. M0 and M1 skip goals entirely and go straight to outcomes.\n\n")

cat(sprintf("  %-5s  %-7s  %-7s  %-6s  %-8s  %-8s  %-8s\n",
            "Model", "xG Arg", "xG Fra", "Score", "Arg win%", "Draw%", "Fra win%"))
cat("  ", strrep("─", 62), "\n", sep = "")
for (nm in names(models)) {
  p <- predict_match(models[[nm]], "Argentina", "France", neutral = TRUE)
  xg_h  <- if (!is.null(p$xg_home)) sprintf("%.2f", p$xg_home) else "n/a"
  xg_a  <- if (!is.null(p$xg_away)) sprintf("%.2f", p$xg_away) else "n/a"
  score <- if (!is.null(p$ml_score)) p$ml_score else "n/a"
  cat(sprintf("  %-5s  %-7s  %-7s  %-6s  %7.1f%%   %6.1f%%   %7.1f%%\n",
              nm, xg_h, xg_a, score,
              p$p_home * 100, p$p_draw * 100, p$p_away * 100))
}

# ── Step 3: Backtest ──────────────────────────────────────────────────────────
cat("\n── Step 3: Walk-forward backtest (2006–2022)\n")

# Automatically include M5 if it was fitted
models_to_run <- names(models)
include_gbm   <- "M5" %in% models_to_run

backtest <- run_backtest(
  results, rankings,
  wc_years      = c(2006, 2010, 2014, 2018, 2022),
  models_to_run = models_to_run,
  include_gbm   = include_gbm
)

write_csv(backtest$summaries, "output/backtest_summary.csv")
write_csv(backtest$overall,   "output/backtest_overall.csv")

p_rps <- plot_rps_by_year(backtest$summaries)
p_acc <- plot_accuracy_comparison(backtest$overall)
cal   <- calibration_data(backtest$all_preds)
p_cal <- plot_calibration(cal, "M4")

ggsave("output/plots/rps_by_year.png",    p_rps, width = 10, height = 5, dpi = 150)
ggsave("output/plots/accuracy_bars.png",  p_acc, width = 7,  height = 5, dpi = 150)
ggsave("output/plots/calibration_m4.png", p_cal, width = 9,  height = 5, dpi = 150)
cat("  Plots saved to output/plots/\n")

# ── Step 4: Simulate 2026 tournament ─────────────────────────────────────────
cat("\n── Step 4: Monte Carlo simulation (5 000 runs per model)\n")
mc_results <- imap(models, function(mod, name) {
  cat(sprintf("  %s … ", name))
  mc <- run_monte_carlo(mod, groups, n_sims = 5000)
  cat("done\n")
  mc
})

cat("\n  2026 World Cup win probabilities (M4 — best model from backtest):\n")
print_wc_predictions(mc_results$M4, rankings, top_n = 16)

combined_preds <- compare_predictions(models, groups, n_sims = 2000)
write_csv(combined_preds, "output/wc2026_predictions.csv")

# Stage probability heatmap
stage_plot_data <- mc_results$M4$probs |>
  left_join(rankings |> select(team, confederation), by = "team") |>
  filter(Win > 0.005) |>
  pivot_longer(c(Qualify, R16, QF, SF, Win),
               names_to = "stage", values_to = "prob") |>
  mutate(stage = factor(stage, levels = c("Qualify","R16","QF","SF","Win")),
         team  = reorder(team, prob * (stage == "Win")))

p_stages <- ggplot(stage_plot_data, aes(x = stage, y = team, fill = prob)) +
  geom_tile(colour = "white", linewidth = 0.3) +
  geom_text(aes(label = sprintf("%.0f%%", prob * 100)), size = 2.8) +
  scale_fill_gradient(low = "#eaf0fb", high = "#1a4f99",
                      labels = scales::percent, name = "Probability") +
  labs(title = "2026 WC stage probabilities  (M4: DC + ELO prior)",
       x = NULL, y = NULL) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))

p_compare <- imap_dfr(mc_results, function(mc, nm) {
  mc$probs |> head(10) |> select(team, Win) |> mutate(model = nm)
}) |>
  ggplot(aes(x = reorder(team, -Win), y = Win, fill = model, group = model)) +
  geom_col(position = "dodge", alpha = 0.85) +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_brewer(palette = "Set2") +
  labs(title = "Win probabilities by model — top 10 teams",
       x = NULL, y = "P(win tournament)", fill = NULL) +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1),
        legend.position = "bottom")

ggsave("output/plots/stage_heatmap.png",        p_stages,  width = 10, height = 9,  dpi = 150)
ggsave("output/plots/model_comparison_wins.png", p_compare, width = 12, height = 6,  dpi = 150)

cat("\n  All outputs written to output/\n\n")
