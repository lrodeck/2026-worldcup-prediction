# =============================================================================
# 03_backtest.R  —  Walk-Forward Model Comparison
# =============================================================================
# For each historical World Cup (2002–2022):
#   1. Split data: train = everything BEFORE tournament, test = WC matches
#   2. Fit all 6 models on identical training data
#   3. Predict every group-stage match with every model
#   4. Score with RPS, Brier, Log-Loss, and Accuracy
#
# Walk-forward = no lookahead bias. The model at WC 2010 never sees 2010+ data.
#
# Metrics explained:
#   RPS  (Ranked Probability Score): penalises confident wrong predictions
#        on ordered outcomes (A < D < H). Lower is better. Baseline = 0.222.
#   Brier: mean squared error of probability vector. Lower = better.
#   Log-Loss: −log(probability assigned to the correct outcome). Lower = better.
#   Accuracy: did the mode of the distribution match the actual outcome?
# =============================================================================

library(tidyverse)
library(lubridate)

# ── Evaluation metrics ───────────────────────────────────────────────────────

# Ranked Probability Score for 3-way outcome
# Outcomes are ORDERED: Away < Draw < Home (ordered by "home-ness")
rps3 <- function(p_h, p_d, p_a, outcome) {
  # Cumulative predicted probabilities
  cum_p  <- cumsum(c(p_a, p_d, p_h))          # order: A, D, H
  # Cumulative actual
  cum_a  <- switch(outcome,
                   A = c(1, 1, 1),
                   D = c(0, 1, 1),
                   H = c(0, 0, 1)
  )
  mean((cum_p - cum_a)^2)
}

brier3 <- function(p_h, p_d, p_a, outcome) {
  act <- switch(outcome, H = c(1,0,0), D = c(0,1,0), A = c(0,0,1))
  sum((c(p_h, p_d, p_a) - act)^2)
}

logloss3 <- function(p_h, p_d, p_a, outcome) {
  p <- switch(outcome, H = p_h, D = p_d, A = p_a)
  -log(max(p, 1e-10))
}

# Most likely predicted outcome
mode_outcome <- function(p_h, p_d, p_a) {
  idx <- which.max(c(p_h, p_d, p_a))
  c("H", "D", "A")[idx]
}

# ── Evaluate a set of predictions ────────────────────────────────────────────
score_predictions <- function(preds) {
  preds |>
    mutate(
      rps      = pmap_dbl(list(p_home, p_draw, p_away, actual), rps3),
      brier    = pmap_dbl(list(p_home, p_draw, p_away, actual), brier3),
      logloss  = pmap_dbl(list(p_home, p_draw, p_away, actual), logloss3),
      pred_out = pmap_chr(list(p_home, p_draw, p_away), mode_outcome),
      correct  = pred_out == actual
    )
}

# ── Single tournament backtest ────────────────────────────────────────────────
backtest_one <- function(results, rankings, wc_year,
                         models_to_run = c("M0","M1","M2","M3","M4"),
                         include_gbm   = FALSE) {
  
  cutoff     <- ymd(paste0(wc_year, "-05-01"))
  train      <- results |> filter(date < cutoff)
  wc_matches <- results |>
    filter(tournament == "FIFA World Cup", year(date) == wc_year) |>
    mutate(neutral = TRUE)
  
  if (nrow(wc_matches) == 0) {
    cat(sprintf("  %d  no WC matches found in dataset, skipping\n", wc_year))
    return(NULL)
  }
  
  cat(sprintf("\n  %d World Cup  (%d training matches → %d WC matches to predict)\n",
              wc_year, nrow(train), nrow(wc_matches)))
  
  fitted <- list()
  if ("M0" %in% models_to_run) fitted$M0 <- fit_m0(train)
  if ("M1" %in% models_to_run) fitted$M1 <- fit_m1(train, rankings)
  if ("M2" %in% models_to_run) fitted$M2 <- fit_m2(train)
  if ("M3" %in% models_to_run) fitted$M3 <- fit_m3(train)
  if ("M4" %in% models_to_run) fitted$M4 <- fit_m4(train, rankings)
  if (include_gbm && "M5" %in% models_to_run)
    fitted$M5 <- fit_m5(train, rankings, m4_model = fitted$M4)
  
  all_preds <- imap_dfr(fitted, function(mod, model_name) {
    wc_matches |>
      rowwise() |>
      mutate(
        pred   = list(predict_match(mod, home_team, away_team, neutral = TRUE)),
        model  = model_name,
        p_home = pred$p_home,
        p_draw = pred$p_draw,
        p_away = pred$p_away
      ) |>
      ungroup() |>
      select(-pred)
  })
  
  scored  <- score_predictions(all_preds)
  summary <- scored |>
    group_by(model) |>
    summarise(
      wc_year    = wc_year,
      n          = n(),
      accuracy   = mean(correct),
      mean_rps   = mean(rps),
      mean_brier = mean(brier),
      mean_ll    = mean(logloss),
      .groups    = "drop"
    ) |>
    select(model, wc_year, everything())
  
  # Print a compact one-line-per-model result for this WC year
  cat(sprintf("  %-5s  %-8s  %-8s  %-8s\n", "Model", "Accuracy", "RPS", "LogLoss"))
  cat("  ", strrep("─", 34), "\n", sep = "")
  summary |>
    arrange(mean_rps) |>
    pwalk(function(model, accuracy, mean_rps, mean_ll, ...) {
      cat(sprintf("  %-5s  %6.1f%%   %6.4f   %6.4f\n",
                  model, accuracy * 100, mean_rps, mean_ll))
    })
  
  list(predictions = scored, summary = summary)
}

# ── Full walk-forward backtest across all WCs ─────────────────────────────────
run_backtest <- function(results, rankings,
                         wc_years      = c(2006, 2010, 2014, 2018, 2022),
                         models_to_run = c("M0","M1","M2","M3","M4"),
                         include_gbm   = FALSE) {
  
  cat("\n  Walk-forward backtest — fitting on pre-tournament data only\n")
  cat("  Testing on:", paste(wc_years, collapse = ", "), "\n")
  
  results_list <- map(wc_years, ~ backtest_one(
    results, rankings, .x, models_to_run, include_gbm
  ))
  names(results_list) <- as.character(wc_years)
  
  all_summaries <- map_dfr(results_list, ~ .x$summary)
  all_preds     <- map_dfr(results_list, ~ .x$predictions)
  
  overall <- all_summaries |>
    group_by(model) |>
    summarise(
      across(c(accuracy, mean_rps, mean_brier, mean_ll), mean),
      total_matches = sum(n),
      .groups = "drop"
    ) |>
    arrange(mean_rps)
  
  baseline_rps <- rps3(1/3, 1/3, 1/3, "H")
  
  # Clean summary table — each column has a plain-English label,
  # baseline row makes it immediately clear how much each model improves
  cat("\n  Overall results across all tested World Cups\n")
  cat(sprintf("  %-5s  %8s  %8s  %8s  %8s  %7s\n",
              "Model", "Accuracy", "RPS", "Brier", "LogLoss", "n"))
  cat("  ", strrep("─", 58), "\n", sep = "")
  
  overall |>
    pwalk(function(model, accuracy, mean_rps, mean_brier, mean_ll, total_matches, ...) {
      cat(sprintf("  %-5s  %7.1f%%   %7.4f  %7.4f  %8.4f  %6d\n",
                  model, accuracy * 100, mean_rps, mean_brier, mean_ll, total_matches))
    })
  
  cat("  ", strrep("─", 58), "\n", sep = "")
  cat(sprintf("  %-5s  %8s   %7.4f  %7s  %8s  %6s\n",
              "Naïve", "33.3%", baseline_rps, "—", "—", "—"))
  cat("  (Naïve = assign 33% to every outcome — the floor any model must beat)\n\n")
  
  list(
    by_year   = results_list,
    overall   = overall,
    summaries = all_summaries,
    all_preds = all_preds
  )
}

# ── Calibration analysis ──────────────────────────────────────────────────────
calibration_data <- function(all_preds, n_bins = 8) {
  bind_rows(
    all_preds |> mutate(prob = p_home, hit = actual == "H", outcome = "Home win"),
    all_preds |> mutate(prob = p_draw, hit = actual == "D", outcome = "Draw"),
    all_preds |> mutate(prob = p_away, hit = actual == "A", outcome = "Away win")
  ) |>
    mutate(bin = cut(prob, breaks = seq(0, 1, length.out = n_bins + 1),
                     include.lowest = TRUE)) |>
    group_by(model, outcome, bin) |>
    summarise(mean_pred = mean(prob), mean_obs = mean(hit), n = n(),
              .groups = "drop")
}

# ── Plots ─────────────────────────────────────────────────────────────────────

# RPS over time — one line per model, clearly labelled at the right edge
# rather than a legend, so you don't have to look back and forth
plot_rps_by_year <- function(summaries) {
  
  model_colours <- c(
    M0  = "#cccccc", M1 = "#f4a261", M2 = "#457b9d",
    M3  = "#1d3557", M4 = "#e63946", M4b = "#2a9d8f"
  )
  
  labels <- summaries |>
    group_by(model) |>
    filter(wc_year == max(wc_year)) |>
    ungroup()
  
  ggplot(summaries,
         aes(x = factor(wc_year), y = mean_rps, colour = model, group = model)) +
    geom_hline(yintercept = 0.222, linetype = "dashed",
               colour = "#aaaaaa", linewidth = 0.5) +
    annotate("text", x = 0.6, y = 0.218,
             label = "If you just said '33% chance' for every match",
             hjust = 0, colour = "#aaaaaa", size = 3.2) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    geom_text(data = labels,
              aes(label = sprintf("%s  %.3f", model, mean_rps)),
              hjust = -0.1, size = 3.2, fontface = "bold") +
    scale_colour_manual(values = model_colours) +
    scale_x_discrete(expand = expansion(add = c(0.3, 1.2))) +
    scale_y_continuous(
      breaks = seq(0.10, 0.23, by = 0.02),
      labels = function(x) sprintf("%.2f", x)
    ) +
    labs(
      title    = "How confident and correct were the predictions?",
      subtitle = paste0(
        "Lower score = better predictions.\n",
        "This penalises both wrong predictions AND being overconfident about them.\n",
        "A model that says '90% Argentina' and Argentina loses is punished far more\n",
        "than one that said '55% Argentina'. Dashed line = saying 33% for everything."
      ),
      x    = "World Cup",
      y    = "Prediction error score  (lower = better)",
      colour = NULL
    ) +
    theme_minimal(base_size = 13) +
    theme(legend.position = "none",
          panel.grid.minor = element_blank(),
          plot.subtitle = element_text(colour = "grey40", size = 9))
}

plot_accuracy_comparison <- function(overall) {
  
  model_colours <- c(
    M0  = "#cccccc", M1 = "#f4a261", M2 = "#457b9d",
    M3  = "#1d3557", M4 = "#e63946", M4b = "#2a9d8f"
  )
  
  model_labels <- c(
    M0  = "M0  Always say 33/33/33",
    M1  = "M1  FIFA ranking gap only",
    M2  = "M2  Goals model (Poisson)",
    M3  = "M3  Goals model + draw fix",
    M4  = "M4  Goals model + FIFA prior",
    M4b = "M4b Goals model + group by confederation"
  )
  
  df <- overall |>
    mutate(
      model_label = recode(model, !!!model_labels),
      model_label = reorder(model_label, accuracy)
    )
  
  # Use the label of the bottom-most model for annotate y position
  bottom_label <- levels(df$model_label)[1]
  
  ggplot(df, aes(x = accuracy, y = model_label, colour = model)) +
    geom_vline(xintercept = 1/3, linetype = "dashed", colour = "#dddddd") +
    geom_vline(xintercept = 0.50, linetype = "dashed", colour = "#bbbbbb") +
    annotate("text", x = 1/3 + 0.004, y = bottom_label,
             label = "Guessing randomly", hjust = 0, vjust = -0.5,
             size = 2.8, colour = "#aaaaaa") +
    annotate("text", x = 0.50 + 0.004, y = bottom_label,
             label = "Coin flip", hjust = 0, vjust = -0.5,
             size = 2.8, colour = "#aaaaaa") +
    geom_segment(aes(x = 1/3, xend = accuracy, yend = model_label),
                 colour = "#eeeeee", linewidth = 0.5) +
    geom_point(size = 5) +
    geom_text(aes(label = sprintf("%.1f%%", accuracy * 100)),
              nudge_x = 0.013, size = 3.5, colour = "grey30") +
    scale_colour_manual(values = model_colours) +
    scale_x_continuous(labels = scales::percent,
                       limits = c(0.25, 0.72),
                       breaks = seq(0.25, 0.70, by = 0.05)) +
    labs(
      title    = "Did the model pick the right outcome?",
      subtitle = paste0(
        "% of matches where the model's top prediction (win / draw / lose) was correct.\n",
        "All models are within ~3% of each other — the differences look small because they are.\n",
        "Football is genuinely hard to predict. The error score chart is more meaningful."
      ),
      x = "% of matches correctly predicted", y = NULL
    ) +
    theme_minimal(base_size = 13) +
    theme(legend.position = "none",
          panel.grid.major.y = element_blank(),
          panel.grid.minor   = element_blank(),
          plot.subtitle = element_text(colour = "grey40", size = 9))
}

plot_calibration <- function(cal_data, model_name) {
  
  plot_data <- cal_data |>
    filter(model == model_name) |>
    mutate(
      outcome   = factor(outcome, levels = c("Home win", "Draw", "Away win")),
      gap       = mean_obs - mean_pred,
      gap_label = sprintf("%+.0f%%", gap * 100)
    )
  
  ggplot(plot_data, aes(x = mean_pred, y = mean_obs)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed",
                colour = "grey60", linewidth = 0.5) +
    geom_segment(aes(xend = mean_pred, yend = mean_pred),
                 colour = "#dddddd", linewidth = 0.4) +
    geom_point(aes(size = n, colour = gap > 0), alpha = 0.85) +
    geom_text(aes(label = gap_label), nudge_y = 0.045, size = 3, colour = "grey30") +
    facet_wrap(~outcome, nrow = 1) +
    scale_colour_manual(
      values = c("TRUE" = "#2a9d8f", "FALSE" = "#e63946"),
      labels = c("TRUE" = "Happened more than model expected",
                 "FALSE" = "Happened less than model expected")
    ) +
    scale_size_continuous(range = c(2, 10), guide = "none") +
    scale_x_continuous(labels = scales::percent, limits = c(0, 0.75)) +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1.05)) +
    labs(
      title    = sprintf("Is the model's confidence justified?  (%s)", model_name),
      subtitle = paste0(
        "Each dot = a group of matches where the model gave similar probabilities.\n",
        "Dot on the diagonal: when the model said X%, it happened X% of the time — perfect.\n",
        "Dot above diagonal: outcome happened more than the model predicted (model too cautious).\n",
        "Dot below diagonal: outcome happened less than the model predicted (model too confident).\n",
        "Dot size = how many matches are in that group. Labels = how far off."
      ),
      x      = "What the model predicted",
      y      = "What actually happened",
      colour = NULL
    ) +
    theme_minimal(base_size = 12) +
    theme(legend.position = "bottom",
          panel.grid.minor = element_blank(),
          strip.text       = element_text(face = "bold"),
          plot.subtitle    = element_text(colour = "grey40", size = 9))
}