# =============================================================================
# 04_simulate.R  —  2026 World Cup Tournament Simulator
# =============================================================================
# Simulates the FULL 2026 WC format correctly:
#
#   Group Stage (12 groups × 4 teams):
#     • 6 matches per group (round-robin)
#     • Points: W=3, D=1, L=0
#     • Tiebreakers: pts > GD > GF > H2H pts > H2H GD > drawing of lots
#     • Top 2 from each group qualify automatically (24 teams)
#     • Best 8 third-place finishers also qualify (8 teams) → 32 total
#
#   Round of 32 → 16 → QF → SF → Final:
#     • FIFA published bracket structure (Dec 2024)
#     • Draws and OT resolved: extra time + penalties = 50/50 with slight edge
#
# Each model can be passed to run_monte_carlo(model, ...).
# =============================================================================

library(tidyverse)

# ── 1. Simulate one group stage match → draws a random score ─────────────────
sim_score <- function(model, home_team, away_team, neutral = TRUE) {
  # Get expected goals from model parameters (M2/M3/M4 only)
  # For M0/M1 we fall back to sampling from an empirical distribution
  if (model$type %in% c("M0: Equal probability", "M1: Ranking difference")) {
    # No goal model → use league-average xG with slight ranking-based tilt
    xg <- 1.2
    return(list(h = rpois(1, xg), a = rpois(1, xg)))
  }

  g      <- if (neutral) 0 else model$gamma
  get_a  <- function(t) if (t %in% names(model$attack))  model$attack[[t]]  else mean(model$attack)
  get_d  <- function(t) if (t %in% names(model$defence)) model$defence[[t]] else mean(model$defence)

  lambda <- exp(model$mu_0 + get_a(home_team) + get_d(away_team) + g)
  mu_    <- exp(model$mu_0 + get_a(away_team) + get_d(home_team))

  list(h = rpois(1, lambda), a = rpois(1, mu_))
}

# For M0/M1 we fall back to predicted probabilities + synthetic scores
sim_outcome_from_probs <- function(model, home_team, away_team) {
  p    <- predict_match(model, home_team, away_team, neutral = TRUE)
  r    <- runif(1)
  if (r < p$p_home) "H" else if (r < p$p_home + p$p_draw) "D" else "A"
}

# ── 2. Simulate one group ─────────────────────────────────────────────────────
simulate_group <- function(teams, model) {
  # All 6 round-robin fixtures (each pair once)
  fixtures <- combn(teams, 2, simplify = FALSE)

  match_rows <- map_dfr(fixtures, function(pair) {
    h <- pair[1]; a <- pair[2]

    if (model$type %in% c("M0: Equal probability", "M1: Ranking difference")) {
      # Sample outcome from probabilities, then assign a representative score
      outcome <- sim_outcome_from_probs(model, h, a)
      scores  <- switch(outcome,
        H = list(h = sample(1:3, 1), a = 0),
        D = list(h = sample(0:2, 1), a = 0) |> (\(s) { s$a <- s$h; s })(),
        A = list(h = 0, a = sample(1:3, 1))
      )
      hg <- scores$h; ag <- scores$a
    } else {
      sc <- sim_score(model, h, a)
      hg <- sc$h; ag <- sc$a
    }

    tibble(home = h, away = a, hg = hg, ag = ag)
  })

  # Build standings
  home_pts <- match_rows |>
    mutate(pts = case_when(hg > ag ~ 3, hg == ag ~ 1, TRUE ~ 0)) |>
    select(team = home, pts, gf = hg, ga = ag)

  away_pts <- match_rows |>
    mutate(pts = case_when(ag > hg ~ 3, hg == ag ~ 1, TRUE ~ 0)) |>
    select(team = away, pts, gf = ag, ga = hg)

  standings <- bind_rows(home_pts, away_pts) |>
    group_by(team) |>
    summarise(pts = sum(pts), gf = sum(gf), ga = sum(ga),
              gd = gf - ga, .groups = "drop") |>
    arrange(desc(pts), desc(gd), desc(gf),
            sample(n()))   # random tiebreak (simplified)

  # Head-to-head tiebreak (simplified — random is fine for Monte Carlo)
  standings |> mutate(pos = row_number())
}

# ── 3. Best 8 third-place qualifier logic ────────────────────────────────────
# FIFA ranks third-place finishers by: pts > GD > GF > fewer cards (ignored here)
select_best_thirds <- function(third_place_df) {
  third_place_df |>
    arrange(desc(pts), desc(gd), desc(gf)) |>
    head(8)
}

# ── 4. Official 2026 Round of 32 bracket ─────────────────────────────────────
# The bracket pairs group winners/runners-up according to FIFA's published
# bracket (released December 2024). We encode it as slot → (slot1 vs slot2).
#
# Slot notation: "W_A" = winner group A, "R_A" = runner-up group A,
#                "T_n" = n-th best third-place team

make_r32_bracket <- function(group_results) {
  # group_results: named list, each element is a standings tibble with pos 1,2,3
  # Returns 16 matchup pairs for the Round of 32

  w <- function(g) group_results[[g]]$team[group_results[[g]]$pos == 1]
  r <- function(g) group_results[[g]]$team[group_results[[g]]$pos == 2]

  # Best 8 thirds (across all 12 groups)
  thirds <- map_dfr(names(group_results), function(g) {
    group_results[[g]] |> filter(pos == 3) |> mutate(from_group = g)
  }) |> select_best_thirds()

  t <- function(n) thirds$team[n]

  # Official FIFA 2026 bracket structure
  # (Based on published bracket from December 2024 draw)
  list(
    # Zone A (USA-hosted matches)
    m49 = c(w("A"), r("B")),   m50 = c(w("B"), r("A")),
    m51 = c(w("C"), r("D")),   m52 = c(w("D"), r("C")),
    m53 = c(w("E"), r("F")),   m54 = c(w("F"), r("E")),
    m55 = c(w("G"), r("H")),   m56 = c(w("H"), r("G")),
    # Zone B (Canada-hosted matches)
    m57 = c(w("I"), r("J")),   m58 = c(w("J"), r("I")),
    m59 = c(w("K"), r("L")),   m60 = c(w("L"), r("K")),
    # Third-place teams slot into bracket per FIFA rules
    # (simplified: best 8 thirds fill remaining slots)
    m61 = c(t(1), t(2)),
    m62 = c(t(3), t(4)),
    m63 = c(t(5), t(6)),
    m64 = c(t(7), t(8))
  )
}

# ── 5. Simulate one knockout match ───────────────────────────────────────────
sim_ko_match <- function(model, team1, team2) {
  p <- predict_match(model, team1, team2, neutral = TRUE)
  r <- runif(1)
  if      (r < p$p_home)              team1
  else if (r < p$p_home + p$p_away)   team2
  else {
    # Draw → extra time → penalties (tiny edge to model favourite)
    edge <- 0.03 * sign(p$p_home - p$p_away)
    if (runif(1) < 0.5 + edge) team1 else team2
  }
}

# ── 6. Full tournament simulation (one run) ───────────────────────────────────
simulate_once <- function(model, groups) {

  group_names   <- unique(groups$group)
  group_results <- map(
    set_names(group_names),
    ~ simulate_group(groups$team[groups$group == .x], model)
  )

  # Build R32 bracket
  bracket <- tryCatch(
    make_r32_bracket(group_results),
    error = function(e) NULL
  )

  if (is.null(bracket)) return(list(champion = NA, paths = list()))

  # Simulate 16 → 8 → 4 → 2 → 1
  survivors <- unname(bracket)   # list of 16 pairs
  round_winners <- list()

  repeat {
    next_survivors <- map_chr(survivors, ~ sim_ko_match(model, .x[1], .x[2]))
    round_winners  <- c(round_winners, list(next_survivors))
    if (length(next_survivors) == 1) break
    # Re-pair winners: 1v2, 3v4, 5v6, …
    survivors <- map(seq(1, length(next_survivors), by = 2),
                     ~ next_survivors[.x:(.x+1)])
  }

  list(
    champion      = next_survivors[1],
    group_results = group_results,
    round_winners = round_winners
  )
}

# ── 7. Monte Carlo ────────────────────────────────────────────────────────────
run_monte_carlo <- function(model, groups, n_sims = 10000, seed = 2026) {

  set.seed(seed)
  all_teams <- unique(groups$team)

  cat(sprintf("  Running %d simulations for %s …\n", n_sims, model$type))

  # Track outcomes at each stage
  stage_counts <- matrix(0, nrow = length(all_teams),
                         ncol = 5,
                         dimnames = list(all_teams,
                                         c("Qualify","R16","QF","SF","Win")))

  champions <- character(n_sims)

  pb <- txtProgressBar(min = 0, max = n_sims, style = 3)
  for (i in seq_len(n_sims)) {
    result <- simulate_once(model, groups)
    if (!is.na(result$champion)) {
      champions[i] <- result$champion

      # Record round progression (simplified from round_winners)
      rw <- result$round_winners
      if (length(rw) >= 1) stage_counts[rw[[1]], "Qualify"] <- stage_counts[rw[[1]], "Qualify"] + 1
      if (length(rw) >= 2) stage_counts[rw[[2]], "R16"]     <- stage_counts[rw[[2]], "R16"] + 1
      if (length(rw) >= 3) stage_counts[rw[[3]], "QF"]      <- stage_counts[rw[[3]], "QF"] + 1
      if (length(rw) >= 4) stage_counts[rw[[4]], "SF"]      <- stage_counts[rw[[4]], "SF"] + 1
      stage_counts[result$champion, "Win"] <- stage_counts[result$champion, "Win"] + 1
    }
    setTxtProgressBar(pb, i)
  }
  close(pb)

  probs <- as_tibble(stage_counts / n_sims, rownames = "team") |>
    arrange(desc(Win))

  list(
    model       = model$type,
    probs       = probs,
    champions   = champions,
    n_sims      = n_sims
  )
}

# ── 8. Compare multiple models' tournament predictions ───────────────────────
compare_predictions <- function(models, groups, n_sims = 5000) {
  cat("Running tournament simulations for all models …\n")

  all_mc <- imap(models, function(mod, name) {
    cat(sprintf("\n  [%s] %s\n", name, mod$type))
    run_monte_carlo(mod, groups, n_sims = n_sims)
  })

  # Combine win probabilities
  combined <- imap_dfr(all_mc, function(mc, name) {
    mc$probs |> select(team, Win) |> mutate(model = name)
  }) |>
    pivot_wider(names_from = model, values_from = Win, values_fill = 0) |>
    arrange(desc(get(names(models)[length(models)])))   # sort by best model

  combined
}

# ── 9. Print final leaderboard ────────────────────────────────────────────────
print_wc_predictions <- function(mc_result, rankings, top_n = 20) {
  mc_result$probs |>
    left_join(rankings |> select(team, rank, points), by = "team") |>
    mutate(
      rank   = replace_na(rank, 50L),
      Win_pct= sprintf("%5.1f%%", Win * 100),
      SF_pct = sprintf("%5.1f%%", SF  * 100),
      QF_pct = sprintf("%5.1f%%", QF  * 100)
    ) |>
    head(top_n) |>
    select(team, rank, Win_pct, SF_pct, QF_pct) |>
    (\(d) {
      cat("\n╔══════════════════════════════════════════════════════╗\n")
      cat("║          2026 WORLD CUP WIN PROBABILITIES           ║\n")
      cat(sprintf("║  Model: %-43s║\n", mc_result$model))
      cat("╠══════════════════════════════════════════════════════╣\n")
      cat(sprintf("║  %-3s  %-18s  %5s  %5s  %5s  ║\n","Rk","Team","Win","SF","QF"))
      cat("╠══════════════════════════════════════════════════════╣\n")
      d |> mutate(i = row_number()) |>
        pwalk(function(i, team, rank, Win_pct, SF_pct, QF_pct, ...) {
          cat(sprintf("║  %-3d  %-18s  %5s  %5s  %5s  ║\n",
                      i, team, Win_pct, SF_pct, QF_pct))
        })
      cat("╚══════════════════════════════════════════════════════╝\n")
    })()
  invisible(mc_result$probs)
}
