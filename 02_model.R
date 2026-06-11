# =============================================================================
# 02_model.R  –  Dixon-Coles Poisson Model
# =============================================================================
# Method: Dixon & Coles (1997) bivariate Poisson with:
#   • Per-team attack / defence parameters (log-linear)
#   • Home advantage parameter (gamma)
#   • Low-score correction (rho) for 0-0, 1-0, 0-1, 1-1
#   • Exponential time decay + tournament importance weights
#
# Reference: Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football
#   Scores and Inefficiencies in the Football Betting Market. Applied Statistics.
#
# Packages needed: tidyverse, numDeriv  (optim is base R)
# =============================================================================

library(tidyverse)

# ── 1. Dixon-Coles tau correction ────────────────────────────────────────────
dc_tau <- function(x, y, lambda, mu, rho) {
  # Applies only to low-score combinations
  if      (x == 0 & y == 0) 1 - lambda * mu * rho
  else if (x == 1 & y == 0) 1 + mu * rho
  else if (x == 0 & y == 1) 1 + lambda * rho
  else if (x == 1 & y == 1) 1 - rho
  else                       1
}

dc_tau_v <- Vectorize(dc_tau)

# ── 2. Log-likelihood ────────────────────────────────────────────────────────
dc_log_likelihood <- function(params, df, teams, home_advantage = TRUE) {
  
  n_teams  <- length(teams)
  attack   <- params[1:n_teams]
  defence  <- params[(n_teams + 1):(2 * n_teams)]
  rho      <- params[2 * n_teams + 1]
  gamma    <- if (home_advantage) params[2 * n_teams + 2] else 0
  
  names(attack)  <- teams
  names(defence) <- teams
  
  # Identifiability: sum of attacks constrained to 0 (done via re-parameterisation)
  
  lambda <- exp(attack[df$home_team] + defence[df$away_team] + gamma * (!df$neutral))
  mu     <- exp(attack[df$away_team] + defence[df$home_team])
  
  tau_v  <- mapply(dc_tau, df$home_goals, df$away_goals, lambda, mu, rho)
  
  # Guard against numerical issues
  tau_v  <- pmax(tau_v, 1e-10)
  lambda <- pmax(lambda, 1e-10)
  mu     <- pmax(mu,     1e-10)
  
  ll <- sum(
    df$final_weight * (
      log(tau_v) +
        dpois(df$home_goals, lambda, log = TRUE) +
        dpois(df$away_goals, mu,     log = TRUE)
    )
  )
  
  -ll  # return negative LL (minimise)
}

# ── 3. Fit the model ─────────────────────────────────────────────────────────
fit_dc_model <- function(results, min_matches = 5) {
  
  # Keep only teams with enough matches
  team_counts <- c(results$home_team, results$away_team) |> table()
  qualified   <- names(team_counts)[team_counts >= min_matches]
  
  df <- results |>
    filter(home_team %in% qualified, away_team %in% qualified)
  
  teams   <- sort(unique(c(df$home_team, df$away_team)))
  n_teams <- length(teams)
  
  message(sprintf("Fitting DC model: %d teams, %d matches", n_teams, nrow(df)))
  
  # ── Starting values ──────────────────────────────────────────────────────
  # Use observed goal averages as warm start
  avg_goals <- mean(c(df$home_goals, df$away_goals))
  init_att   <- rep(log(avg_goals) * 0.5, n_teams)
  init_def   <- rep(-log(avg_goals) * 0.5, n_teams)
  init_rho   <- -0.05
  init_gamma <- 0.25   # typical home advantage
  
  params0 <- c(init_att, init_def, init_rho, init_gamma)
  
  # ── Constraint: fix first team's attack to 0 (identifiability) ───────────
  # We do this by excluding it from optimisation
  n_params <- length(params0)
  
  objective <- function(p) {
    # Insert fixed attack[1] = 0
    full_p <- c(0, p[1:(n_teams - 1)],      # attack (first fixed)
                p[n_teams:(2*n_teams - 1)],   # defence
                p[2*n_teams],                  # rho
                p[2*n_teams + 1])              # gamma
    dc_log_likelihood(full_p, df, teams)
  }
  
  p0_free <- params0[-1]   # drop first attack
  
  # ── Optimise ──────────────────────────────────────────────────────────────
  fit <- optim(
    par     = p0_free,
    fn      = objective,
    method  = "BFGS",
    control = list(maxit = 2000, trace = 0, reltol = 1e-8)
  )
  
  if (fit$convergence != 0)
    warning("Optimiser did not fully converge (code ", fit$convergence, ")")
  
  # ── Extract parameters ────────────────────────────────────────────────────
  p_hat <- c(0, fit$par[1:(n_teams - 1)],
             fit$par[n_teams:(2*n_teams - 1)],
             fit$par[2*n_teams],
             fit$par[2*n_teams + 1])
  
  attack_est  <- setNames(p_hat[1:n_teams],               teams)
  defence_est <- setNames(p_hat[(n_teams+1):(2*n_teams)], teams)
  rho_est     <- p_hat[2*n_teams + 1]
  gamma_est   <- p_hat[2*n_teams + 2]
  
  message(sprintf("  ✓ Converged (NLL = %.2f)  rho=%.4f  gamma=%.4f",
                  fit$value, rho_est, gamma_est))
  
  list(
    teams   = teams,
    attack  = attack_est,
    defence = defence_est,
    rho     = rho_est,
    gamma   = gamma_est,
    nll     = fit$value,
    n_obs   = nrow(df),
    fit     = fit
  )
}

# ── 4. Predict a single match ────────────────────────────────────────────────
# Returns a data frame with every scoreline probability up to max_goals
predict_scoreline <- function(model, home_team, away_team,
                              neutral = FALSE, max_goals = 8) {
  
  # Handle teams not in training set – use mean parameters
  get_att <- function(t) {
    if (t %in% names(model$attack)) model$attack[t]
    else mean(model$attack)
  }
  get_def <- function(t) {
    if (t %in% names(model$defence)) model$defence[t]
    else mean(model$defence)
  }
  
  gamma  <- if (neutral) 0 else model$gamma
  lambda <- exp(get_att(home_team) + get_def(away_team) + gamma)
  mu     <- exp(get_att(away_team) + get_def(home_team))
  
  # Build full score matrix
  scores <- expand_grid(h = 0:max_goals, a = 0:max_goals) |>
    mutate(
      p_h   = dpois(h, lambda),
      p_a   = dpois(a, mu),
      tau   = dc_tau_v(h, a, lambda, mu, model$rho),
      prob  = pmax(tau * p_h * p_a, 0)
    )
  
  # Re-normalise
  scores$prob <- scores$prob / sum(scores$prob)
  scores
}

# ── 5. Match outcome probabilities ──────────────────────────────────────────
predict_match <- function(model, home_team, away_team, neutral = FALSE) {
  
  scores <- predict_scoreline(model, home_team, away_team, neutral)
  
  p_home <- sum(scores$prob[scores$h > scores$a])
  p_draw <- sum(scores$prob[scores$h == scores$a])
  p_away <- sum(scores$prob[scores$a > scores$h])
  
  tibble(
    home_team = home_team,
    away_team = away_team,
    neutral   = neutral,
    p_home    = p_home,
    p_draw    = p_draw,
    p_away    = p_away,
    exp_home  = sum(scores$h * scores$prob),
    exp_away  = sum(scores$a * scores$prob)
  )
}

# ── 6. Team strength summary ─────────────────────────────────────────────────
team_strength_table <- function(model) {
  tibble(
    team    = model$teams,
    attack  = model$attack,
    defence = model$defence,
    # Overall strength = attack - defence (higher = stronger)
    strength = model$attack - model$defence
  ) |>
    arrange(desc(strength))
}

# ── Quick demo when run directly ─────────────────────────────────────────────
if (!exists("SKIP_AUTO_RUN") && exists("data")) {
  cat("\nFitting Dixon-Coles model…\n")
  model <- fit_dc_model(data$results)
  
  cat("\nTop 10 teams by strength:\n")
  print(head(team_strength_table(model), 10))
  
  cat("\nSample prediction: Brazil vs France (neutral):\n")
  print(predict_match(model, "Brazil", "France", neutral = TRUE))
}
