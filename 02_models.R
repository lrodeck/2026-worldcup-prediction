# =============================================================================
# 02_models.R  —  Model Ladder: M0 → M5
# =============================================================================
#
# Every model exposes exactly ONE public function with this signature:
#
#   predict_match(model, home_team, away_team, neutral = FALSE)
#   → tibble(home_team, away_team, p_home, p_draw, p_away)
#
# That uniform interface means the backtester and simulator can swap models
# in/out with zero changes.
#
# Model ladder:
#   M0  Equal probability          — the floor; everything should beat this
#   M1  FIFA ranking difference    — ordinal signal, logistic regression
#   M2  Poisson (Maher 1982)       — goals as independent Poisson counts
#   M3  Dixon-Coles (1997)         — Poisson + low-score correction + time decay
#   M4  Dixon-Coles + ELO prior    — shrink DC estimates toward ELO strength
#   M5  Ensemble (DC + GBM)        — stack M3 predictions with a meta-learner
#
# install.packages(c("tidyverse", "lubridate", "gbm"))
# =============================================================================

library(tidyverse)
library(lubridate)

# ═════════════════════════════════════════════════════════════════════════════
# M0 — Equal Probability
# ═════════════════════════════════════════════════════════════════════════════
# The simplest possible model: 1/3 chance for every outcome.
# This is our floor. Any model worth using must beat it on RPS / log-loss.
# It IS slightly calibrated for draws (real draw rate ~25%), but that's fine
# as a learning reference point.

fit_m0 <- function(results, ...) {
  # Nothing to fit — this model has no parameters
  list(type = "M0: Equal probability")
}

predict_match.m0 <- function(model, home_team, away_team, neutral = FALSE) {
  tibble(home_team = home_team, away_team = away_team,
         p_home    = 1/3, p_draw = 1/3, p_away = 1/3,
         xg_home   = NA_real_, xg_away = NA_real_, ml_score = NA_character_)
}


# ═════════════════════════════════════════════════════════════════════════════
# M1 — FIFA Ranking Difference (Ordinal Logistic)
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: the difference in FIFA points between two teams is a signal
# for the stronger team winning. We fit a multinomial logistic regression:
#
#   outcome ∈ {H, D, A} ~ β₀ + β₁·(rank_points_home − rank_points_away)
#                              + β₂·home_advantage
#
# The β coefficients are estimated from historical results.
# This model ignores HOW the goals were scored — just who was stronger on paper.

fit_m1 <- function(results, rankings) {

  # Join ranking points onto each match
  df <- results |>
    left_join(rankings |> select(team, points),
              by = c("home_team" = "team")) |>
    rename(pts_home = points) |>
    left_join(rankings |> select(team, points),
              by = c("away_team" = "team")) |>
    rename(pts_away = points) |>
    filter(!is.na(pts_home), !is.na(pts_away)) |>
    mutate(
      pts_diff = pts_home - pts_away,
      home_adv = as.integer(!neutral),
      # Encode outcome as ordered factor
      outcome  = factor(actual, levels = c("A", "D", "H"))
    )

  # Multinomial logistic regression via nnet::multinom
  # (base R doesn't have multinomial regression; nnet ships with R)
  suppressMessages(library(nnet))

  fit <- multinom(
    outcome ~ pts_diff + home_adv,
    data    = df,
    weights = df$final_weight,
    trace   = FALSE,
    MaxNWts = 1000
  )

  # Extract average points for teams not in rankings (fallback)
  avg_pts <- mean(rankings$points)

  list(type = "M1: Ranking difference", fit = fit,
       rankings = rankings, avg_pts = avg_pts)
}

predict_match.m1 <- function(model, home_team, away_team, neutral = FALSE) {
  get_pts <- function(t) {
    p <- model$rankings$points[model$rankings$team == t]
    if (length(p) == 0) model$avg_pts else p[1]
  }

  nd <- data.frame(
    pts_diff = get_pts(home_team) - get_pts(away_team),
    home_adv = as.integer(!neutral)
  )

  # predict() returns a matrix of class probabilities (rows = observations)
  # multinom orders classes as they appear in the factor levels: A, D, H
  probs <- predict(model$fit, newdata = nd, type = "probs")

  tibble(home_team = home_team, away_team = away_team,
         p_home    = probs["H"], p_draw = probs["D"], p_away = probs["A"],
         xg_home   = NA_real_, xg_away = NA_real_, ml_score = NA_character_)
}


# ═════════════════════════════════════════════════════════════════════════════
# M2 — Independent Poisson (Maher 1982)
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: model goals scored by each team as an independent Poisson process.
#
#   Home goals ~ Poisson(λ)    λ = exp(μ + attackH + defenceA + γ)
#   Away goals ~ Poisson(μ)    μ = exp(μ + attackA + defenceH)
#
# Parameters:
#   μ        = global intercept (log of average goals)
#   attack_i = how many goals team i tends to score  (relative to average)
#   defence_i= how many goals team i tends to concede (relative to average)
#   γ        = home advantage (added to λ only)
#
# "Independent" means we treat home and away goals as unrelated — this is
# Maher's simplification that Dixon-Coles later corrected for low scores.
#
# Identifiability: we fix attack[1] = 0 so the intercept absorbs the mean.

fit_poisson <- function(results, home_advantage = TRUE, min_matches = 5,
                        model_type = "M2") {

  counts <- table(c(results$home_team, results$away_team))
  keep   <- names(counts[counts >= min_matches])
  df     <- filter(results, home_team %in% keep, away_team %in% keep,
                   !is.na(home_goals), !is.na(away_goals),
                   !is.na(final_weight), is.finite(final_weight),
                   !is.na(neutral))

  teams <- sort(unique(c(df$home_team, df$away_team)))
  n     <- length(teams)

  n_dropped <- nrow(filter(results, home_team %in% keep, away_team %in% keep)) - nrow(df)
  if (n_dropped > 0)
    cat(sprintf("    ! Dropped %d rows with missing goals or weights\n", n_dropped))

  home_idx <- match(df$home_team, teams)
  away_idx <- match(df$away_team, teams)
  is_home  <- as.integer(!df$neutral)
  wts      <- df$final_weight
  hg       <- df$home_goals
  ag       <- df$away_goals
  global_avg <- mean(c(hg, ag))

  # Safe weighted scatter: sum values v into a length-n vector by integer index idx.
  # tapply(v, idx, sum, default=0) looks correct but `default` is not a real
  # tapply argument — it gets passed to sum(), which ignores it. Teams that never
  # appear in idx get no entry, making the returned vector shorter than n and
  # breaking gradient assembly. This helper always returns exactly length n.
  scatter <- function(v, idx) {
    out <- numeric(n)
    for (i in seq_along(v)) out[idx[i]] <- out[idx[i]] + v[i]
    out
  }

  # ── NLL + analytical gradient returned together ──────────────────────────
  # Why analytical gradient?
  # R's optim() approximates the gradient by finite differences when no gr=
  # argument is supplied. For a 482-parameter problem that means ~965 extra
  # NLL calls per step. Providing the exact gradient reduces each step to a
  # single NLL + gradient pass — roughly 100× fewer function evaluations.
  #
  # Gradient derivation for the Poisson log-likelihood:
  #   LL = Σ wᵢ [ hg·log(λ) - λ + ag·log(μ) - μ ] + const
  #   ∂LL/∂attack_j  = Σᵢ wᵢ(hg_i - λ_i) · 1[home_i=j]
  #                   + Σᵢ wᵢ(ag_i - μ_i) · 1[away_i=j]
  #   ∂LL/∂defence_j = Σᵢ wᵢ(ag_i - μ_i) · 1[home_i=j]
  #                   + Σᵢ wᵢ(hg_i - λ_i) · 1[away_i=j]

  nll_and_grad <- function(p) {
    if (any(!is.finite(p))) return(list(val = 1e12, grad = rep(0, length(p))))

    mu_0  <- p[1]
    att   <- c(0, p[2:n])
    def   <- p[(n+1):(2*n)]
    gamma <- if (home_advantage) p[2*n+1] else 0

    log_lam <- pmin(pmax(mu_0 + att[home_idx] + def[away_idx] + gamma * is_home, -10), 10)
    log_mu  <- pmin(pmax(mu_0 + att[away_idx] + def[home_idx], -10), 10)
    lam <- exp(log_lam);  mu_ <- exp(log_mu)

    rh <- wts * (hg - lam)   # weighted home residual
    ra <- wts * (ag - mu_)   # weighted away residual

    ll_h <- pmax(dpois(hg, lam, log = TRUE), -1e6)
    ll_a <- pmax(dpois(ag, mu_, log = TRUE), -1e6)
    val  <- -sum(wts * (ll_h + ll_a))

    # scatter() always produces length-n vectors, safe when some teams
    # have no home or away matches in the training window
    grad_att_raw <- -(scatter(rh, home_idx) + scatter(ra, away_idx))
    grad_def     <- -(scatter(ra, home_idx) + scatter(rh, away_idx))
    grad_mu0     <- -(sum(rh) + sum(ra))
    grad_gamma   <- if (home_advantage) -sum(rh * is_home) else NULL

    grad <- c(grad_mu0, grad_att_raw[-1], grad_def, grad_gamma)
    if (!is.finite(val)) val <- 1e12
    list(val = val, grad = grad)
  }

  # Wrappers that return value-only or gradient-only (optim interface)
  nll  <- function(p) { r <- nll_and_grad(p); r$val }
  grad <- function(p) { r <- nll_and_grad(p); r$grad }

  # ── Starting values ───────────────────────────────────────────────────────
  sv   <- tapply(c(hg, ag), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  cv   <- tapply(c(ag, hg), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  sv[is.na(sv)] <- global_avg;  cv[is.na(cv)] <- global_avg

  init_att    <- log(pmax(sv / global_avg, 0.1))
  init_def    <- log(pmax(cv / global_avg, 0.1))
  init_att[1] <- 0

  p0 <- c(log(global_avg), init_att[-1], init_def, 0.1)
  p0[!is.finite(p0)] <- 0

  if (any(!is.finite(p0)))
    stop("Non-finite p0 in ", model_type, " — inspect results for NA goals.")

  lo <- c(-5, rep(-3, n-1), rep(-3, n), -1)
  hi <- c( 5, rep( 3, n-1), rep( 3, n),  2)

  # ── Optimise with analytical gradient — eliminates finite-difference cost ─
  fit <- tryCatch(
    optim(p0, nll, gr = grad, method = "L-BFGS-B", lower = lo, upper = hi,
          control = list(maxit = 3000, factr = 1e7)),
    error = function(e) {
      cat("    ! Gradient optimiser failed, retrying without gradient\n")
      optim(p0, nll, method = "L-BFGS-B", lower = lo, upper = hi,
            control = list(maxit = 3000, factr = 1e6))
    }
  )

  if (fit$convergence != 0)
    cat(sprintf("    ! Did not fully converge (code %d) — results may be imprecise\n",
                fit$convergence))

  p     <- fit$par
  att   <- setNames(c(0, p[2:n]),   teams)
  def   <- setNames(p[(n+1):(2*n)], teams)
  gamma <- if (home_advantage) p[2*n+1] else 0
  mu_0  <- p[1]

  message(sprintf("    home advantage parameter fitted (zeroed for WC predictions)"))

  list(type = model_type, teams = teams, mu_0 = mu_0,
       attack = att, defence = def, gamma = gamma, rho = 0,
       nll = fit$value, n_obs = nrow(df))
}

fit_m2 <- function(results, ...) fit_poisson(results, model_type = "M2")

# Predict from a fitted Poisson/DC model (shared by M2, M3, M4)
predict_match.poisson <- function(model, home_team, away_team,
                                  neutral = FALSE, max_goals = 10) {
  get_a <- function(t) if (t %in% names(model$attack))  model$attack[[t]]  else mean(model$attack)
  get_d <- function(t) if (t %in% names(model$defence)) model$defence[[t]] else mean(model$defence)

  g      <- if (neutral) 0 else model$gamma
  lambda <- exp(model$mu_0 + get_a(home_team) + get_d(away_team) + g)
  mu_    <- exp(model$mu_0 + get_a(away_team) + get_d(home_team))

  # Full scoreline probability matrix — this is the core output of the model.
  # mat[i+1, j+1] = P(home scores i, away scores j).
  # Win/draw/lose probabilities are just sums over triangles of this matrix.
  i <- 0:max_goals; j <- 0:max_goals
  mat <- outer(dpois(i, lambda), dpois(j, mu_))

  # Dixon-Coles τ correction (only active for M3/M4 where rho != 0)
  rho <- model$rho
  if (rho != 0) {
    mat[1,1] <- mat[1,1] * (1 - lambda * mu_ * rho)
    mat[2,1] <- mat[2,1] * (1 + mu_    * rho)
    mat[1,2] <- mat[1,2] * (1 + lambda * rho)
    mat[2,2] <- mat[2,2] * (1 - rho)
    mat <- pmax(mat, 0)
    mat <- mat / sum(mat)
  }

  p_home <- sum(mat[row(mat) > col(mat)])
  p_draw <- sum(diag(mat))
  p_away <- sum(mat[row(mat) < col(mat)])

  # Most likely scoreline
  best   <- which(mat == max(mat), arr.ind = TRUE)[1, ]
  ml_h   <- best[1] - 1L
  ml_a   <- best[2] - 1L

  tibble(
    home_team  = home_team,
    away_team  = away_team,
    p_home     = p_home,
    p_draw     = p_draw,
    p_away     = p_away,
    xg_home    = lambda,       # expected goals — what the model actually predicts
    xg_away    = mu_,
    ml_score   = sprintf("%d-%d", ml_h, ml_a)   # most likely scoreline
  )
}

predict_match.m2 <- predict_match.poisson


# ═════════════════════════════════════════════════════════════════════════════
# M3 — Dixon-Coles (1997)
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: Poisson independence fails for low-scoring outcomes. In real data,
# 0-0 and 1-1 draws are MORE common than the Poisson model predicts, and
# 1-0 / 0-1 results are also over-represented.
#
# Dixon & Coles add a correction factor τ(x, y, λ, μ, ρ):
#
#   P(X=x, Y=y) ∝ τ(x,y) · Poisson(x;λ) · Poisson(y;μ)
#
# where ρ is a new parameter (typically negative, −0.1 to 0) that captures
# the negative correlation between home and away goals in low-score games.
#
# τ(x,y) = 1 for any x+y ≥ 3  → only affects the four low-score cells

fit_m3 <- function(results, min_matches = 5, ...) {

  counts <- table(c(results$home_team, results$away_team))
  keep   <- names(counts[counts >= min_matches])
  df     <- filter(results, home_team %in% keep, away_team %in% keep,
                   !is.na(home_goals), !is.na(away_goals),
                   !is.na(final_weight), is.finite(final_weight),
                   !is.na(neutral))

  teams <- sort(unique(c(df$home_team, df$away_team)))
  n     <- length(teams)

  home_idx <- match(df$home_team, teams)
  away_idx <- match(df$away_team, teams)
  is_home  <- as.integer(!df$neutral)
  wts      <- df$final_weight
  hg       <- df$home_goals
  ag       <- df$away_goals
  global_avg <- mean(c(hg, ag))

  # Boolean masks for the four corrected scorelines (computed once)
  m00 <- hg == 0 & ag == 0
  m10 <- hg == 1 & ag == 0
  m01 <- hg == 0 & ag == 1
  m11 <- hg == 1 & ag == 1

  # ── NLL + analytical gradient for Dixon-Coles ──────────────────────────
  # The τ correction adds a log(τ) term to the LL.
  # ∂log(τ)/∂λ  is non-zero only for the four low-score cells.
  # ∂log(τ)/∂μ  similarly.
  # ∂log(τ)/∂ρ  is computed directly.
  # Full derivation:
  #   τ(0,0) = 1 - λμρ  → ∂log(τ)/∂λ = -μρ/τ,  ∂log(τ)/∂μ = -λρ/τ
  #   τ(1,0) = 1 + μρ   → ∂log(τ)/∂λ = 0,       ∂log(τ)/∂μ =  ρ/τ
  #   τ(0,1) = 1 + λρ   → ∂log(τ)/∂λ = ρ/τ,     ∂log(τ)/∂μ = 0
  #   τ(1,1) = 1 - ρ    → ∂log(τ)/∂λ = 0,        ∂log(τ)/∂μ = 0
  # Chain rule: ∂log(τ)/∂attack_j += (∂log(τ)/∂λ)·λ for home matches of j
  #                                 + (∂log(τ)/∂μ)·μ for away matches of j

  # Safe scatter: always returns length-n vector regardless of which teams
  # appear in idx. tapply with `default=0` silently doesn't work in base R.
  scatter <- function(v, idx) {
    out <- numeric(n)
    for (i in seq_along(v)) out[idx[i]] <- out[idx[i]] + v[i]
    out
  }

  dc_nll_and_grad <- function(p) {
    if (any(!is.finite(p))) return(list(val = 1e12, grad = rep(0, length(p))))

    mu_0  <- p[1]
    att   <- c(0, p[2:n])
    def   <- p[(n+1):(2*n)]
    rho   <- p[2*n+1]
    gamma <- p[2*n+2]

    log_lam <- pmin(pmax(mu_0 + att[home_idx] + def[away_idx] + gamma * is_home, -10), 10)
    log_mu_ <- pmin(pmax(mu_0 + att[away_idx] + def[home_idx], -10), 10)
    lam <- exp(log_lam);  mu_ <- exp(log_mu_)

    tau <- rep(1.0, nrow(df))
    tau[m00] <- 1 - lam[m00] * mu_[m00] * rho
    tau[m10] <- 1 + mu_[m10] * rho
    tau[m01] <- 1 + lam[m01] * rho
    tau[m11] <- 1 - rho
    tau <- pmax(tau, 1e-10)

    ll_h <- pmax(dpois(hg, lam, log = TRUE), -1e6)
    ll_a <- pmax(dpois(ag, mu_, log = TRUE), -1e6)
    val  <- -sum(wts * (log(tau) + ll_h + ll_a))
    if (!is.finite(val)) return(list(val = 1e12, grad = rep(0, length(p))))

    dtau_dlam <- rep(0, nrow(df))
    dtau_dmu  <- rep(0, nrow(df))
    dtau_dlam[m00] <- -mu_[m00] * rho / tau[m00]
    dtau_dmu[m00]  <- -lam[m00] * rho / tau[m00]
    dtau_dmu[m10]  <-  rho / tau[m10]
    dtau_dlam[m01] <-  rho / tau[m01]

    rh_eff <- wts * (hg - lam + dtau_dlam * lam)
    ra_eff <- wts * (ag - mu_ + dtau_dmu  * mu_)

    dtau_drho <- rep(0, nrow(df))
    dtau_drho[m00] <- -lam[m00] * mu_[m00] / tau[m00]
    dtau_drho[m10] <-  mu_[m10] / tau[m10]
    dtau_drho[m01] <-  lam[m01] / tau[m01]
    dtau_drho[m11] <- -1 / tau[m11]
    grad_rho <- -sum(wts * dtau_drho)

    grad_att_raw <- -(scatter(rh_eff, home_idx) + scatter(ra_eff, away_idx))
    grad_def     <- -(scatter(ra_eff, home_idx) + scatter(rh_eff, away_idx))
    grad_mu0     <- -(sum(rh_eff) + sum(ra_eff))
    grad_gamma   <- -sum(rh_eff * is_home)

    grad <- c(grad_mu0, grad_att_raw[-1], grad_def, grad_rho, grad_gamma)
    list(val = val, grad = grad)
  }

  nll  <- function(p) dc_nll_and_grad(p)$val
  grad <- function(p) dc_nll_and_grad(p)$grad

  # Warm start
  sv  <- tapply(c(hg, ag), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  cv  <- tapply(c(ag, hg), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  sv[is.na(sv)] <- global_avg;  cv[is.na(cv)] <- global_avg
  init_att    <- log(pmax(sv / global_avg, 0.1))
  init_def    <- log(pmax(cv / global_avg, 0.1))
  init_att[1] <- 0
  p0 <- c(log(global_avg), init_att[-1], init_def, -0.05, 0.1)
  p0[!is.finite(p0)] <- 0

  lo <- c(-5, rep(-3, n-1), rep(-3, n), -1,  -1)
  hi <- c( 5, rep( 3, n-1), rep( 3, n),  0.5, 2)

  fit <- tryCatch(
    optim(p0, nll, gr = grad, method = "L-BFGS-B", lower = lo, upper = hi,
          control = list(maxit = 3000, factr = 1e7)),
    error = function(e) {
      cat("    ! Gradient optimiser failed, retrying without gradient\n")
      optim(p0, nll, method = "L-BFGS-B", lower = lo, upper = hi,
            control = list(maxit = 3000, factr = 1e6))
    }
  )

  if (fit$convergence != 0)
    cat(sprintf("    ! Did not fully converge (code %d) — results may be imprecise\n",
                fit$convergence))

  p     <- fit$par
  att   <- setNames(c(0, p[2:n]),   teams)
  def   <- setNames(p[(n+1):(2*n)], teams)
  rho   <- p[2*n+1]
  gamma <- p[2*n+2]

  message(sprintf("    low-score correction: ρ=%.3f", rho))

  list(type = "M3: Dixon-Coles", teams = teams, mu_0 = p[1],
       attack = att, defence = def, rho = rho, gamma = gamma,
       nll = fit$value, n_obs = nrow(df))
}

predict_match.m3 <- predict_match.poisson   # same prediction function, rho≠0 now


# ═════════════════════════════════════════════════════════════════════════════
# M4 — Dixon-Coles + ELO Prior (Bayesian shrinkage)
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: for teams with few matches (e.g. Pacific Island nations), the DC
# estimates are noisy. We can SHRINK each team's attack/defence toward a
# prior derived from their FIFA/ELO rating.
#
# Method: penalised log-likelihood. We add a regularisation term:
#
#   PLL = LL(data) − λ_reg · Σ_i (attack_i − prior_att_i)²
#
# where prior_att_i ∝ log(FIFA_points_i / mean_FIFA_points).
# λ_reg controls how hard we pull toward the prior (cross-validated).
#
# This is equivalent to a Gaussian prior on attack/defence parameters —
# i.e. a maximum a posteriori (MAP) estimate rather than MLE.

build_elo_prior <- function(teams, rankings, strength_weight = 0.3) {
  # Convert FIFA points → a reasonable attack prior on the log scale
  avg_pts <- mean(rankings$points)

  prior <- tibble(team = teams) |>
    left_join(rankings |> select(team, points), by = "team") |>
    mutate(
      points      = coalesce(points, avg_pts),
      # Log-ratio: how much better/worse than average on the log scale
      prior_att   = strength_weight * log(points / avg_pts),
      prior_def   = -prior_att * 0.5   # defence roughly mirrors attack
    )

  list(
    attack  = setNames(prior$prior_att, prior$team),
    defence = setNames(prior$prior_def, prior$team)
  )
}

fit_m4 <- function(results, rankings, lambda_reg = 0.5, min_matches = 5, ...) {

  counts <- table(c(results$home_team, results$away_team))
  keep   <- names(counts[counts >= min_matches])
  df     <- filter(results, home_team %in% keep, away_team %in% keep,
                   !is.na(home_goals), !is.na(away_goals),
                   !is.na(final_weight), is.finite(final_weight),
                   !is.na(neutral))

  teams <- sort(unique(c(df$home_team, df$away_team)))
  n     <- length(teams)

  prior <- build_elo_prior(teams, rankings)

  home_idx <- match(df$home_team, teams)
  away_idx <- match(df$away_team, teams)
  is_home  <- as.integer(!df$neutral)
  wts      <- df$final_weight
  hg       <- df$home_goals
  ag       <- df$away_goals
  global_avg <- mean(c(hg, ag))

  prior_att_v <- prior$attack[teams]
  prior_def_v <- prior$defence[teams]

  m00 <- hg == 0 & ag == 0
  m10 <- hg == 1 & ag == 0
  m01 <- hg == 0 & ag == 1
  m11 <- hg == 1 & ag == 1

  scatter <- function(v, idx) {
    out <- numeric(n)
    for (i in seq_along(v)) out[idx[i]] <- out[idx[i]] + v[i]
    out
  }

  m4_nll_and_grad <- function(p) {
    if (any(!is.finite(p))) return(list(val = 1e12, grad = rep(0, length(p))))

    mu_0  <- p[1]
    att   <- c(0, p[2:n])
    def   <- p[(n+1):(2*n)]
    rho   <- p[2*n+1]
    gamma <- p[2*n+2]

    log_lam <- pmin(pmax(mu_0 + att[home_idx] + def[away_idx] + gamma * is_home, -10), 10)
    log_mu_ <- pmin(pmax(mu_0 + att[away_idx] + def[home_idx], -10), 10)
    lam <- exp(log_lam);  mu_ <- exp(log_mu_)

    tau <- rep(1.0, nrow(df))
    tau[m00] <- 1 - lam[m00] * mu_[m00] * rho
    tau[m10] <- 1 + mu_[m10] * rho
    tau[m01] <- 1 + lam[m01] * rho
    tau[m11] <- 1 - rho
    tau <- pmax(tau, 1e-10)

    ll_h <- pmax(dpois(hg, lam, log = TRUE), -1e6)
    ll_a <- pmax(dpois(ag, mu_, log = TRUE), -1e6)
    ll   <- sum(wts * (log(tau) + ll_h + ll_a))
    pen  <- lambda_reg * (sum((att - prior_att_v)^2) + sum((def - prior_def_v)^2))
    val  <- -ll + pen
    if (!is.finite(val)) return(list(val = 1e12, grad = rep(0, length(p))))

    # tau gradients
    dtau_dlam <- rep(0, nrow(df)); dtau_dmu <- rep(0, nrow(df))
    dtau_dlam[m00] <- -mu_[m00] * rho / tau[m00]
    dtau_dmu[m00]  <- -lam[m00] * rho / tau[m00]
    dtau_dmu[m10]  <-  rho / tau[m10]
    dtau_dlam[m01] <-  rho / tau[m01]

    dtau_drho <- rep(0, nrow(df))
    dtau_drho[m00] <- -lam[m00] * mu_[m00] / tau[m00]
    dtau_drho[m10] <-  mu_[m10] / tau[m10]
    dtau_drho[m01] <-  lam[m01] / tau[m01]
    dtau_drho[m11] <- -1 / tau[m11]

    rh_eff <- wts * (hg - lam + dtau_dlam * lam)
    ra_eff <- wts * (ag - mu_ + dtau_dmu  * mu_)

    grad_att_raw <- -(scatter(rh_eff, home_idx) + scatter(ra_eff, away_idx)) +
                     2 * lambda_reg * (att - prior_att_v)
    grad_def     <- -(scatter(ra_eff, home_idx) + scatter(rh_eff, away_idx)) +
                     2 * lambda_reg * (def - prior_def_v)
    grad_mu0     <- -(sum(rh_eff) + sum(ra_eff))
    grad_rho     <- -sum(wts * dtau_drho)
    grad_gamma   <- -sum(rh_eff * is_home)

    list(val  = val,
         grad = c(grad_mu0, grad_att_raw[-1], grad_def, grad_rho, grad_gamma))
  }

  nll  <- function(p) m4_nll_and_grad(p)$val
  grad <- function(p) m4_nll_and_grad(p)$grad

  # Warm start
  sv  <- tapply(c(hg, ag), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  cv  <- tapply(c(ag, hg), c(df$home_team, df$away_team), mean, na.rm = TRUE)[teams]
  sv[is.na(sv)] <- global_avg;  cv[is.na(cv)] <- global_avg
  init_att <- 0.5 * log(pmax(sv / global_avg, 0.1)) + 0.5 * prior$attack[teams]
  init_def <- 0.5 * log(pmax(cv / global_avg, 0.1)) + 0.5 * prior$defence[teams]
  init_att[is.na(init_att)] <- 0;  init_def[is.na(init_def)] <- 0
  init_att[1] <- 0

  p0 <- c(log(global_avg), init_att[-1], init_def, -0.05, 0.1)
  p0[!is.finite(p0)] <- 0

  lo <- c(-5, rep(-3, n-1), rep(-3, n), -1,  -1)
  hi <- c( 5, rep( 3, n-1), rep( 3, n),  0.5, 2)

  fit <- tryCatch(
    optim(p0, nll, gr = grad, method = "L-BFGS-B", lower = lo, upper = hi,
          control = list(maxit = 3000, factr = 1e7)),
    error = function(e) {
      cat("    ! Gradient optimiser failed, retrying without gradient\n")
      optim(p0, nll, method = "L-BFGS-B", lower = lo, upper = hi,
            control = list(maxit = 3000, factr = 1e6))
    }
  )

  if (fit$convergence != 0)
    cat(sprintf("    ! Did not fully converge (code %d) — results may be imprecise\n",
                fit$convergence))

  p     <- fit$par
  att   <- setNames(c(0, p[2:n]),   teams)
  def   <- setNames(p[(n+1):(2*n)], teams)

  message(sprintf("    low-score correction: ρ=%.3f  ELO shrinkage: λ=%.2f",
                  p[2*n+1], lambda_reg))

  list(type = "M4: DC + ELO prior", teams = teams, mu_0 = p[1],
       attack = att, defence = def, rho = p[2*n+1], gamma = p[2*n+2],
       lambda_reg = lambda_reg, nll = fit$value, n_obs = nrow(df))
}

predict_match.m4 <- predict_match.poisson   # same prediction function



# ═════════════════════════════════════════════════════════════════════════════
# M4b — Hierarchical Confederation Pooling
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: the principled answer to "what do we do about thin teams?"
# Instead of inventing synthetic match rows, we model each team's parameters
# as drawn from a confederation-level distribution:
#
#   attack_i  ~ Normal(μ_att[conf(i)],  σ²[conf(i)])
#   defence_i ~ Normal(μ_def[conf(i)],  σ²[conf(i)])
#
# Implementation: single-pass penalised MLE — same cost as M4, no EM loop.
#   • Confederation means and precisions are pre-computed from FIFA points spread.
#   • UEFA has wide spread → weak prior. OFC is homogeneous → strong prior.
#   • Teams with many matches: data dominates the penalty → estimate stays close to MLE.
#   • Teams with few matches: penalty dominates → estimate shrinks to conf mean.
#   • min_matches = 1: thin teams ARE included (unlike M2/M3/M4 which drop them).

fit_m4b <- function(results, rankings, min_matches = 1, ...) {

  counts <- table(c(results$home_team, results$away_team))
  keep   <- names(counts[counts >= min_matches])
  df     <- filter(results, home_team %in% keep, away_team %in% keep,
                   !is.na(home_goals), !is.na(away_goals),
                   !is.na(final_weight), is.finite(final_weight))

  teams <- sort(unique(c(df$home_team, df$away_team)))
  n     <- length(teams)

  # ── Confederation assignment ────────────────────────────────────────────
  team_conf <- rankings$confederation[match(teams, rankings$team)]
  team_conf[is.na(team_conf)] <- "Unknown"
  confs     <- sort(unique(team_conf))

  # ── Confederation priors from FIFA points spread ─────────────────────
  # Within each confederation: mean and SD of FIFA points → attack prior.
  # Wide spread (e.g. UEFA) → low precision (weak shrinkage).
  # Tight spread (e.g. OFC)  → high precision (strong shrinkage).
  avg_pts <- mean(rankings$points)
  sw      <- 0.3   # same strength_weight as build_elo_prior()

  conf_stats <- rankings |>
    mutate(prior_att = sw * log(points / avg_pts),
           prior_def = -prior_att * 0.5) |>
    group_by(confederation) |>
    summarise(mu_att = mean(prior_att),
              mu_def = mean(prior_def),
              prec   = pmin(pmax(1 / pmax(var(prior_att), 0.01), 0.5), 10),
              .groups = "drop") |>
    bind_rows(tibble(confederation = "Unknown",
                     mu_att = 0, mu_def = 0, prec = 1.0))

  # Vectors aligned to teams vector
  conf_mu_att_v <- conf_stats$mu_att[match(team_conf, conf_stats$confederation)]
  conf_mu_def_v <- conf_stats$mu_def[match(team_conf, conf_stats$confederation)]
  conf_prec_v   <- conf_stats$prec[  match(team_conf, conf_stats$confederation)]
  conf_mu_att_v[is.na(conf_mu_att_v)] <- 0
  conf_mu_def_v[is.na(conf_mu_def_v)] <- 0
  conf_prec_v[is.na(conf_prec_v)]     <- 1.0

  # ── Pre-index ─────────────────────────────────────────────────────────
  home_idx   <- match(df$home_team, teams)
  away_idx   <- match(df$away_team, teams)
  is_home    <- as.integer(!df$neutral)
  wts        <- df$final_weight
  hg         <- df$home_goals
  ag         <- df$away_goals
  global_avg <- mean(c(hg, ag))

  # Boolean masks for the four DC-corrected scorelines (computed once)
  m00 <- hg == 0 & ag == 0
  m10 <- hg == 1 & ag == 0
  m01 <- hg == 0 & ag == 1
  m11 <- hg == 1 & ag == 1

  scatter <- function(v, idx) {
    out <- numeric(n)
    for (i in seq_along(v)) out[idx[i]] <- out[idx[i]] + v[i]
    out
  }

  # ── Penalised NLL + analytical gradient — defined once, outside any loop ──
  nll_hier <- function(p) {
    if (any(!is.finite(p))) return(list(val = 1e12, grad = rep(0, length(p))))
    mu_0  <- p[1]
    att   <- c(0, p[2:n])
    def   <- p[(n+1):(2*n)]
    rho   <- p[2*n+1]
    gamma <- p[2*n+2]

    log_lam <- pmin(pmax(mu_0 + att[home_idx] + def[away_idx] + gamma * is_home, -10), 10)
    log_mu_ <- pmin(pmax(mu_0 + att[away_idx] + def[home_idx], -10), 10)
    lam <- exp(log_lam);  mu_ <- exp(log_mu_)

    tau <- rep(1.0, nrow(df))
    tau[m00] <- 1 - lam[m00] * mu_[m00] * rho
    tau[m10] <- 1 + mu_[m10] * rho
    tau[m01] <- 1 + lam[m01] * rho
    tau[m11] <- 1 - rho
    tau <- pmax(tau, 1e-10)

    ll_h <- pmax(dpois(hg, lam, log = TRUE), -1e6)
    ll_a <- pmax(dpois(ag, mu_, log = TRUE), -1e6)
    ll   <- sum(wts * (log(tau) + ll_h + ll_a))
    pen  <- sum(conf_prec_v * (att - conf_mu_att_v)^2) +
            sum(conf_prec_v * (def - conf_mu_def_v)^2)
    val  <- -ll + pen
    if (!is.finite(val)) return(list(val = 1e12, grad = rep(0, length(p))))

    dtau_dlam <- rep(0, nrow(df)); dtau_dmu <- rep(0, nrow(df))
    dtau_dlam[m00] <- -mu_[m00] * rho / tau[m00]
    dtau_dmu[m00]  <- -lam[m00] * rho / tau[m00]
    dtau_dmu[m10]  <-  rho / tau[m10]
    dtau_dlam[m01] <-  rho / tau[m01]

    dtau_drho <- rep(0, nrow(df))
    dtau_drho[m00] <- -lam[m00] * mu_[m00] / tau[m00]
    dtau_drho[m10] <-  mu_[m10] / tau[m10]
    dtau_drho[m01] <-  lam[m01] / tau[m01]
    dtau_drho[m11] <- -1 / tau[m11]

    rh_eff <- wts * (hg - lam + dtau_dlam * lam)
    ra_eff <- wts * (ag - mu_ + dtau_dmu  * mu_)

    grad_att_raw <- -(scatter(rh_eff, home_idx) + scatter(ra_eff, away_idx)) +
                     2 * conf_prec_v * (att - conf_mu_att_v)
    grad_def     <- -(scatter(ra_eff, home_idx) + scatter(rh_eff, away_idx)) +
                     2 * conf_prec_v * (def - conf_mu_def_v)
    grad_mu0     <- -(sum(rh_eff) + sum(ra_eff))
    grad_rho     <- -sum(wts * dtau_drho)
    grad_gamma   <- -sum(rh_eff * is_home)

    list(val  = val,
         grad = c(grad_mu0, grad_att_raw[-1], grad_def, grad_rho, grad_gamma))
  }

  # ── Warm start ─────────────────────────────────────────────────────────
  scored_v   <- tapply(c(hg, ag), c(df$home_team, df$away_team),
                       mean, na.rm = TRUE)[teams]
  scored_v[is.na(scored_v)] <- global_avg
  conceded_v <- tapply(c(ag, hg), c(df$home_team, df$away_team),
                       mean, na.rm = TRUE)[teams]
  conceded_v[is.na(conceded_v)] <- global_avg

  init_att <- 0.5 * log(pmax(scored_v   / global_avg, 0.1)) + 0.5 * conf_mu_att_v
  init_def <- 0.5 * log(pmax(conceded_v / global_avg, 0.1)) + 0.5 * conf_mu_def_v
  init_att[!is.finite(init_att)] <- 0
  init_def[!is.finite(init_def)] <- 0
  init_att[1] <- 0

  p0 <- c(log(global_avg), init_att[-1], init_def, -0.05, 0.1)
  p0[!is.finite(p0)] <- 0

  lo <- c(-5, rep(-3, n-1), rep(-3, n), -1,  -1)
  hi <- c( 5, rep( 3, n-1), rep( 3, n),  0.5, 2)

  nll  <- function(p) nll_hier(p)$val
  grad <- function(p) nll_hier(p)$grad

  fit <- tryCatch(
    optim(p0, nll, gr = grad, method = "L-BFGS-B", lower = lo, upper = hi,
          control = list(maxit = 3000, factr = 1e7)),
    error = function(e) {
      cat("    ! Gradient optimiser failed, retrying without gradient\n")
      optim(p0, nll, method = "L-BFGS-B", lower = lo, upper = hi,
            control = list(maxit = 3000, factr = 1e6))
    }
  )

  if (fit$convergence != 0)
    cat(sprintf("    ! Did not fully converge (code %d) — results may be imprecise\n",
                fit$convergence))

  p     <- fit$par
  mu_0  <- p[1]
  att   <- setNames(c(0, p[2:n]),   teams)
  def   <- setNames(p[(n+1):(2*n)], teams)
  rho   <- p[2*n+1]
  gamma <- p[2*n+2]

  message(sprintf("    pooling across %d confederations  low-score: ρ=%.3f",
                  length(confs), rho))

  conf_fallback <- conf_stats |> select(confederation, mean_att = mu_att, mean_def = mu_def)

  list(type          = "M4b: Hierarchical",
       teams         = teams,
       mu_0          = mu_0,
       attack        = att,
       defence       = def,
       rho           = rho,
       gamma         = gamma,
       conf_fallback = conf_fallback,
       conf_map      = tibble(team = teams, confederation = team_conf),
       rankings      = rankings,
       nll           = fit$value,
       n_obs         = nrow(df))
}

# Prediction for M4b — same Poisson score matrix, confederation fallback
# for teams not in training data
predict_match.m4b <- function(model, home_team, away_team, neutral = FALSE) {
  get_att <- function(t) {
    if (t %in% names(model$attack)) return(model$attack[[t]])
    conf <- model$conf_map$confederation[model$conf_map$team == t]
    if (length(conf) == 0) return(mean(model$attack))
    fb <- model$conf_fallback$mean_att[model$conf_fallback$confederation == conf[1]]
    if (length(fb) == 0) mean(model$attack) else fb[1]
  }
  get_def <- function(t) {
    if (t %in% names(model$defence)) return(model$defence[[t]])
    conf <- model$conf_map$confederation[model$conf_map$team == t]
    if (length(conf) == 0) return(mean(model$defence))
    fb <- model$conf_fallback$mean_def[model$conf_fallback$confederation == conf[1]]
    if (length(fb) == 0) mean(model$defence) else fb[1]
  }

  g      <- if (neutral) 0 else model$gamma
  lambda <- exp(model$mu_0 + get_att(home_team) + get_def(away_team) + g)
  mu_    <- exp(model$mu_0 + get_att(away_team) + get_def(home_team))

  i   <- 0:10; j <- 0:10
  mat <- outer(dpois(i, lambda), dpois(j, mu_))
  rho <- model$rho
  if (rho != 0) {
    mat[1,1] <- mat[1,1] * (1 - lambda * mu_ * rho)
    mat[2,1] <- mat[2,1] * (1 + mu_    * rho)
    mat[1,2] <- mat[1,2] * (1 + lambda * rho)
    mat[2,2] <- mat[2,2] * (1 - rho)
    mat <- pmax(mat, 0); mat <- mat / sum(mat)
  }
  best <- which(mat == max(mat), arr.ind = TRUE)[1, ]
  tibble(home_team = home_team, away_team = away_team,
         p_home    = sum(mat[row(mat) > col(mat)]),
         p_draw    = sum(diag(mat)),
         p_away    = sum(mat[row(mat) < col(mat)]),
         xg_home   = lambda,
         xg_away   = mu_,
         ml_score  = sprintf("%d-%d", best[1] - 1L, best[2] - 1L))
}


# ═════════════════════════════════════════════════════════════════════════════
# M5 — Ensemble: Dixon-Coles + Gradient Boosted Machine (stacking)
# ═════════════════════════════════════════════════════════════════════════════
# Key idea: M4 is good but it can only express the structure of a Poisson model.
# A GBM can learn patterns the Poisson model misses — for example:
#   • Teams in great recent form outperform their historical averages
#   • Well-rested teams outperform tired ones
#   • Some ranking gaps matter more than others in practice
#
# Stacking approach:
#   Stage 1: Use M4 to generate p_home, p_draw, p_away for every match
#   Stage 2: Feed those probabilities + extra features into a GBM
#            The GBM learns WHEN the Poisson model is systematically wrong
#
# Features added on top of M4 probabilities:
#   • ranking_diff      — FIFA points gap between teams
#   • h_scored_10       — average goals scored in last 10 matches (home team)
#   • h_conceded_10     — average goals conceded in last 10 matches
#   • a_scored_10       — same for away team
#   • a_conceded_10
#   • days_since_h/a    — days since last match (rest/fatigue proxy)
#   • is_neutral        — neutral venue flag
#
# install.packages(c("gbm", "zoo"))

fit_m5 <- function(results, rankings, m4_model = NULL,
                   min_matches = 5, n_trees = 300, ...) {

  if (!requireNamespace("gbm", quietly = TRUE))
    stop("Package 'gbm' required for M5. Install with: install.packages('gbm')")
  if (!requireNamespace("zoo", quietly = TRUE))
    stop("Package 'zoo' required for M5. Install with: install.packages('zoo')")
  library(gbm); library(zoo)

  # Fit base M4 if not provided
  if (is.null(m4_model)) {
    message("  Fitting base M4 for M5 ensemble …")
    m4_model <- fit_m4(results, rankings, min_matches = min_matches)
  }

  message("  Building GBM features for M5 …")

  # ── Rolling form features ─────────────────────────────────────────────────
  # For each match, compute each team's average goals scored/conceded in the
  # 10 matches BEFORE this one. This is strictly pre-match data — no leakage.
  all_matches <- bind_rows(
    results |> transmute(date, team = home_team,
                          goals_scored   = home_goals,
                          goals_conceded = away_goals),
    results |> transmute(date, team = away_team,
                          goals_scored   = away_goals,
                          goals_conceded = home_goals)
  ) |> arrange(team, date)

  form <- all_matches |>
    group_by(team) |>
    mutate(
      avg_scored_10   = lag(zoo::rollmeanr(goals_scored,   k = 10, fill = NA)),
      avg_conceded_10 = lag(zoo::rollmeanr(goals_conceded, k = 10, fill = NA)),
      last_match_date = lag(date)
    ) |>
    ungroup() |>
    filter(!is.na(avg_scored_10)) |>
    select(team, date, avg_scored_10, avg_conceded_10, last_match_date)

  global_scored   <- mean(c(results$home_goals, results$away_goals), na.rm = TRUE)
  global_conceded <- global_scored

  # ── Get M4 predictions for every match in training data ───────────────────
  message("  Computing M4 predictions for all training matches …")
  m4_preds <- results |>
    filter(!is.na(home_goals), !is.na(away_goals)) |>
    rowwise() |>
    mutate(
      pred   = list(predict_match(m4_model, home_team, away_team, neutral)),
      p_home_m4 = pred$p_home,
      p_draw_m4 = pred$p_draw,
      p_away_m4 = pred$p_away
    ) |>
    ungroup() |>
    select(-pred)

  # ── Join features ─────────────────────────────────────────────────────────
  rk <- rankings |> select(team, points)
  avg_pts <- mean(rk$points)

  feat_df <- m4_preds |>
    left_join(rk, by = c("home_team" = "team")) |> rename(pts_h = points) |>
    left_join(rk, by = c("away_team" = "team")) |> rename(pts_a = points) |>
    left_join(form |> rename(home_team = team),
              by = c("home_team", "date")) |>
    rename(h_scored_10 = avg_scored_10, h_conceded_10 = avg_conceded_10,
           h_last_date = last_match_date) |>
    left_join(form |> rename(away_team = team),
              by = c("away_team", "date")) |>
    rename(a_scored_10 = avg_scored_10, a_conceded_10 = avg_conceded_10,
           a_last_date = last_match_date) |>
    mutate(
      ranking_diff  = coalesce(pts_h, avg_pts) - coalesce(pts_a, avg_pts),
      days_since_h  = coalesce(as.numeric(date - h_last_date), 30),
      days_since_a  = coalesce(as.numeric(date - a_last_date), 30),
      h_scored_10   = coalesce(h_scored_10,   global_scored),
      h_conceded_10 = coalesce(h_conceded_10, global_conceded),
      a_scored_10   = coalesce(a_scored_10,   global_scored),
      a_conceded_10 = coalesce(a_conceded_10, global_conceded),
      is_neutral    = as.integer(neutral),
      # GBM outcome: 1=home win, 2=draw, 3=away win
      outcome_num   = case_when(
        home_goals > away_goals ~ 1L,
        home_goals == away_goals ~ 2L,
        TRUE ~ 3L
      )
    )

  gbm_features <- c("p_home_m4","p_draw_m4","p_away_m4",
                     "ranking_diff",
                     "h_scored_10","h_conceded_10",
                     "a_scored_10","a_conceded_10",
                     "days_since_h","days_since_a",
                     "is_neutral")

  train_df <- feat_df |>
    select(all_of(c(gbm_features, "outcome_num", "final_weight"))) |>
    drop_na()

  message(sprintf("  Fitting GBM on %d matches …", nrow(train_df)))

  gbm_fit <- gbm::gbm(
    outcome_num ~ p_home_m4 + p_draw_m4 + p_away_m4 +
      ranking_diff + h_scored_10 + h_conceded_10 +
      a_scored_10  + a_conceded_10 +
      days_since_h + days_since_a + is_neutral,
    data             = train_df,
    distribution     = "multinomial",
    n.trees          = n_trees,
    shrinkage        = 0.05,
    interaction.depth = 3,
    bag.fraction     = 0.6,
    weights          = train_df$final_weight,
    verbose          = FALSE
  )

  best_trees <- gbm::gbm.perf(gbm_fit, method = "OOB", plot.it = FALSE)
  message(sprintf("  ✓ GBM fitted — optimal trees: %d", best_trees))

  list(
    type        = "M5: Ensemble (DC+GBM)",
    m4_model    = m4_model,
    gbm_fit     = gbm_fit,
    best_trees  = best_trees,
    rankings    = rankings,
    results_ref = results,
    global_scored   = global_scored,
    global_conceded = global_conceded,
    # Expose attack/defence/rho/gamma from M4 so Shiny can use them
    attack   = m4_model$attack,
    defence  = m4_model$defence,
    rho      = m4_model$rho,
    gamma    = m4_model$gamma,
    mu_0     = m4_model$mu_0,
    teams    = m4_model$teams,
    n_obs    = m4_model$n_obs
  )
}

predict_match.m5 <- function(model, home_team, away_team, neutral = FALSE) {
  library(gbm)

  # Get M4 base probabilities
  m4_pred <- predict_match(model$m4_model, home_team, away_team, neutral)

  # Recent form from stored results
  get_form <- function(team) {
    last10 <- model$results_ref |>
      filter(home_team == team | away_team == team) |>
      arrange(desc(date)) |>
      head(10) |>
      mutate(
        gs = if_else(home_team == team, home_goals, away_goals),
        gc = if_else(home_team == team, away_goals, home_goals)
      )
    list(
      avg_scored   = if (nrow(last10) == 0) model$global_scored   else mean(last10$gs, na.rm=TRUE),
      avg_conceded = if (nrow(last10) == 0) model$global_conceded else mean(last10$gc, na.rm=TRUE),
      days_since   = if (nrow(last10) == 0) 30 else
        as.numeric(Sys.Date() - max(last10$date))
    )
  }

  hf <- get_form(home_team)
  af <- get_form(away_team)

  rk      <- model$rankings
  get_pts <- function(t) {
    p <- rk$points[rk$team == t]
    if (length(p) == 0) mean(rk$points) else p[1]
  }

  nd <- data.frame(
    p_home_m4     = m4_pred$p_home,
    p_draw_m4     = m4_pred$p_draw,
    p_away_m4     = m4_pred$p_away,
    ranking_diff  = get_pts(home_team) - get_pts(away_team),
    h_scored_10   = hf$avg_scored,
    h_conceded_10 = hf$avg_conceded,
    a_scored_10   = af$avg_scored,
    a_conceded_10 = af$avg_conceded,
    days_since_h  = hf$days_since,
    days_since_a  = af$days_since,
    is_neutral    = as.integer(neutral)
  )

  # GBM multinomial returns array [obs, class, trees]
  raw   <- predict(model$gbm_fit, nd, n.trees = model$best_trees, type = "response")
  probs <- raw[1, , 1]
  probs <- pmax(probs, 0)
  probs <- probs / sum(probs)

  # Carry through xg and scoreline from M4 base so Shiny displays them
  tibble(
    home_team = home_team,
    away_team = away_team,
    p_home    = probs[1],
    p_draw    = probs[2],
    p_away    = probs[3],
    xg_home   = m4_pred$xg_home,
    xg_away   = m4_pred$xg_away,
    ml_score  = m4_pred$ml_score
  )
}


predict_match <- function(model, home_team, away_team, neutral = FALSE) {
  prefix <- substr(model$type, 1, 2)
  switch(
    prefix,
    M0 = predict_match.m0(model,  home_team, away_team, neutral),
    M1 = predict_match.m1(model,  home_team, away_team, neutral),
    M2 = predict_match.m2(model,  home_team, away_team, neutral),
    M3 = predict_match.m3(model,  home_team, away_team, neutral),
    M4 = {
      if (grepl("Hierarchical", model$type))
        predict_match.m4b(model, home_team, away_team, neutral)
      else
        predict_match.m4(model,  home_team, away_team, neutral)
    },
    M5 = predict_match.m5(model,  home_team, away_team, neutral),
    stop("Unknown model type: ", model$type)
  )
}


# ═════════════════════════════════════════════════════════════════════════════
# Fit all models at once
# ═════════════════════════════════════════════════════════════════════════════
fit_all_models <- function(results, rankings, include_gbm = FALSE,
                           include_hierarchical = TRUE) {

  # Fit one model, print a one-line description before starting and timing after
  .t <- function(label, what_it_does, expr) {
    cat(sprintf("\n  %s\n  %s\n  fitting...", label, what_it_does))
    t0 <- proc.time()["elapsed"]
    m  <- force(expr)
    dt <- proc.time()["elapsed"] - t0
    cat(sprintf(" done (%ds)\n", round(dt)))
    m
  }

  cat("\n")
  cat("  ══════════════════════════════════════════════════════\n")
  cat("   Fitting model ladder — each model adds one new idea\n")
  cat("  ══════════════════════════════════════════════════════\n")

  m0 <- .t(
    "M0  Baseline — equal probability",
    "     Every match: 33% home win, 33% draw, 33% away win.\n  No data used. This is the floor — every other model must beat this.",
    fit_m0(results)
  )

  m1 <- .t(
    "M1  FIFA ranking difference",
    "     Uses the points gap between teams as a signal.\n  Fit via multinomial logistic regression. First model to actually use data.",
    fit_m1(results, rankings)
  )

  m2 <- .t(
    "M2  Independent Poisson  (Maher 1982)",
    "     Models goals scored as Poisson counts.\n  Each team gets an attack strength and defence strength.\n  'Independent' means home and away goals are treated as unrelated.",
    fit_m2(results)
  )

  m3 <- .t(
    "M3  Dixon-Coles  (1997)",
    "     Fixes a known flaw in M2: 0-0 and 1-1 draws happen more than\n  Poisson predicts. Adds a correction factor (rho) for those four scorelines.\n  Also applies time decay so recent matches count more.",
    fit_m3(results)
  )

  m4 <- .t(
    "M4  Dixon-Coles + ELO prior",
    "     Same as M3 but shrinks estimates for teams with little data\n  toward what their FIFA ranking implies. A team with 5 matches gets\n  pulled toward its 'expected' strength. A team with 200 matches stays\n  close to what the data says.",
    fit_m4(results, rankings)
  )

  models <- list(M0 = m0, M1 = m1, M2 = m2, M3 = m3, M4 = m4)

  if (include_hierarchical) {
    models$M4b <- .t(
      "M4b  Hierarchical confederation pooling",
      "     Like M4 but instead of a global ELO prior, each team is shrunk\n  toward its own confederation's average. A weak UEFA team is judged\n  against other UEFA teams, not against Pacific Island nations.\n  Also includes teams with just 1 match (M2/M3/M4 need at least 5).",
      fit_m4b(results, rankings)
    )
  }

  if (include_gbm) {
    models$M5 <- .t(
      "M5  Ensemble — Dixon-Coles + gradient boosted machine",
      "     Uses M4's probabilities as inputs to a GBM that learns when\n  the Poisson model is systematically wrong. Adds recent form,\n  rest days, and ranking gap as extra features.",
      fit_m5(results, rankings, m4_model = m4)
    )
  }

  # ── What the fitted parameters mean ───────────────────────────────────────
  cat("\n")
  cat("  ══════════════════════════════════════════════════════\n")
  cat("   What the models learned\n")
  cat("  ══════════════════════════════════════════════════════\n\n")
  cat("  rho: low-score correction. Negative = 0-0 and 1-1 draws\n")
  cat("  are more common than pure Poisson predicts.\n")
  cat("  Expected range: -0.10 to 0.00. More negative = bigger correction.\n\n")

  cat(sprintf("  %-6s  %-8s  %-9s  %-8s\n",
              "Model", "Teams", "Matches", "rho"))
  cat("  ", strrep("─", 38), "\n", sep = "")

  fmt_row <- function(m) {
    rho <- if (!is.null(m$rho) && m$rho != 0) sprintf("%.3f", m$rho) else "n/a"
    n_t <- if (!is.null(m$teams)) length(m$teams) else 0
    n_m <- if (!is.null(m$n_obs)) m$n_obs         else 0
    cat(sprintf("  %-6s  %6d    %7d    %6s\n",
                substr(m$type, 1, 3), n_t, n_m, rho))
  }

  for (m in models) fmt_row(m)
  cat("\n")

  invisible(models)
}
