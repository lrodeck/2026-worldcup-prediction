# 2026 World Cup Prediction Model — Learning Guide
### A Model Ladder from Equal Probability to GBM Ensemble

---

## The Big Idea

Each model in this project teaches one new statistical concept.
They all share the same interface, backtester, and simulator —
so you can directly measure what each idea buys you.

```
M0  Equal probability      →  the floor. 33.3% everything.
M1  Ranking difference     →  add information: who is stronger?
M2  Poisson (Maher)        →  model the data-generating process (goals)
M3  Dixon-Coles            →  fix a known flaw in M2 (low-score bias)
M4  DC + ELO prior         →  shrink noisy estimates toward a sensible prior
M5  Ensemble (DC + GBM)    →  let a learner find what the Poisson model misses
```

---

## Model-by-Model Statistics

### M0 — Equal Probability
No parameters. Every outcome (H/D/A) gets 1/3.  
**Why useful?** It's the RPS baseline (0.222). Every other model is judged by how much it beats this.

---

### M1 — FIFA Ranking Difference
**Model:**
```
P(outcome) = softmax(β₀ + β₁·Δpoints + β₂·home_adv)
```
Fit via **multinomial logistic regression** (3-class softmax).

**What it learns:** the average win probability as a function of how much stronger one team is on paper.  
**What it misses:** it has no memory of HOW goals are scored — just a ranking number.

---

### M2 — Independent Poisson (Maher 1982)
**Model:**
```
Home goals ~ Poisson(λ)    λ = exp(μ + attackH + defenceA + γ)
Away goals ~ Poisson(μ)    μ = exp(μ + attackA + defenceH)
```

**Why Poisson?** Goals are rare, non-negative, discrete events — exactly the setting Poisson was designed for.  
**Parameters** estimated by maximum likelihood (BFGS optimiser).  
**Home advantage** γ: on average teams score ~15% more goals at home (γ ≈ 0.1–0.2 on log scale).  
**Identifiability fix:** we fix `attack[1] = 0` so there's a unique solution.

**What it misses:** Poisson assumes independence between home and away goals. In real football, a 0-0 game is more common than independence predicts.

---

### M3 — Dixon-Coles (1997)
**Paper:** Dixon & Coles, *Applied Statistics*, 1997.

Dixon-Coles keep the Poisson structure but add a **low-score correction factor τ**:

```
P(X=x, Y=y) ∝ τ(x,y,λ,μ,ρ) · Poisson(x;λ) · Poisson(y;μ)

τ(0,0) = 1 − λμρ        ← 0-0 draws: over-represented
τ(1,0) = 1 + μρ         ← 1-0: over-represented
τ(0,1) = 1 + λρ         ← 0-1: over-represented
τ(1,1) = 1 − ρ          ← 1-1 draws: over-represented
τ(x,y) = 1   for x+y≥3  ← higher scores: Poisson is fine
```

`ρ` is a new parameter (usually negative, around −0.05 to −0.10).  
**Time decay:** older matches contribute exponentially less (half-life = 3 years).  
**Tournament weights:** World Cup matches count 3×, friendlies 1×.

---

### M4 — Dixon-Coles + ELO Prior (MAP estimate)
**Statistical idea: Bayesian regularisation.**

For teams with few matches (e.g. Honduras, Cuba), the MLE attack/defence estimates are noisy. We add a **penalty term** that pulls estimates toward an ELO-derived prior:

```
PLL(θ) = LL(data | θ) − λ_reg · Σᵢ (attackᵢ − prior_attᵢ)²
```

This is equivalent to placing a **Gaussian prior** on each team's parameters:
```
attackᵢ ~ Normal(prior_attᵢ, 1/√λ_reg)
```

The prior is derived from FIFA ranking points:
```
prior_att_i = κ · log(FIFA_points_i / mean_FIFA_points)
```

**Effect:** teams with lots of data → estimates stay close to MLE.  
Teams with few matches → estimates shrink toward their FIFA-implied strength.  
λ_reg controls the strength of shrinkage (cross-validate this in production).

---

### M5 — Ensemble (Dixon-Coles + GBM)
**Statistical idea: stacking / meta-learning.**

Two-stage approach:
1. **Stage 1:** Fit M4 → produces p_home, p_draw, p_away for every match
2. **Stage 2:** Train a **Gradient Boosted Machine** to predict actual outcomes from:
   - M4 probabilities (p_home, p_draw, p_away)
   - FIFA ranking difference
   - Recent form (avg goals scored/conceded over last 10 matches)
   - Days since last match (fatigue proxy)
   - Neutral venue flag

**Why GBM?** It automatically discovers non-linear interactions the Poisson model can't capture. For example: "when a strong team is also in good recent form AND rested, M4 *under-estimates* their win probability by X%."

**Overfitting risk:** the GBM is trained and tested on the same dataset unless we use walk-forward validation carefully. This is why `03_backtest.R` always fits M5 only on pre-tournament data.

---

## Evaluation Metrics

### Ranked Probability Score (RPS) ← primary metric
```
RPS = (1/2) · Σₖ (Fₖ − Eₖ)²
```
where F = cumulative predicted probabilities, E = cumulative actual.

RPS rewards **ordered** confidence: if the match ends in a draw, a model that said 40%/40%/20% is penalised less than one that said 5%/5%/90%.  
**Baseline:** uniform model → RPS = 0.222. Lower is better.

### Log-Loss
```
LL = −log(p_assigned_to_correct_outcome)
```
Severely penalises confident wrong predictions. A model that says 99% and is wrong gets log-loss ≈ 4.6.

### Brier Score
Mean squared error of the probability vector. Similar to RPS but doesn't account for ordering.

### Accuracy
Did the mode of the distribution match the actual outcome?  
Less informative than RPS for probabilistic models — a model can have high accuracy but be poorly calibrated.

---

## Walk-Forward Backtesting

```
2022 WC test    ←  train on 1994–May 2022
2018 WC test    ←  train on 1994–May 2018
2014 WC test    ←  train on 1994–May 2014
...
```

No lookahead. The model predicting the 2014 WC has never seen a 2014 match.  
This is the gold standard for sports prediction model validation.

---

## 2026 Format Details

- **48 teams**, 12 groups of 4
- **Top 2** from each group + **8 best 3rd-place teams** = 32 advance
- 3rd-place ranking: points → GD → GF → drawing of lots
- **Round of 32** bracket follows official FIFA structure (published December 2024)
- Draws in knockout stage → extra time → penalties (modelled as 50/50 ± small edge)

---

## Files

| File | Purpose |
|------|---------|
| `00_run_all.R`  | Master runner — start here |
| `01_data.R`     | Data loading and preprocessing |
| `02_models.R`   | All 6 models (M0–M5) |
| `03_backtest.R` | Walk-forward validation framework |
| `04_simulate.R` | Monte Carlo tournament simulator |

---

## Quickstart

```r
# Install once
install.packages(c("tidyverse", "lubridate", "nnet", "gbm", "zoo", "scales"))

# Run full pipeline
source("00_run_all.R")

# Or explore interactively:
source("01_data.R")
source("02_models.R")
data   <- load_all()
models <- fit_all_models(data$results, data$rankings)

# Predict a single match
predict_match(models$M3, "Argentina", "France", neutral = TRUE)
predict_match(models$M4, "Brazil",    "Germany", neutral = TRUE)
```

---

## Next Steps

- **Tune λ_reg** in M4 via cross-validation (try `lambda_reg = 0.1, 0.5, 1, 2`)
- **Add squad strength** from Transfermarkt (injuries / key player absences)
- **Venue effects** — some WC host cities favour particular styles
- **Psychological features** — penalty shootout history, tournament experience
- **Bayesian full posterior** — replace point estimates with MCMC (Stan/brms)

---

## References

1. Dixon, M.J. & Coles, S.G. (1997). *Modelling Association Football Scores.* Applied Statistics.  
2. Maher, M.J. (1982). *Modelling Association Football Scores.* Statistica Neerlandica.  
3. Groll et al. (2019). *A hybrid random forest to predict soccer matches.* J. Quant. Analysis in Sports.  
4. Rue & Salvesen (2000). *Prediction and retrospective analysis of soccer matches.* The Statistician.
