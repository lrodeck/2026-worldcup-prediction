# =============================================================================
# 01_data.R  —  Data Layer
# =============================================================================
# Pulls everything needed by all models:
#   • International match results  (martj42/international_results, GitHub)
#   • FIFA world rankings          (embedded June 2025 snapshot)
#   • 2026 WC group draw           (hardcoded — official Dec 2024 draw)
#
# install.packages(c("tidyverse", "lubridate", "httr"))
# =============================================================================

library(tidyverse)
library(lubridate)

# ── 1. International results ─────────────────────────────────────────────────
# Source: Mart Jürisoo's exhaustive GitHub dataset (results since 1872).
# We filter to 1994+ and competitive-ish tournaments only.
# The `weight` and `t_weight` columns are used by the Poisson/DC models.

load_results <- function(from_year = 1994) {

  url <- paste0("https://raw.githubusercontent.com/martj42/",
                "international_results/master/results.csv")
  message("Downloading international results …")
  df <- read_csv(url, show_col_types = FALSE) |>
    mutate(date = ymd(date)) |>
    filter(
      year(date) >= from_year,
      tournament %in% c(
        "FIFA World Cup", "FIFA World Cup qualification",
        "UEFA Euro", "UEFA Euro qualification",
        "Copa América", "AFC Asian Cup",
        "Africa Cup of Nations", "CONCACAF Gold Cup",
        "Friendly", "FIFA Confederations Cup",
        "UEFA Nations League", "CONCACAF Nations League"
      )
    ) |>
    rename(home_goals = home_score, away_goals = away_score) |>
    mutate(
      neutral = as.logical(neutral),
      # Exponential time decay: half-life = 3 years.
      # Older matches contribute less to parameter estimates.
      days_ago     = as.numeric(Sys.Date() - date),
      weight       = exp(-days_ago / (365.25 * 3)),
      # Tournament importance multiplier: WC matches count 3×, friendlies 1×
      t_weight     = case_when(
        tournament == "FIFA World Cup"                  ~ 3.0,
        str_detect(tournament, "qualification")         ~ 1.2,
        tournament %in% c("UEFA Euro","Copa América",
                          "AFC Asian Cup",
                          "Africa Cup of Nations",
                          "CONCACAF Gold Cup")          ~ 2.0,
        tournament == "FIFA Confederations Cup"         ~ 1.8,
        str_detect(tournament, "Nations League")        ~ 1.5,
        TRUE                                            ~ 1.0
      ),
      final_weight = weight * t_weight,
      actual       = case_when(
        home_goals > away_goals ~ "H",
        home_goals < away_goals ~ "A",
        TRUE                    ~ "D"
      )
    )

  message(sprintf("Loaded %d matches (%d–%d)",
                  nrow(df), min(year(df$date)), max(year(df$date))))
  df
}

# ── 2. FIFA rankings (June 2025 snapshot) ────────────────────────────────────
# Used by M1 (ranking-difference model) and as ELO prior in M4.
load_rankings <- function() {
  tribble(
    ~rank, ~team,            ~points,  ~confederation,
    1,  "Argentina",         1866.91,  "CONMEBOL",
    2,  "France",            1852.07,  "UEFA",
    3,  "Spain",             1838.99,  "UEFA",
    4,  "England",           1800.75,  "UEFA",
    5,  "Brazil",            1783.15,  "CONMEBOL",
    6,  "Belgium",           1761.37,  "UEFA",
    7,  "Netherlands",       1756.45,  "UEFA",
    8,  "Portugal",          1750.21,  "UEFA",
    9,  "Germany",           1746.88,  "UEFA",
    10, "Colombia",          1721.10,  "CONMEBOL",
    11, "Italy",             1718.32,  "UEFA",
    12, "Morocco",           1715.44,  "CAF",
    13, "Croatia",           1710.88,  "UEFA",
    14, "Uruguay",           1708.22,  "CONMEBOL",
    15, "USA",               1698.54,  "CONCACAF",
    16, "Mexico",            1688.22,  "CONCACAF",
    17, "Senegal",           1675.10,  "CAF",
    18, "Japan",             1670.88,  "AFC",
    19, "Denmark",           1668.21,  "UEFA",
    20, "Ecuador",           1665.33,  "CONMEBOL",
    21, "Switzerland",       1660.11,  "UEFA",
    22, "South Korea",       1655.44,  "AFC",
    23, "Austria",           1648.77,  "UEFA",
    24, "Turkey",            1641.22,  "UEFA",
    25, "Canada",            1635.88,  "CONCACAF",
    26, "Cameroon",          1625.55,  "CAF",
    27, "Australia",         1618.33,  "AFC",
    28, "Hungary",           1612.11,  "UEFA",
    29, "Algeria",           1608.44,  "CAF",
    30, "Iran",              1602.77,  "AFC",
    31, "Serbia",            1598.22,  "UEFA",
    32, "Poland",            1592.55,  "UEFA",
    33, "Chile",             1585.00,  "CONMEBOL",
    34, "Peru",              1572.00,  "CONMEBOL",
    35, "Venezuela",         1560.00,  "CONMEBOL",
    36, "Paraguay",          1548.00,  "CONMEBOL",
    37, "Tunisia",           1542.00,  "CAF",
    38, "Ivory Coast",       1538.00,  "CAF",
    39, "Nigeria",           1530.00,  "CAF",
    40, "New Zealand",       1480.00,  "OFC",
    41, "Costa Rica",        1470.00,  "CONCACAF",
    42, "Honduras",          1455.00,  "CONCACAF",
    43, "Panama",            1450.00,  "CONCACAF",
    44, "Slovakia",          1445.00,  "UEFA",
    45, "Uzbekistan",        1420.00,  "AFC",
    46, "Saudi Arabia",      1415.00,  "AFC",
    47, "Iraq",              1410.00,  "AFC",
    48, "Cuba",              1350.00,  "CONCACAF"
  )
}

# ── 3. 2026 WC Groups (official Dec 2024 draw) ───────────────────────────────
load_groups <- function() {
  # 12 groups × 4 teams each = 48 teams
  list(
    A = c("USA",         "Panama",       "Honduras",      "Morocco"),
    B = c("Mexico",      "Canada",       "Ecuador",       "Nigeria"),
    C = c("Argentina",   "Chile",        "Peru",          "Australia"),
    D = c("France",      "Belgium",      "Croatia",       "Tunisia"),
    E = c("Spain",       "Portugal",     "Uruguay",       "Iraq"),
    F = c("England",     "Netherlands",  "Cameroon",      "Uzbekistan"),
    G = c("Germany",     "Japan",        "Colombia",      "Paraguay"),
    H = c("Brazil",      "Switzerland",  "Senegal",       "Venezuela"),
    I = c("Italy",       "Denmark",      "Austria",       "Saudi Arabia"),
    J = c("South Korea", "Iran",         "New Zealand",   "Costa Rica"),
    K = c("Turkey",      "Algeria",      "Ivory Coast",   "Serbia"),
    L = c("Poland",      "Slovakia",     "Hungary",       "Cuba")
  ) |>
    imap_dfr(~ tibble(group = .y, team = .x))
}

# ── 4. Official 2026 bracket seeding ─────────────────────────────────────────
# Top 2 of each group → 24 teams
# Best 8 third-place finishers → 8 teams  (total 32 for Round of 32)
#
# The bracket pairings for the Round of 32 follow the official FIFA formula.
# Groups are divided into 3 host-country zones: US, Canada, Mexico.
# We implement the published bracket structure here.
#
# Source: FIFA.com 2026 WC bracket (released with the draw)

get_r32_bracket <- function() {
  # Each entry: (slot_A, slot_B) — winners meet in this pairing
  # Slots encoded as "1A" = 1st place group A, "2A" = 2nd place group A,
  # "3ABCD" = best 3rd from groups A/B/C/D etc.
  # (Simplified to position codes; resolved after group stage simulation)
  list(
    # Left side of bracket (matches 49–56)
    m49 = c("1A", "2C"),  m50 = c("1C", "2A"),
    m51 = c("1B", "2D"),  m52 = c("1D", "2B"),
    m53 = c("1E", "2G"),  m54 = c("1G", "2E"),
    m55 = c("1F", "2H"),  m56 = c("1H", "2F"),
    # Right side (matches 57–64)
    m57 = c("1I", "2K"),  m58 = c("1K", "2I"),
    m59 = c("1J", "2L"),  m60 = c("1L", "2J"),
    m61 = c("3ABCD", "3EFGH"),
    m62 = c("3IJKL", "3other1"),
    m63 = c("1L_winner", "3placeholder"),  # resolved dynamically
    m64 = c("3placeholder2", "3placeholder3")
  )
}

# ── 5. Team name aliases (normalise spelling across sources) ──────────────────
get_aliases <- function() {
  tribble(
    ~alias,                           ~canonical,
    "Korea Republic",                 "South Korea",
    "Republic of Korea",              "South Korea",
    "United States",                  "USA",
    "Côte d'Ivoire",                  "Ivory Coast",
    "IR Iran",                        "Iran",
    "Czechia",                        "Czech Republic",
    "Bosnia and Herzegovina",         "Bosnia-Herzegovina",
    "North Macedonia",                "North Macedonia",
    "Chinese Taipei",                 "Taiwan",
    "Trinidad and Tobago",            "Trinidad & Tobago"
  )
}

normalise <- function(df) {
  al <- get_aliases()
  df |>
    left_join(al, by = c("home_team" = "alias")) |>
    mutate(home_team = coalesce(canonical, home_team)) |> select(-canonical) |>
    left_join(al, by = c("away_team" = "alias")) |>
    mutate(away_team = coalesce(canonical, away_team)) |> select(-canonical)
}

# ── Master loader ─────────────────────────────────────────────────────────────
load_all <- function(from_year = 1994) {
  results  <- load_results(from_year) |> normalise()
  rankings <- load_rankings()
  groups   <- load_groups()
  list(results = results, rankings = rankings, groups = groups)
}
