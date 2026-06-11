# =============================================================================
# app.R  —  2026 World Cup Bracket Explorer
# =============================================================================
# Run with:  shiny::runApp("app.R")
# Or from 00_run_all.R after models are fitted:
#   shiny::runApp("app.R")
#
# Requires models to be fitted first:
#   source("01_data.R"); source("02_models.R")
#   data   <- load_all()
#   models <- fit_all_models(data$results, data$rankings, include_gbm = FALSE)
#
# The app reads `models` and `data` from the global environment.
# If not found it fits lightweight demo versions automatically.
#
# install.packages(c("shiny", "bslib", "tidyverse", "ggplot2"))
# =============================================================================

library(shiny)
library(bslib)
library(tidyverse)
library(ggplot2)

# ── Load dependencies ─────────────────────────────────────────────────────────
source("01_data.R")
source("02_models.R")
source("04_simulate.R")

# ── Ensure models exist ───────────────────────────────────────────────────────
# If you've already fitted models in your session they'll be used directly.
# Otherwise the app fits them fresh (takes ~2 minutes).
if (!exists("models") || !exists("data")) {
  message("Fitting models — this takes ~2 minutes on first launch…")
  data   <- load_all()
  # Set include_gbm = TRUE to include M5 (requires gbm + zoo packages)
  models <- fit_all_models(data$results, data$rankings,
                           include_gbm          = FALSE,
                           include_hierarchical = TRUE)
}

groups   <- data$groups
rankings <- data$rankings

# ── Helper: get scoreline probability matrix for heatmap ─────────────────────
get_score_matrix <- function(model, home_team, away_team, max_goals = 6) {
  n <- max_goals + 1L

  # M0 and M1 have no goals model — return a uniform matrix so the heatmap
  # still renders, with a note that probabilities are not from a goals model
  has_goals_model <- !is.null(model$attack) &&
                     !is.null(model$mu_0) &&
                     is.numeric(model$attack)
  if (!has_goals_model) {
    mat <- matrix(1 / n^2, nrow = n, ncol = n)
    return(mat)
  }

  get_a <- function(t) {
    v <- model$attack[t]
    if (is.na(v)) mean(model$attack, na.rm = TRUE) else v
  }
  get_d <- function(t) {
    v <- model$defence[t]
    if (is.na(v)) mean(model$defence, na.rm = TRUE) else v
  }

  lambda <- exp(model$mu_0 + get_a(home_team) + get_d(away_team))
  mu_    <- exp(model$mu_0 + get_a(away_team) + get_d(home_team))

  i   <- 0:max_goals
  mat <- outer(dpois(i, lambda), dpois(i, mu_))

  rho <- model$rho
  if (!is.null(rho) && !is.na(rho) && rho != 0) {
    mat[1,1] <- mat[1,1] * (1 - lambda * mu_ * rho)
    mat[2,1] <- mat[2,1] * (1 + mu_ * rho)
    mat[1,2] <- mat[1,2] * (1 + lambda * rho)
    mat[2,2] <- mat[2,2] * (1 - rho)
    mat <- pmax(mat, 0)
    mat <- mat / sum(mat)
  }
  mat
}

# ── Helper: team strength table for a model ───────────────────────────────────
get_strength_table <- function(model) {
  if (is.null(model$attack)) return(tibble(team=character(), strength=numeric()))
  tibble(
    team     = names(model$attack),
    attack   = as.numeric(model$attack),
    defence  = as.numeric(model$defence),
    strength = as.numeric(model$attack) - as.numeric(model$defence)
  ) |>
    left_join(rankings |> select(team, confederation), by = "team") |>
    arrange(desc(strength))
}

# ── 2026 KO bracket pairings (simplified R16) ─────────────────────────────────
# Using representative strong-team matchups as illustrative bracket
KO_ROUNDS <- list(
  "Quarter-finals" = list(
    c("Argentina","Portugal"), c("France","England"),
    c("Brazil","Germany"),    c("Spain","Netherlands")
  ),
  "Semi-finals" = list(
    c("Argentina","France"),
    c("Brazil","Spain")
  ),
  "Final" = list(
    c("Argentina","Brazil")
  )
)

model_names <- names(models)
model_labels <- c(
  M0  = "M0 — always 33/33/33 (baseline)",
  M1  = "M1 — FIFA ranking gap",
  M2  = "M2 — predicts goals (Poisson)",
  M3  = "M3 — goals + corrects draw rate",
  M4  = "M4 — goals + FIFA strength prior",
  M4b = "M4b — goals + confederation pooling",
  M5  = "M5 — ensemble: goals model + recent form (GBM)"
)

# ═════════════════════════════════════════════════════════════════════════════
# UI
# ═════════════════════════════════════════════════════════════════════════════
ui <- page_navbar(
  title = "2026 World Cup Predictions",
  theme = bs_theme(bootswatch = "flatly", base_font = font_google("Inter")),

  # ── Tab 1: Bracket Explorer ───────────────────────────────────────────────
  nav_panel("Bracket Explorer",
    layout_sidebar(
      sidebar = sidebar(
        width = 260,
        h6("Select model"),
        selectInput("bracket_model", NULL,
                    choices = setNames(model_names,
                                       model_labels[model_names]),
                    selected = "M3"),
        hr(),
        h6("Pick a match"),
        selectInput("round_sel", "Round",
                    choices = names(KO_ROUNDS),
                    selected = "Semi-finals"),
        uiOutput("match_sel_ui"),
        hr(),
        p(class = "text-muted", style = "font-size:12px;",
          "Green border = model's most likely winner is clear (>50%).",
          br(), br(),
          "The bracket shows the most likely path given current predictions.",
          br(), br(),
          "Attack strength: how many goals this team tends to score vs an average opponent.",
          br(), br(),
          "Defence strength: how few goals they concede. More negative = better defence."
        )
      ),

      # Main area
      layout_columns(
        col_widths = c(8, 4),

        # Left: scoreline heatmap + outcome bars
        card(
          card_header(textOutput("match_title")),
          card_body(
            layout_columns(
              col_widths = c(6, 6),
              card(
                card_header("Scoreline probabilities",
                            tooltip(bs_icon("info-circle"),
                                    "Each cell = probability of that exact scoreline. Brighter = more likely. Diagonal = draw.")),
                plotOutput("heatmap", height = "300px")
              ),
              card(
                card_header("Win / draw / lose"),
                plotOutput("outcome_bars", height = "300px")
              )
            ),
            hr(),
            h6("All models compared — same match"),
            plotOutput("model_compare", height = "200px")
          )
        ),

        # Right: team cards
        card(
          card_header("Team breakdown"),
          card_body(
            uiOutput("team_cards")
          )
        )
      )
    )
  ),

  # ── Tab 2: Team Strength ──────────────────────────────────────────────────
  nav_panel("Team strength",
    layout_sidebar(
      sidebar = sidebar(
        width = 240,
        h6("Model"),
        selectInput("strength_model", NULL,
                    choices = setNames(model_names, model_labels[model_names]),
                    selected = "M3"),
        hr(),
        h6("Filter confederation"),
        uiOutput("conf_filter_ui"),
        hr(),
        p(class="text-muted", style="font-size:12px;",
          "Attack and defence are on a log scale.",
          br(), br(),
          "0 = average. +0.3 means the team scores roughly 35% more goals than average.",
          br(), br(),
          "Defence is inverted: more negative = fewer goals conceded = better."
        )
      ),
      card(
        card_header("Attack vs defence — each dot is a team"),
        plotOutput("strength_scatter", height = "500px")
      )
    )
  ),

  # ── Tab 3: Head to Head ───────────────────────────────────────────────────
  nav_panel("Head to head",
    layout_columns(
      col_widths = c(4, 8),
      card(
        card_header("Pick two teams"),
        card_body(
          selectInput("h2h_home", "Team A",
                      choices = sort(unique(groups$team)),
                      selected = "Argentina"),
          selectInput("h2h_away", "Team B",
                      choices = sort(unique(groups$team)),
                      selected = "France"),
          hr(),
          h6("Scoreline breakdown"),
          tableOutput("scoreline_table")
        )
      ),
      card(
        card_header("All models — head to head"),
        card_body(
          plotOutput("h2h_plot", height = "380px"),
          hr(),
          uiOutput("h2h_explanation")
        )
      )
    )
  ),

  # ── Tab 4: Full Group Stage ───────────────────────────────────────────────
  nav_panel("Group Stage",
    layout_sidebar(
      sidebar = sidebar(
        width = 240,
        h6("Model"),
        selectInput("group_model", NULL,
                    choices = setNames(model_names, model_labels[model_names]),
                    selected = "M3"),
        hr(),
        h6("Group"),
        selectInput("group_sel", NULL,
                    choices = sort(unique(groups$group)),
                    selected = "A"),
        hr(),
        p(class = "text-muted", style = "font-size:12px;",
          "Standings use expected points:",
          br(), br(),
          "Win prob × 3 + draw prob × 1",
          br(), br(),
          "This gives a continuous estimate of where each team finishes —",
          "more informative than simulating random outcomes.",
          br(), br(),
          "xG shown only for goals-based models (M2/M3/M4/M4b/M5)."
        )
      ),
      layout_columns(
        col_widths = c(7, 5),

        # Left: all 6 fixtures with full detail
        card(
          card_header("Fixtures"),
          card_body(padding = 0,
            uiOutput("group_fixture_cards")
          )
        ),

        # Right: standings table
        card(
          card_header("Predicted standings"),
          card_body(
            tableOutput("group_standings"),
            hr(),
            p(class = "text-muted", style = "font-size:11px;",
              "Top 2 qualify automatically.",
              br(),
              "3rd place enters best-third-place playoff.")
          )
        )
      )
    )
  )
)

# ═════════════════════════════════════════════════════════════════════════════
# Server
# ═════════════════════════════════════════════════════════════════════════════
server <- function(input, output, session) {

  # ── Reactive: current bracket match ───────────────────────────────────────
  output$match_sel_ui <- renderUI({
    round_matches <- KO_ROUNDS[[input$round_sel]]
    choices <- map_chr(round_matches, ~ paste(.x[1], "vs", .x[2]))
    selectInput("match_sel", "Match", choices = choices)
  })

  current_match <- reactive({
    req(input$match_sel)
    parts <- str_split(input$match_sel, " vs ")[[1]]
    list(home = parts[1], away = parts[2])
  })

  current_model <- reactive({
    models[[input$bracket_model]]
  })

  current_pred <- reactive({
    m <- current_match()
    predict_match(current_model(), m$home, m$away, neutral = TRUE)
  })

  output$match_title <- renderText({
    m <- current_match()
    p <- current_pred()
    sprintf("%s vs %s  —  %s model",
            m$home, m$away, input$bracket_model)
  })

  # ── Scoreline heatmap ─────────────────────────────────────────────────────
  output$heatmap <- renderPlot({
    m        <- current_match()
    mod      <- current_model()
    max_disp <- 6L
    mat      <- get_score_matrix(mod, m$home, m$away, max_goals = max_disp)
    has_goals <- !is.null(mod$attack) && is.numeric(mod$attack)

    df <- expand_grid(home_goals = 0:max_disp, away_goals = 0:max_disp)
    df$prob <- mapply(function(h, a) mat[h + 1L, a + 1L],
                      df$home_goals, df$away_goals)

    ggplot(df, aes(x = away_goals, y = home_goals, fill = prob)) +
      geom_tile(colour = "white", linewidth = 0.5) +
      geom_text(aes(label = sprintf("%.1f%%", prob * 100)),
                size = 3, colour = "white", fontface = "bold") +
      scale_fill_gradient(low = "#d6e8f7", high = "#1a4f99",
                          labels = scales::percent, name = "Probability") +
      scale_x_continuous(breaks = 0:max_disp, expand = c(0, 0)) +
      scale_y_continuous(breaks = 0:max_disp, expand = c(0, 0)) +
      labs(
        x        = paste(m$away, "goals"),
        y        = paste(m$home, "goals"),
        subtitle = if (!has_goals) "This model doesn't predict goals — showing uniform distribution" else NULL
      ) +
      theme_minimal(base_size = 12) +
      theme(legend.position = "none",
            panel.grid      = element_blank(),
            plot.subtitle   = element_text(colour = "grey50", size = 10))
  })
      ggplot(aes(x = away_goals, y = home_goals, fill = prob)) +
  # ── Outcome probability bars ───────────────────────────────────────────────
  output$outcome_bars <- renderPlot({
    p <- current_pred()
    m <- current_match()

    tibble(
      outcome = factor(c(paste(m$home, "wins"), "Draw", paste(m$away, "wins")),
                       levels = c(paste(m$home, "wins"), "Draw", paste(m$away, "wins"))),
      prob    = c(p$p_home, p$p_draw, p$p_away),
      fill    = c("#1a4f99", "#888780", "#c0392b")
    ) |>
      ggplot(aes(x = outcome, y = prob, fill = fill)) +
      geom_col(width = 0.55, show.legend = FALSE) +
      geom_text(aes(label = sprintf("%.1f%%", prob * 100)),
                vjust = -0.4, size = 4.5, fontface = "bold") +
      scale_fill_identity() +
      scale_y_continuous(labels = scales::percent, limits = c(0, 0.75),
                         expand = c(0, 0)) +
      labs(x = NULL, y = "Probability") +
      theme_minimal(base_size = 12) +
      theme(panel.grid.major.x = element_blank(),
            panel.grid.minor   = element_blank(),
            axis.text.x        = element_text(size = 11))
  })

  # ── All models compared ────────────────────────────────────────────────────
  output$model_compare <- renderPlot({
    m <- current_match()
    map_dfr(model_names, function(nm) {
      p <- predict_match(models[[nm]], m$home, m$away, neutral = TRUE)
      tibble(model = nm,
             outcome = c(paste(m$home,"wins"), "Draw", paste(m$away,"wins")),
             prob    = c(p$p_home, p$p_draw, p$p_away),
             fill    = c("#1a4f99","#888780","#c0392b"))
    }) |>
      mutate(model = factor(model, levels = rev(model_names)),
             outcome = factor(outcome,
                              levels = c(paste(m$home,"wins"),"Draw",paste(m$away,"wins")))) |>
      ggplot(aes(x = prob, y = model, fill = fill)) +
      geom_col(position = "stack", show.legend = FALSE) +
      geom_text(aes(label = sprintf("%.0f%%", prob * 100)),
                position = position_stack(vjust = 0.5),
                size = 3, colour = "white", fontface = "bold") +
      scale_fill_identity() +
      scale_x_continuous(labels = scales::percent, expand = c(0,0)) +
      labs(x = NULL, y = NULL,
           caption = paste("Blue =", m$home, "wins  ·  Grey = draw  ·  Red =", m$away, "wins")) +
      theme_minimal(base_size = 11) +
      theme(panel.grid.major.y = element_blank(),
            panel.grid.minor   = element_blank())
  })

  # ── Team cards ────────────────────────────────────────────────────────────
  output$team_cards <- renderUI({
    m   <- current_match()
    mod <- current_model()
    p   <- current_pred()

    make_card <- function(team, xg, is_home) {
      att <- if (!is.null(mod$attack) && team %in% names(mod$attack))
               round(mod$attack[[team]], 3) else NA
      def <- if (!is.null(mod$defence) && team %in% names(mod$defence))
               round(mod$defence[[team]], 3) else NA
      conf <- rankings$confederation[rankings$team == team]
      conf <- if (length(conf) > 0) conf[1] else "Unknown"

      div(
        class = "card mb-3",
        div(class = "card-header fw-bold", team),
        div(class = "card-body p-3",
          if (!is.na(xg)) {
            tags$table(class = "table table-sm table-borderless mb-0",
              tags$tbody(
                tags$tr(
                  tags$td(class="text-muted", "Expected goals"),
                  tags$td(class="fw-bold text-end", sprintf("%.2f", xg))
                ),
                if (!is.na(att)) tags$tr(
                  tags$td(class="text-muted", "Attack strength"),
                  tags$td(class=paste("fw-bold text-end", if(att>0)"text-success" else "text-danger"),
                          sprintf("%+.3f", att))
                ),
                if (!is.na(def)) tags$tr(
                  tags$td(class="text-muted", "Defence strength"),
                  tags$td(class=paste("fw-bold text-end", if(def < -0.1)"text-success" else ""),
                          sprintf("%.3f", def))
                ),
                tags$tr(
                  tags$td(class="text-muted", "Confederation"),
                  tags$td(class="text-end", conf)
                )
              )
            )
          } else {
            p(class="text-muted small",
              "This model does not predict goals directly — ",
              "it only uses FIFA ranking points to estimate win probability.")
          },
          if (!is.null(p$ml_score) && !is.na(xg))
            div(class="mt-2 text-muted small",
                sprintf("Most likely scoreline: %s", p$ml_score))
        )
      )
    }

    tagList(
      make_card(m$home, if (!is.null(p$xg_home)) p$xg_home else NA, TRUE),
      make_card(m$away, if (!is.null(p$xg_away)) p$xg_away else NA, FALSE)
    )
  })

  # ── Team strength scatter ─────────────────────────────────────────────────
  output$conf_filter_ui <- renderUI({
    confs <- c("All", sort(unique(na.omit(rankings$confederation))))
    selectInput("conf_filter", NULL, choices = confs, selected = "All")
  })

  output$strength_scatter <- renderPlot({
    mod <- models[[input$strength_model]]
    df  <- get_strength_table(mod)
    if (nrow(df) == 0) {
      return(ggplot() +
               annotate("text", x=0.5, y=0.5,
                        label="This model has no attack/defence parameters") +
               theme_void())
    }
    if (!is.null(input$conf_filter) && input$conf_filter != "All") {
      df <- df |> filter(confederation == input$conf_filter)
    }
    wc_teams <- unique(groups$team)
    df <- df |> mutate(in_wc = team %in% wc_teams)

    ggplot(df, aes(x = attack, y = -defence, colour = confederation)) +
      geom_hline(yintercept = 0, linetype = "dashed", colour = "grey80") +
      geom_vline(xintercept = 0, linetype = "dashed", colour = "grey80") +
      geom_point(aes(size = in_wc, alpha = in_wc)) +
      ggrepel::geom_text_repel(
        data = df |> filter(in_wc),
        aes(label = team), size = 3, max.overlaps = 20
      ) +
      scale_size_manual(values = c("TRUE" = 3, "FALSE" = 1.5), guide = "none") +
      scale_alpha_manual(values = c("TRUE" = 1, "FALSE" = 0.4), guide = "none") +
      scale_colour_brewer(palette = "Set2") +
      labs(
        x = "Attack strength  (higher = scores more goals)",
        y = "Defence strength  (higher = concedes fewer goals)",
        colour = "Confederation"
      ) +
      theme_minimal(base_size = 12) +
      theme(legend.position = "bottom")
  })

  # ── Head to head ─────────────────────────────────────────────────────────
  output$h2h_plot <- renderPlot({
    home <- input$h2h_home
    away <- input$h2h_away
    req(home != away)

    map_dfr(model_names, function(nm) {
      p <- predict_match(models[[nm]], home, away, neutral = TRUE)
      tibble(
        model   = nm,
        outcome = c(paste(home,"wins"), "Draw", paste(away,"wins")),
        prob    = c(p$p_home, p$p_draw, p$p_away),
        fill    = c("#1a4f99", "#888780", "#c0392b")
      )
    }) |>
      mutate(
        model   = factor(model, levels = rev(model_names)),
        outcome = factor(outcome, levels = c(paste(home,"wins"),"Draw",paste(away,"wins")))
      ) |>
      ggplot(aes(x = prob, y = model, fill = fill)) +
      geom_col(position = "stack", show.legend = FALSE, width = 0.6) +
      geom_text(aes(label = sprintf("%.1f%%", prob * 100)),
                position = position_stack(vjust = 0.5),
                size = 3.5, colour = "white", fontface = "bold") +
      scale_fill_identity() +
      scale_x_continuous(labels = scales::percent, expand = c(0, 0)) +
      labs(
        title   = paste(home, "vs", away, "(neutral venue)"),
        subtitle= paste("Blue =", home, "wins  ·  Grey = draw  ·  Red =", away, "wins"),
        x = NULL, y = NULL
      ) +
      theme_minimal(base_size = 12) +
      theme(panel.grid.major.y = element_blank(),
            panel.grid.minor   = element_blank())
  })

  output$h2h_explanation <- renderUI({
    home <- input$h2h_home
    away <- input$h2h_away
    req(home != away)

    best_model <- models[["M3"]]
    p  <- predict_match(best_model, home, away, neutral = TRUE)
    ha <- if (!is.null(best_model$attack) && home %in% names(best_model$attack))
            round(best_model$attack[[home]], 2) else NA
    da <- if (!is.null(best_model$attack) && away %in% names(best_model$attack))
            round(best_model$attack[[away]], 2) else NA
    hd <- if (!is.null(best_model$defence) && home %in% names(best_model$defence))
            round(best_model$defence[[home]], 2) else NA
    dd <- if (!is.null(best_model$defence) && away %in% names(best_model$defence))
            round(best_model$defence[[away]], 2) else NA

    tagList(
      h6("How M3 arrived at these numbers"),
      if (!is.null(p$xg_home) && !is.na(ha)) {
        tags$ul(class = "small text-muted",
          tags$li(sprintf(
            "%s expected goals: exp(%.2f attack + %.2f opponent defence + intercept) = %.2f xG",
            home, ha, dd, p$xg_home)),
          tags$li(sprintf(
            "%s expected goals: exp(%.2f attack + %.2f opponent defence + intercept) = %.2f xG",
            away, da, hd, p$xg_away)),
          tags$li("Win/draw/lose probabilities come from summing over all possible scorelines."),
          if (!is.null(p$ml_score))
            tags$li(sprintf("Most likely single scoreline: %s", p$ml_score))
        )
      } else {
        p(class="text-muted small", "Select a goals-based model (M2/M3/M4) to see the calculation.")
      }
    )
  })

  output$scoreline_table <- renderTable({
    home <- input$h2h_home
    away <- input$h2h_away
    req(home != away)

    mod <- models[["M3"]]
    mat <- get_score_matrix(mod, home, away, max_goals = 4)

    df <- expand_grid(home_goals = 0:4, away_goals = 0:4) |>
      mutate(
        scoreline = sprintf("%d-%d", home_goals, away_goals),
        prob      = map2_dbl(home_goals, away_goals,
                             ~ mat[.x + 1, .y + 1]) * 100
      ) |>
      arrange(desc(prob)) |>
      head(10) |>
      transmute(
        Scoreline = scoreline,
        `Probability` = sprintf("%.1f%%", prob),
        Result = case_when(
          home_goals > away_goals ~ paste(home, "wins"),
          home_goals < away_goals ~ paste(away, "wins"),
          TRUE                    ~ "Draw"
        )
      )
    df
  }, striped = TRUE, hover = TRUE, bordered = FALSE, align = "l")

  # ── Group stage — fixture cards ───────────────────────────────────────────
  # All 6 round-robin fixtures for the selected group, each shown as a card
  # with xG, win/draw/lose probabilities, and most likely scoreline
  output$group_fixture_cards <- renderUI({
    g   <- input$group_sel
    mod <- models[[input$group_model]]
    tms <- groups$team[groups$group == g]
    fixtures <- combn(tms, 2, simplify = FALSE)
    has_goals <- !is.null(mod$attack) && is.numeric(mod$attack)

    cards <- map(fixtures, function(pair) {
      home <- pair[1]; away <- pair[2]
      p    <- predict_match(mod, home, away, neutral = TRUE)

      ph <- round(p$p_home * 100, 1)
      pd <- round(p$p_draw * 100, 1)
      pa <- round(p$p_away * 100, 1)

      winner_home <- p$p_home > p$p_away & p$p_home > p$p_draw
      winner_away <- p$p_away > p$p_home & p$p_away > p$p_draw

      xg_line <- if (has_goals && !is.na(p$xg_home)) {
        div(style = "font-size:11px; color: grey; margin-top:4px;",
            sprintf("xG: %s %.2f — %.2f %s  ·  most likely: %s",
                    home, p$xg_home, p$xg_away, away,
                    coalesce(p$ml_score, "?")))
      }

      div(
        style = "border-bottom: 1px solid var(--bs-border-color); padding: 12px 16px;",

        # Teams + probabilities row
        div(style = "display:flex; align-items:center; gap:8px;",

          # Home team
          div(style = paste0("flex:1; font-size:13px; font-weight:",
                             if (winner_home) "600" else "400", ";"),
              home),

          # Probability bars
          div(style = "flex:2;",
            # Bar
            div(style = "height:6px; border-radius:3px; overflow:hidden; display:flex; margin-bottom:4px;",
              div(style = sprintf("width:%.1f%%; background:#1a4f99;", ph)),
              div(style = sprintf("width:%.1f%%; background:#aaaaaa;", pd)),
              div(style = sprintf("width:%.1f%%; background:#c0392b;", pa))
            ),
            # Labels
            div(style = "display:flex; justify-content:space-between; font-size:10px; color:grey;",
              span(sprintf("%.0f%%", ph)),
              span(sprintf("%.0f%% draw", pd)),
              span(sprintf("%.0f%%", pa))
            )
          ),

          # Away team
          div(style = paste0("flex:1; font-size:13px; text-align:right; font-weight:",
                             if (winner_away) "600" else "400", ";"),
              away)
        ),

        # xG line
        if (has_goals && !is.na(p$xg_home)) xg_line
      )
    })

    tagList(cards)
  })

  # ── Group stage — standings ────────────────────────────────────────────────
  output$group_standings <- renderTable({
    g        <- input$group_sel
    mod      <- models[[input$group_model]]
    tms      <- groups$team[groups$group == g]
    fixtures <- combn(tms, 2, simplify = FALSE)
    has_goals <- !is.null(mod$attack) && is.numeric(mod$attack)

    map_dfr(fixtures, function(pair) {
      p <- predict_match(mod, pair[1], pair[2], neutral = TRUE)
      xg_h <- if (!is.na(p$xg_home)) p$xg_home else 1.2
      xg_a <- if (!is.na(p$xg_away)) p$xg_away else 1.2
      tibble(
        team    = c(pair[1],            pair[2]),
        exp_pts = c(p$p_home*3 + p$p_draw, p$p_away*3 + p$p_draw),
        exp_gf  = c(xg_h,                xg_a),
        exp_ga  = c(xg_a,                xg_h)
      )
    }) |>
      group_by(team) |>
      summarise(
        `Exp Pts` = round(sum(exp_pts), 1),
        `Exp GF`  = round(sum(exp_gf),  1),
        `Exp GA`  = round(sum(exp_ga),  1),
        `Exp GD`  = round(sum(exp_gf) - sum(exp_ga), 1),
        .groups   = "drop"
      ) |>
      arrange(desc(`Exp Pts`), desc(`Exp GD`), desc(`Exp GF`)) |>
      mutate(
        Pos    = row_number(),
        Status = case_when(Pos <= 2 ~ "✓ Qualifies", Pos == 3 ~ "Maybe", TRUE ~ "—"),
        .before = 1
      ) |>
      rename(Team = team)

  }, striped = TRUE, hover = TRUE, bordered = FALSE, align = "l")

}

shinyApp(ui, server)

