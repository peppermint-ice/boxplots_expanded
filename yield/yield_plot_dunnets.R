# run_dunnett_and_plots.R  — clean rewrite
# ------------------------------------------------------------
# What this does:
#  - Reads your yield file
#  - Normalizes labels (season, cultivar, treatment)
#  - For each season × cultivar, fits lm(yield ~ treatment) with C as baseline
#  - Runs Dunnett's many-to-one test via multcomp::glht
#      * Robust HC3 covariance (toggle ROBUST_HC3)
#      * Gets simultaneous 95% CIs + Dunnett-adjusted p-values
#  - Writes a results CSV
#  - Draws unified forest plots per season (9 rows = 3 cultivars × 3 treatments)
#
# Requires packages: multcomp, sandwich, dplyr, readr, stringr, ggplot2, glue, purrr, tidyr, forcats
# ------------------------------------------------------------

# ---- 0) Packages -------------------------------------------------------------
pkgs <- c("multcomp","sandwich","dplyr","readr","stringr","ggplot2","glue","purrr","tidyr","forcats")
to_install <- pkgs[!(pkgs %in% rownames(installed.packages()))]
if (length(to_install)) install.packages(to_install, repos = "https://cloud.r-project.org")
invisible(lapply(pkgs, library, character.only = TRUE))

# ---- 1) Config ---------------------------------------------------------------
INPUT_CSV  <- "C:/Users/dusen/Documents/PhD/plr_effect/yield.csv"   # <-- your path
OUT_DIR    <- "r_out"
ROBUST_HC3 <- TRUE        # TRUE = robust HC3 covariance; FALSE = classical Dunnett
ALPHA      <- 0.05
N_FOR_MDD  <- 5           # for the dotted ±MDD reference lines in the plots
CULTIVAR_ORDER <- c("Hahms Gelbe","Mohammed","Red Robin")

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ---- 2) Load + normalize -----------------------------------------------------
# read file with a clear error if the path is wrong
INPUT_CSV <- normalizePath(INPUT_CSV, winslash = "/", mustWork = TRUE)
message("Reading: ", INPUT_CSV)
df <- readr::read_csv(INPUT_CSV, show_col_types = FALSE)

# choose yield column
ycol <- if ("yield_per_plant" %in% names(df)) "yield_per_plant" else if ("yield" %in% names(df)) "yield" else stop("Need 'yield_per_plant' or 'yield' column")

norm_treatment <- function(x) {
  x %>%
    as.character() %>%
    stringr::str_trim() %>%
    stringr::str_replace_all("(?i)^(control|ctrl|c)$", "C") %>%
    toupper() %>%
    stringr::str_replace_all(" ", "")
}
norm_cultivar <- function(x) {
  raw <- tolower(trimws(as.character(x)))
  dplyr::case_when(
    raw == "hahms" ~ "Hahms Gelbe",
    raw == "hahms gelbe" ~ "Hahms Gelbe",
    raw == "mohammed" ~ "Mohammed",
    raw == "red_robin" ~ "Red Robin",
    raw == "red robin" ~ "Red Robin",
    TRUE ~ as.character(x)
  )
}

df <- df %>%
  mutate(
    season    = tolower(trimws(as.character(season))),
    cultivar  = norm_cultivar(cultivar),
    treatment = norm_treatment(treatment)
  ) %>%
  filter(treatment %in% c("C","T1","T2","T3")) %>%
  filter(!is.na(.data[[ycol]]))

# ---- 3) Helpers --------------------------------------------------------------
# Safe label standardization for joins like "T1 - C"
std_label <- function(s) stringr::str_squish(as.character(s))

# Extract T? from a label like "T2 - C" (returns NA if not a treatment contrast)
label_to_treatment <- function(lbl) {
  z <- toupper(trimws(sub("\\s*-.*$", "", lbl)))
  if (z %in% c("T1","T2","T3")) z else NA_character_
}

# Pooled within-group SD (for MDD dotted lines)
pooled_within_sd <- function(groups) {
  groups <- groups[ purrr::map_int(groups, length) >= 2 ]
  if (!length(groups)) return(NA_real_)
  s2s <- purrr::map_dbl(groups, ~ var(.x, na.rm = TRUE))
  ns  <- purrr::map_int(groups, length)
  num <- sum((ns - 1) * s2s)
  den <- sum(ns - 1)
  if (den <= 0) return(NA_real_)
  sqrt(num / den)
}

# One slice: run Dunnett (robust HC3 optional) and return tidy rows
run_dunnett_slice <- function(d_slice, season_val, cultivar_val, robust = TRUE) {
  d_slice <- d_slice |>
    dplyr::mutate(treatment = forcats::fct_relevel(as.factor(treatment), "C"))
  if (nlevels(droplevels(d_slice$treatment)) < 2) {
    return(tibble::tibble(
      season=character(), cultivar=character(), treatment=character(),
      estimate=double(), lwr=double(), upr=double(),
      p_adj=double(), significant=logical(), method=character(),
      n_treat=integer(), n_control=integer()
    ))
  }
  
  fit <- stats::lm(stats::reformulate("treatment", response = ycol), data = d_slice)
  
  gl <- if (robust) {
    Vhc3 <- sandwich::vcovHC(fit, type = "HC3")
    multcomp::glht(fit, linfct = multcomp::mcp(treatment = "Dunnett"), vcov = Vhc3)
  } else {
    multcomp::glht(fit, linfct = multcomp::mcp(treatment = "Dunnett"))
  }
  
  # (1) Simultaneous 95% Dunnett CIs — use stats::confint generic
  ci <- stats::confint(gl)
  ci_mat <- as.data.frame(ci$confint)
  
  nm <- tolower(gsub("\\s+", "", names(ci_mat)))
  names(ci_mat) <- nm
  lwr_col <- which(grepl("lwr|lower", nm))
  upr_col <- which(grepl("upr|upper", nm))
  est_col <- which(nm %in% c("estimate","est","coef"))
  if (length(lwr_col) != 1 || length(upr_col) != 1) {
    stop("Unexpected columns from confint(gl): ", paste(names(ci_mat), collapse=", "))
  }
  if (length(est_col) != 1) {
    ci_mat$estimate <- (ci_mat[[lwr_col]] + ci_mat[[upr_col]])/2
  } else {
    names(ci_mat)[est_col] <- "estimate"
  }
  names(ci_mat)[lwr_col] <- "lwr"
  names(ci_mat)[upr_col] <- "upr"
  
  ci_tbl <- ci_mat |>
    tibble::rownames_to_column("label") |>
    dplyr::mutate(label = std_label(label))
  
  # (2) Dunnett-adjusted p-values — align by POSITION with CI rows
  sm <- summary(gl, test = multcomp::adjusted(type = "single-step"))
  pvec <- as.numeric(sm$test$pvalues)
  if (length(pvec) != nrow(ci_tbl)) {
    stop("Length mismatch between CIs and p-values: ", nrow(ci_tbl), " vs ", length(pvec))
  }
  ci_tbl$p_adj <- pvec
  
  # Keep only T1/T2/T3 vs C
  out <- ci_tbl |>
    dplyr::mutate(
      treatment = vapply(label, label_to_treatment, character(1)),
      season    = season_val,
      cultivar  = cultivar_val,
      method    = if (robust) "Dunnett-HC3" else "Dunnett-classic",
      significant = p_adj < ALPHA
    ) |>
    dplyr::filter(!is.na(treatment)) |>
    dplyr::select(season, cultivar, treatment, estimate, lwr, upr, p_adj, significant, method)
  
  # Add group sizes (optional)
  ns <- d_slice |> dplyr::count(treatment, name = "n")
  nC <- ns$n[ns$treatment == "C"][1]; if (is.na(nC)) nC <- 0L
  out |>
    dplyr::left_join(ns |> dplyr::filter(treatment != "C") |> dplyr::rename(n_treat = n),
                     by = "treatment") |>
    dplyr::mutate(n_control = nC)
}


# ---- 4) Run Dunnett per season×cultivar -------------------------------------
results <- df %>%
  group_by(season, cultivar) %>%
  group_split() %>%
  purrr::map_dfr(~ run_dunnett_slice(.x, .x$season[1], .x$cultivar[1], robust = ROBUST_HC3))

if (!nrow(results)) stop("No Dunnett results were produced (check data)")

# ---- 5) Add heuristic MDD (n = 5 per group) ---------------------------------
mdd_tbl <- df %>%
  group_by(season, cultivar, treatment) %>%
  summarise(vals = list(.data[[ycol]]), .groups = "drop") %>%
  group_by(season, cultivar) %>%
  summarise(
    pooled_sd = pooled_within_sd(vals),
    .groups = "drop"
  ) %>%
  mutate(
    tcrit = qt(1 - ALPHA/2, df = 2*N_FOR_MDD - 2),
    MDD   = tcrit * sqrt(2 * pooled_sd^2 / N_FOR_MDD)
  ) %>%
  select(season, cultivar, MDD)

results <- results %>% left_join(mdd_tbl, by = c("season","cultivar"))

# Save CSV
out_csv <- file.path(OUT_DIR, "dunnett_results.csv")
readr::write_csv(results, out_csv)
message(glue::glue("Wrote: {out_csv}"))

# ---- 6) Forest plots (unified per season; 9 rows) ---------------------------
#  - Points = estimate (T? - C)
#  - Bars = simultaneous 95% Dunnett CIs
#  - ★ if adj p < .05
#  - Dashed x=0
#  - Dotted ±MDD per cultivar block (n=5 heuristic)

results_plot <- results %>%
  mutate(
    treatment = factor(treatment, levels = c("T1","T2","T3")),
    cultivar  = factor(cultivar, levels = c(CULTIVAR_ORDER, setdiff(unique(cultivar), CULTIVAR_ORDER)))
  ) %>%
  arrange(season, cultivar, treatment)

plot_one_season <- function(seas) {
  dat <- results_plot %>% filter(season == seas)
  if (!nrow(dat)) return(NULL)
  
  dat <- dat %>%
    mutate(row_id = paste(cultivar, treatment), y = rev(seq_len(n())))
  
  # x-limits with space for p text
  rng <- range(c(dat$lwr, dat$upr), na.rm = TRUE)
  xpad <- diff(rng); if (!is.finite(xpad) || xpad == 0) xpad <- 1
  xmin <- rng[1] - 0.10 * xpad
  xmax <- rng[2] + 0.35 * xpad
  
  p <- ggplot(dat, aes(x = estimate, y = y)) +
    geom_vline(xintercept = 0, linetype = "dashed") +
    geom_errorbarh(aes(xmin = lwr, xmax = upr), height = 0) +
    geom_point() +
    # stars for adj p < .05
    geom_text(
      data = dat %>% filter(significant),
      aes(label = "★", x = estimate, y = y),
      hjust = -0.2, vjust = 0.5
    ) +
    # p-value text to the right
    geom_text(
      data = dat,
      aes(x = (rng[2] + 0.15 * xpad), y = y,
          label = ifelse(p_adj < 0.001, "adj p < 0.001", paste0("adj p = ", sprintf("%.3f", p_adj)))),
      hjust = 0, vjust = 0.5
    ) +
    scale_y_continuous(
      breaks = dat$y,
      labels = paste(dat$cultivar, paste0(dat$treatment, "–C")),
      expand = expansion(mult = c(0.02, 0.02))
    ) +
    coord_cartesian(xlim = c(xmin, xmax)) +
    labs(
      title = glue::glue("Treatment effects vs Control — {stringr::str_to_title(seas)} (Dunnett{if (ROBUST_HC3) '-HC3' else ''})"),
      x = "Difference in yield per plant vs Control (simultaneous 95% CI)",
      y = NULL
    ) +
    theme_minimal(base_size = 12)
  

  
  out_png <- file.path(OUT_DIR, glue::glue("forest_{seas}_dunnett.png"))
  out_pdf <- file.path(OUT_DIR, glue::glue("forest_{seas}_dunnett.pdf"))
  ggsave(out_png, p, width = 10, height = 6, dpi = 150)
  ggsave(out_pdf, p, width = 10, height = 6)
  message(glue::glue("Wrote: {out_png} and {out_pdf}"))
  invisible(p)
}

unique(df$season) %>% purrr::walk(plot_one_season)

message("Done.")
