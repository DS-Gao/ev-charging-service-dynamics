#!/usr/bin/env Rscript

# Re-estimate the two staggered-timing ATT rows displayed in Table S19.
#
# Usage:
#   Rscript code/_policy_timing.R <output-directory>
#
# The script reads only data/policy_model_input.csv in this repository and
# writes one two-row CSV to the supplied output directory.  It does not use
# the current working directory or any unpublished input.

options(stringsAsFactors = FALSE, scipen = 999)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop(
    "Usage: Rscript _policy_timing.R <output-directory>",
    call. = FALSE
  )
}

repository_root <- function() {
  full_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", full_args, value = TRUE)
  if (!length(file_arg)) {
    stop("Cannot locate _policy_timing.R.", call. = FALSE)
  }
  normalizePath(
    file.path(dirname(sub("^--file=", "", file_arg[[1L]])), ".."),
    winslash = "/",
    mustWork = TRUE
  )
}

ROOT <- repository_root()
out_arg <- args[[1L]]
if (!grepl("^[A-Za-z]:", out_arg) && !startsWith(out_arg, "/")) {
  out_arg <- file.path(ROOT, out_arg)
}
out_dir <- normalizePath(out_arg, winslash = "/", mustWork = FALSE)
input_path <- file.path(ROOT, "data", "policy_model_input.csv")
output_path <- file.path(out_dir, "policy_timing_att.csv")

if (!file.exists(input_path)) {
  stop("Missing public policy input: ", input_path, call. = FALSE)
}
if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)) {
  stop("Cannot create output directory: ", out_dir, call. = FALSE)
}

required_packages <- c("data.table", "did", "didimputation")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages)) {
  stop(
    "Missing required R packages: ", paste(missing_packages, collapse = ", "),
    ". Install them in the active R library before running this helper.",
    call. = FALSE
  )
}

# Some Windows R environments keep cli loaded through a package dependency.
# This narrow shutdown guard mirrors the runtime protection used for the
# estimator stack; it changes neither inputs nor estimator settings.
apply_cli_shutdown_guard <- function() {
  if (!("cli" %in% loadedNamespaces())) {
    return(FALSE)
  }
  tryCatch({
    cli_ns <- asNamespace("cli")
    if (exists("unload", envir = cli_ns, inherits = FALSE)) {
      unlockBinding("unload", cli_ns)
      assign("unload", function() invisible(NULL), envir = cli_ns)
      lockBinding("unload", cli_ns)
    }
    if (exists(".onUnload", envir = cli_ns, inherits = FALSE)) {
      unlockBinding(".onUnload", cli_ns)
      assign(".onUnload", function(libpath) invisible(NULL), envir = cli_ns)
      lockBinding(".onUnload", cli_ns)
    }
    TRUE
  }, error = function(e) FALSE)
}

suppressPackageStartupMessages({
  library(data.table)
  library(did)
  library(didimputation)
})
cli_shutdown_guard <- apply_cli_shutdown_guard()
set.seed(20261118)

read_csv_utf8 <- function(path) {
  x <- fread(
    path,
    encoding = "UTF-8",
    na.strings = c("", "NA", "NaN", "NULL"),
    showProgress = FALSE
  )
  nms <- names(x)
  nms[[1L]] <- sub("^\\ufeff", "", nms[[1L]])
  setnames(x, nms)
  x
}

first_name <- function(x, choices) {
  z <- choices[choices %in% names(x)]
  if (length(z)) z[[1L]] else NA_character_
}

pick_required <- function(x, choices, label) {
  z <- first_name(x, choices)
  if (is.na(z)) {
    stop(
      "Required ", label, " column not found. Tried: ",
      paste(choices, collapse = ", "),
      call. = FALSE
    )
  }
  z
}

as_num <- function(x) {
  if (is.numeric(x)) return(as.numeric(x))
  y <- trimws(as.character(x))
  y[y %in% c("", "NA", "NaN", "NULL", "missing", "unknown")] <- NA_character_
  suppressWarnings(as.numeric(y))
}

as_flag <- function(x) {
  if (is.logical(x)) return(ifelse(is.na(x), NA_integer_, as.integer(x)))
  if (is.numeric(x)) return(ifelse(is.na(x), NA_integer_, as.integer(x != 0)))
  y <- tolower(trimws(as.character(x)))
  out <- rep(NA_integer_, length(y))
  out[y %in% c("1", "true", "t", "yes", "y", "on", "treated", "post")] <- 1L
  out[y %in% c("0", "false", "f", "no", "n", "off", "untreated", "pre")] <- 0L
  out
}

copy_alias <- function(x, target, choices, required = TRUE) {
  if (target %in% names(x)) return(x)
  source <- first_name(x, choices)
  if (is.na(source)) {
    if (required) {
      stop(
        "Required alias ", target, " not found. Tried: ",
        paste(choices, collapse = ", "),
        call. = FALSE
      )
    }
    x[, (target) := NA_real_]
  } else {
    x[, (target) := get(source)]
  }
  x
}

collapse_text <- function(x) {
  z <- trimws(as.character(x))
  z[is.na(x) | z %in% c("", "NA", "NaN", "NULL")] <- ""
  z <- unique(z[nzchar(z)])
  if (length(z)) paste(z, collapse = ";") else ""
}

norm_status <- function(x) {
  tolower(gsub("[[:space:]]+", "_", trimws(as.character(x))))
}

safe_try <- function(expr) {
  warnings <- character()
  value <- tryCatch(
    withCallingHandlers(
      expr,
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) structure(
      list(message = conditionMessage(e)),
      class = "estimator_error"
    )
  )
  list(value = value, warnings = unique(warnings))
}

ci_row <- function(estimate, se, crit = 1.96) {
  if (!is.finite(estimate) || !is.finite(se)) {
    return(c(estimate = estimate, se = se, ci_low = NA_real_, ci_high = NA_real_))
  }
  c(
    estimate = estimate,
    se = se,
    ci_low = estimate - crit * se,
    ci_high = estimate + crit * se
  )
}

panel <- read_csv_utf8(input_path)
id_col <- pick_required(panel, c("city_key"), "city identifier")
year_col <- pick_required(panel, c("year"), "calendar year")

panel[, city_key := trimws(as.character(get(id_col)))]
panel[, year := as.integer(as_num(get(year_col)))]
if (anyNA(panel$year) || any(!nzchar(panel$city_key))) {
  stop("The public policy input has missing city identifiers or non-numeric years.", call. = FALSE)
}

panel <- copy_alias(
  panel,
  "outcome_lnA",
  c("log_A")
)
panel <- copy_alias(
  panel,
  "outcome_lnN",
  c("log_N")
)
panel <- copy_alias(
  panel,
  "outcome_lnI",
  c("log_I")
)
panel <- copy_alias(
  panel,
  "lag_R",
  c("R_prev_observed")
)
panel <- copy_alias(
  panel,
  "first_record_year",
  c("first_R_record_year")
)
panel <- copy_alias(
  panel,
  "coverage_status",
  c("R_coverage_status")
)
panel <- copy_alias(
  panel,
  "timing_status",
  c("R_timing_status")
)

for (v in c("outcome_lnA", "outcome_lnN", "outcome_lnI", "first_record_year")) {
  panel[, (v) := as_num(get(v))]
}
panel[, lag_R := as_flag(lag_R)]
panel[, coverage_status := as.character(coverage_status)]
panel[, timing_status := as.character(timing_status)]
setorder(panel, city_key, year)

if (anyDuplicated(panel[, .(city_key, year)])) {
  stop("The public policy input has duplicate city-year rows.", call. = FALSE)
}

# Collapse the public, city-year copies of R timing metadata to one certified
# city-level registry record.  An entirely blank metadata record is excluded;
# no missing or unknown coverage status is converted into a never-treated unit.
registry <- panel[, .(
  first_record_year = {
    z <- first_record_year[is.finite(first_record_year)]
    if (length(z)) min(z) else NA_real_
  },
  coverage_status = collapse_text(coverage_status),
  timing_status = collapse_text(timing_status)
), by = city_key]
registry[, registry_present := (
  is.finite(first_record_year) |
    nzchar(coverage_status) |
    nzchar(timing_status)
)]
registry[, status_norm := norm_status(
  paste(coverage_status, timing_status, sep = ";")
)]
registry[, status_unknown := grepl(
  "unknown|uncertain|partial|missing|no_coverage|not_available|not_observed",
  status_norm
)]
registry[, status_never := grepl(
  "no_qualifying_record|corpus_no_qualifying_record|observed_zero|never_treated|never",
  status_norm
)]
registry[, status_post2023 := grepl(
  "post2023_qualifying_record_only|post2023",
  status_norm
)]
registry[, status_known := is.finite(first_record_year)]
registry[, registry_valid := status_never | status_post2023 | (status_known & !status_unknown)]

panel[, c("first_record_year", "coverage_status", "timing_status") := NULL]
panel <- merge(panel, registry, by = "city_key", all.x = TRUE, sort = FALSE)
setorder(panel, city_key, year)

# A first substantive R record in year s creates the lagged R state beginning
# in s + 1.  The row-level state is retained solely to reject contradictions;
# it is never used to turn uncertified cities into never-treated controls.
panel[, g_registry := ifelse(
  is.finite(first_record_year),
  first_record_year + 1,
  NA_real_
)]
panel[, state_first_g := {
  z <- year[!is.na(lag_R) & lag_R == 1L]
  if (length(z)) min(z) else NA_real_
}, by = city_key]
panel[, state_any_treated := is.finite(state_first_g)]
panel[, state_timing_mismatch := (
  is.finite(g_registry) &
    is.finite(state_first_g) &
    state_first_g < g_registry
)]
panel[, internal_gap := {
  onset <- state_first_g[[1L]]
  if (!is.finite(onset)) {
    FALSE
  } else {
    any(year >= onset & !is.na(lag_R) & lag_R != 1L)
  }
}, by = city_key]
panel[, history_ok := !internal_gap & !state_timing_mismatch]
panel[, g := g_registry]
panel[is.na(g) & status_post2023 %in% TRUE, g := Inf]
panel[is.na(g) & state_any_treated %in% TRUE, g := state_first_g]
panel[is.na(g) & status_never %in% TRUE, g := 0]
panel[, legal_policy := (
  registry_present %in% TRUE &
    registry_valid %in% TRUE &
    history_ok %in% TRUE &
    !is.na(g)
)]
panel[, bjs_own_untreated := any(
  (g == 0 | is.infinite(g) | year < g) & !is.na(g),
  na.rm = TRUE
), by = city_key]
panel[, cs_estimator_ok := legal_policy]
panel[, bjs_estimator_ok := legal_policy & bjs_own_untreated]

city_keys <- sort(unique(panel$city_key))
panel[, city_id := as.integer(match(city_key, city_keys))]

make_estimator_data <- function(x, outcome, eligibility) {
  y <- x[eligibility %in% TRUE & is.finite(get(outcome)),
         .(city_id, year, g, y = as.numeric(get(outcome)))]
  if (!nrow(y)) {
    stop("No finite ", outcome, " observations remain for this estimator.", call. = FALSE)
  }
  if (anyDuplicated(y[, .(city_id, year)])) {
    stop("Duplicate estimator city-year rows after timing selection.", call. = FALSE)
  }
  y
}

estimate_cs <- function(data) {
  fit_try <- safe_try(did::att_gt(
    yname = "y",
    tname = "year",
    idname = "city_id",
    gname = "g",
    xformla = ~1,
    data = data,
    panel = TRUE,
    allow_unbalanced_panel = TRUE,
    control_group = "notyettreated",
    anticipation = 0,
    alp = 0.05,
    bstrap = TRUE,
    cband = FALSE,
    biters = 1000,
    clustervars = "city_id",
    est_method = "dr",
    base_period = "varying",
    faster_mode = TRUE,
    print_details = FALSE,
    compute_inffunc = TRUE
  ))
  if (inherits(fit_try$value, "estimator_error")) {
    retry <- safe_try(did::att_gt(
      yname = "y",
      tname = "year",
      idname = "city_id",
      gname = "g",
      xformla = ~1,
      data = data,
      panel = TRUE,
      allow_unbalanced_panel = TRUE,
      control_group = "notyettreated",
      anticipation = 0,
      alp = 0.05,
      bstrap = TRUE,
      cband = FALSE,
      biters = 1000,
      clustervars = "city_id",
      est_method = "dr",
      base_period = "varying",
      faster_mode = FALSE,
      print_details = FALSE,
      compute_inffunc = TRUE
    ))
    fit_try <- retry
  }
  if (inherits(fit_try$value, "estimator_error")) {
    stop("Callaway-Sant'Anna estimation failed: ", fit_try$value$message, call. = FALSE)
  }

  simple_try <- safe_try(did::aggte(
    fit_try$value,
    type = "simple",
    na.rm = TRUE,
    bstrap = TRUE,
    biters = 1000,
    cband = FALSE,
    alp = 0.05
  ))
  if (inherits(simple_try$value, "estimator_error")) {
    stop(
      "Callaway-Sant'Anna simple aggregation failed: ",
      simple_try$value$message,
      call. = FALSE
    )
  }

  simple <- simple_try$value
  critical_value <- if (
    !is.null(simple$crit.val) &&
      length(simple$crit.val) &&
      is.finite(as.numeric(simple$crit.val[[1L]]))
  ) {
    as.numeric(simple$crit.val[[1L]])
  } else {
    1.96
  }
  ci_row(
    as.numeric(simple$overall.att[[1L]]),
    as.numeric(simple$overall.se[[1L]]),
    critical_value
  )
}

estimate_bjs <- function(data) {
  fit_try <- safe_try(didimputation::did_imputation(
    data = data,
    yname = "y",
    gname = "g",
    tname = "year",
    idname = "city_id",
    first_stage = "0 | city_id + year",
    horizon = NULL,
    pretrends = NULL,
    cluster_var = "city_id"
  ))
  if (inherits(fit_try$value, "estimator_error")) {
    stop("Borusyak-Jaravel-Spiess estimation failed: ", fit_try$value$message, call. = FALSE)
  }
  result <- as.data.table(fit_try$value)
  if (!nrow(result) || !all(c("estimate", "std.error") %in% names(result))) {
    stop("Borusyak-Jaravel-Spiess returned no static ATT with a standard error.", call. = FALSE)
  }
  ci_row(
    as.numeric(result$estimate[[1L]]),
    as.numeric(result$std.error[[1L]]),
    1.96
  )
}

outcomes <- c(ln_A = "outcome_lnA", ln_N = "outcome_lnN", ln_I = "outcome_lnI")
results <- list()
for (label in names(outcomes)) {
  outcome <- outcomes[[label]]
  cs_data <- make_estimator_data(panel, outcome, panel$cs_estimator_ok)
  bjs_data <- make_estimator_data(panel, outcome, panel$bjs_estimator_ok)
  results[[label]] <- list(
    CS = c(
      estimate_cs(cs_data),
      analysis_rows = nrow(cs_data),
      analysis_cities = uniqueN(cs_data$city_id)
    ),
    BJS = c(
      estimate_bjs(bjs_data),
      analysis_rows = nrow(bjs_data),
      analysis_cities = uniqueN(bjs_data$city_id)
    )
  )
}

summary <- data.table(
  method = c("Callaway–Sant'Anna", "Borusyak–Jaravel–Spiess"),
  policy = "R"
)
for (label in names(outcomes)) {
  summary[, (paste0(label, "_estimate")) := c(
    results[[label]]$CS[["estimate"]],
    results[[label]]$BJS[["estimate"]]
  )]
  summary[, (paste0(label, "_se")) := c(
    results[[label]]$CS[["se"]],
    results[[label]]$BJS[["se"]]
  )]
  summary[, (paste0(label, "_ci_low")) := c(
    results[[label]]$CS[["ci_low"]],
    results[[label]]$BJS[["ci_low"]]
  )]
  summary[, (paste0(label, "_ci_high")) := c(
    results[[label]]$CS[["ci_high"]],
    results[[label]]$BJS[["ci_high"]]
  )]
  summary[, (paste0(label, "_analysis_rows")) := c(
    results[[label]]$CS[["analysis_rows"]],
    results[[label]]$BJS[["analysis_rows"]]
  )]
  summary[, (paste0(label, "_analysis_cities")) := c(
    results[[label]]$CS[["analysis_cities"]],
    results[[label]]$BJS[["analysis_cities"]]
  )]
}

fwrite(summary, output_path, bom = TRUE)
message(
  "Wrote two Table S19 timing rows to ", output_path,
  " (cli shutdown guard applied: ", cli_shutdown_guard, ")."
)
