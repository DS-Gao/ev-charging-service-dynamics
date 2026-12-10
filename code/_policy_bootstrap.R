#!/usr/bin/env Rscript

# Recompute the non-staggered policy-association diagnostics used by Tables
# S18 and S19.  This helper deliberately has a narrow public-data boundary:
# it reads only data/policy_model_input.csv in this repository and writes
# aggregate coefficient/diagnostic tables beneath the supplied
# output directory.  The Callaway--Sant'Anna and Borusyak--Jaravel--Spiess
# estimators live in _policy_timing.R, rather than in this file.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop(
    "Use python code/policy_association.py to supply the output directory and Webb draws.",
    call. = FALSE
  )
}

repository_root <- function() {
  full_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", full_args, value = TRUE)
  if (!length(file_arg)) {
    stop("Cannot locate _policy_bootstrap.R.", call. = FALSE)
  }
  normalizePath(
    file.path(dirname(sub("^--file=", "", file_arg[[1L]])), ".."),
    winslash = "/",
    mustWork = TRUE
  )
}

ROOT <- repository_root()
output_dir <- args[[1L]]
if (!grepl("^[A-Za-z]:", output_dir) && !startsWith(output_dir, "/")) {
  output_dir <- file.path(ROOT, output_dir)
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(output_dir, winslash = "/", mustWork = TRUE)
draw_file <- normalizePath(args[[2L]], winslash = "/", mustWork = TRUE)

input_path <- file.path(ROOT, "data", "policy_model_input.csv")
if (!file.exists(input_path)) {
  stop("Missing public policy-model input: ", input_path, call. = FALSE)
}

OUTCOMES <- c(A = "log_A", N = "log_N", I = "log_I")
POLICY_TERMS <- c("R_prev_observed", "S_prev_observed")
BASE_CONTROLS <- c(
  "lag1_B_count_later",
  "weather_temperature",
  "weather_precipitation",
  "weather_wind_speed",
  "weather_relative_humidity"
)
COVID_RAW <- "covid_stringency_source_date_mean"
COVID_SCALED <- "covid_stringency_source_date_mean_per10"
R_FIRST_RECORD <- "first_R_record_year"
RAW_FIRST_TOTAL <- "raw_first_total_positive_year"
WEBB_SUPPORT <- c(
  -sqrt(3 / 2), -1, -sqrt(1 / 2), sqrt(1 / 2), 1, sqrt(3 / 2)
)
WILD_DRAWS <- 9999L
WILD_SEED <- 20261118L
ALPHA <- 0.05

configure_utf8_ctype <- function() {
  current <- tryCatch(
    Sys.getlocale("LC_CTYPE"),
    warning = function(w) "",
    error = function(e) ""
  )
  if (is.character(current) && length(current) == 1L &&
      grepl("UTF-?8", current, ignore.case = TRUE)) {
    return(current)
  }

  # Windows R may start in a legacy code page after a failed inherited
  # C.UTF-8 request.  Prefer its UTF-8 locale spelling before opening the
  # public CSV, whose city and province identifiers are UTF-8 text.
  candidates <- if (.Platform$OS.type == "windows") {
    c(".UTF-8", "UTF-8", "C.UTF-8")
  } else {
    c("C.UTF-8", "en_US.UTF-8", "UTF-8")
  }
  for (candidate in candidates) {
    updated <- suppressWarnings(tryCatch(
      Sys.setlocale("LC_CTYPE", candidate),
      error = function(e) NA_character_
    ))
    if (is.character(updated) && length(updated) == 1L && !is.na(updated) &&
        grepl("UTF-?8", updated, ignore.case = TRUE)) {
      return(updated)
    }
  }
  current
}

INPUT_LC_CTYPE <- configure_utf8_ctype()

read_public_csv <- function(path) {
  # Read and mark the bytes as UTF-8 directly.  ``UTF-8-BOM`` is not a
  # portable R encoding alias and can corrupt a no-BOM UTF-8 file on Windows.
  connection <- file(path, open = "rt", encoding = "UTF-8")
  on.exit(close(connection), add = TRUE)
  lines <- readLines(connection, warn = FALSE, encoding = "UTF-8")
  if (!length(lines)) stop("Public policy-model input is empty.", call. = FALSE)
  lines[[1L]] <- sub("^\\ufeff", "", lines[[1L]])
  Encoding(lines) <- "UTF-8"
  text <- paste(lines, collapse = "\n")
  Encoding(text) <- "UTF-8"
  frame <- utils::read.csv(
    text = text,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
  if (ncol(frame)) names(frame)[[1L]] <- sub("^\\ufeff", "", names(frame)[[1L]])
  if (nrow(frame) != 325L) {
    stop(
      "Public policy-model input was not decoded into the expected 325 rows; ",
      "verify that the active R runtime can use a UTF-8 LC_CTYPE.",
      call. = FALSE
    )
  }
  frame
}

write_public_csv <- function(frame, name) {
  path <- file.path(output_dir, name)
  write.csv(frame, path, row.names = FALSE, na = "", fileEncoding = "UTF-8")
  invisible(path)
}

as_flag <- function(x) {
  if (is.logical(x)) {
    return(!is.na(x) & x)
  }
  tolower(trimws(as.character(x))) %in% c("1", "true", "t", "yes", "y", "complete", "observed")
}

as_num <- function(x) suppressWarnings(as.numeric(x))

require_columns <- function(frame, fields, object_name) {
  absent <- setdiff(fields, names(frame))
  if (length(absent)) {
    stop(object_name, " is missing required column(s): ", paste(absent, collapse = ", "), call. = FALSE)
  }
}

rbind_frames <- function(items) {
  items <- Filter(function(x) !is.null(x) && nrow(x) > 0L, items)
  if (!length(items)) return(data.frame())
  do.call(rbind, items)
}

prepare_input <- function(frame) {
  required <- c(
    "analysis_row_id", "city_key", "city", "province", "year",
    unname(OUTCOMES), POLICY_TERMS, BASE_CONTROLS, COVID_RAW,
    "covid_exposure_complete", "covid_model_eligible",
    R_FIRST_RECORD, "R_coverage_status", "R_timing_status", RAW_FIRST_TOTAL
  )
  require_columns(frame, required, "policy_model_input.csv")

  numeric_fields <- c("year", unname(OUTCOMES), POLICY_TERMS, BASE_CONTROLS,
                      COVID_RAW, R_FIRST_RECORD, RAW_FIRST_TOTAL)
  for (field in numeric_fields) frame[[field]] <- as_num(frame[[field]])
  frame$city_key <- as.character(frame$city_key)
  frame$city <- as.character(frame$city)
  frame$province <- as.character(frame$province)
  frame$analysis_row_id <- as.character(frame$analysis_row_id)

  # A registry first-record year is necessarily absent for certified no-record
  # cities and for post-2023-only records.  It is not an outcome or baseline
  # covariate and therefore must not shrink the 325-row Table S18/S19 sample.
  # The placebo routine below requires it only for the ten observed R
  # switchers that it actually shifts.
  complete_fields <- c(unname(OUTCOMES), POLICY_TERMS, BASE_CONTROLS, COVID_RAW,
                       RAW_FIRST_TOTAL)
  complete <- stats::complete.cases(frame[, complete_fields, drop = FALSE])
  finite <- apply(frame[, complete_fields, drop = FALSE], 1L, function(x) all(is.finite(x)))
  eligible <- as_flag(frame$covid_exposure_complete) & as_flag(frame$covid_model_eligible)
  keep <- complete & finite & eligible
  frame <- frame[keep, , drop = FALSE]
  if (!nrow(frame)) stop("No complete, eligible public policy-model rows remain.", call. = FALSE)
  if (anyDuplicated(frame[, c("city_key", "year"), drop = FALSE])) {
    stop("The public policy-model input is not unique on city_key-year.", call. = FALSE)
  }
  frame <- frame[order(frame$city_key, frame$year, frame$analysis_row_id), , drop = FALSE]
  rownames(frame) <- NULL
  frame
}

make_design <- function(frame, spec_id, include_network_age = FALSE) {
  if (!spec_id %in% c("C0", "C1")) stop("Unknown specification: ", spec_id, call. = FALSE)
  regressors <- c(POLICY_TERMS, BASE_CONTROLS)
  work <- frame
  if (identical(spec_id, "C1")) {
    work[[COVID_SCALED]] <- work[[COVID_RAW]] / 10
    regressors <- c(regressors, COVID_SCALED)
  }
  if (include_network_age) {
    regressors <- c(regressors, "network_age_0", "network_age_1", "network_age_2", "network_age_3")
  }
  require_columns(work, regressors, "model frame")

  blocks <- list(matrix(1, nrow = nrow(work), ncol = 1L,
                        dimnames = list(NULL, "Intercept")))
  for (field in regressors) {
    blocks[[length(blocks) + 1L]] <- matrix(
      as_num(work[[field]]), ncol = 1L, dimnames = list(NULL, field)
    )
  }
  city_levels <- sort(unique(work$city_key))
  year_levels <- sort(unique(work$year))
  for (level in city_levels[-1L]) {
    blocks[[length(blocks) + 1L]] <- matrix(
      as.numeric(work$city_key == level), ncol = 1L,
      dimnames = list(NULL, paste0("city_fe:", level))
    )
  }
  for (level in year_levels[-1L]) {
    blocks[[length(blocks) + 1L]] <- matrix(
      as.numeric(work$year == level), ncol = 1L,
      dimnames = list(NULL, paste0("year_fe:", level))
    )
  }
  X <- do.call(cbind, blocks)
  storage.mode(X) <- "double"
  list(X = X, names = colnames(X), frame = work, regressors = regressors)
}

clustered_ols <- function(frame, spec_id, outcome, include_network_age = FALSE) {
  design <- make_design(frame, spec_id, include_network_age = include_network_age)
  X <- design$X
  y_field <- OUTCOMES[[outcome]]
  y <- as_num(design$frame[[y_field]])
  if (any(!is.finite(y)) || any(!is.finite(X))) stop("Non-finite model input.", call. = FALSE)
  qrx <- qr(X, tol = 1e-10)
  rank <- qrx$rank
  k <- ncol(X)
  if (rank != k) {
    stop("Model design is rank deficient: rank=", rank, ", columns=", k, call. = FALSE)
  }
  beta <- as.numeric(qr.coef(qrx, y))
  names(beta) <- design$names
  residual <- as.numeric(y - X %*% beta)
  A <- crossprod(X)
  Ainv <- solve(A)
  clusters <- as.character(design$frame$province)
  labels <- sort(enc2utf8(unique(clusters)), method = "radix")
  gp <- length(labels)
  n <- nrow(X)
  if (gp <= 1L || n <= rank) stop("Invalid clustered-CR1 dimensions.", call. = FALSE)
  score_by_cluster <- matrix(NA_real_, nrow = gp, ncol = k,
                             dimnames = list(labels, design$names))
  xxs <- vector("list", gp)
  cluster_indices <- vector("list", gp)
  meat <- matrix(0, nrow = k, ncol = k)
  for (g in seq_along(labels)) {
    idx <- which(clusters == labels[[g]])
    cluster_indices[[g]] <- idx
    Xg <- X[idx, , drop = FALSE]
    sg <- as.numeric(crossprod(Xg, residual[idx]))
    score_by_cluster[g, ] <- sg
    xxs[[g]] <- crossprod(Xg)
    meat <- meat + tcrossprod(sg)
  }
  cr1 <- (gp / (gp - 1)) * ((n - 1) / (n - rank))
  covariance <- cr1 * Ainv %*% meat %*% Ainv
  covariance <- (covariance + t(covariance)) / 2
  se <- sqrt(pmax(diag(covariance), 0))
  df <- gp - 1L
  t_stat <- beta / se
  p_value <- 2 * stats::pt(-abs(t_stat), df = df)
  critical <- stats::qt(0.975, df = df)
  list(
    X = X, y = y, beta = beta, residual = residual, A = A, Ainv = Ainv,
    covariance = covariance, se = se, t_stat = t_stat, p_value = p_value,
    ci_low = beta - critical * se, ci_high = beta + critical * se,
    names = design$names, frame = design$frame, clusters = clusters,
    labels = labels, cluster_indices = cluster_indices, score_by_cluster = score_by_cluster,
    xxs = xxs, n = n, city_count = length(unique(design$frame$city_key)),
    year_count = length(unique(design$frame$year)), gp = gp, rank = rank,
    k = k, df = df, cr1 = cr1, spec_id = spec_id, outcome = outcome,
    include_network_age = include_network_age
  )
}

result_rows <- function(fit, terms, analysis, variant = "original") {
  indices <- match(terms, fit$names)
  indices <- indices[!is.na(indices)]
  if (!length(indices)) return(data.frame())
  data.frame(
    analysis = analysis,
    variant = variant,
    spec_id = fit$spec_id,
    outcome = fit$outcome,
    outcome_column = OUTCOMES[[fit$outcome]],
    term = fit$names[indices],
    estimate = unname(fit$beta[indices]),
    se = unname(fit$se[indices]),
    t_stat = unname(fit$t_stat[indices]),
    p_value_cr1 = unname(fit$p_value[indices]),
    ci_low_cr1 = unname(fit$ci_low[indices]),
    ci_high_cr1 = unname(fit$ci_high[indices]),
    n = fit$n,
    city_count = fit$city_count,
    province_clusters = fit$gp,
    year_count = fit$year_count,
    K = fit$k,
    rank = fit$rank,
    df = fit$df,
    cr1_correction = fit$cr1,
    fixed_effects = "city FE + calendar-year FE",
    cluster_level = "province",
    covariance_method = "OLS CR1: (G/(G-1))*((n-1)/(n-K)); t(G-1)",
    stringsAsFactors = FALSE
  )
}

fit_grid <- function(frame, analysis, include_network_age = FALSE,
                     specs = c("C0", "C1"), terms = POLICY_TERMS,
                     variant = "original") {
  fits <- list()
  rows <- list()
  for (spec_id in specs) {
    for (outcome in names(OUTCOMES)) {
      fit <- clustered_ols(frame, spec_id, outcome, include_network_age = include_network_age)
      key <- paste(spec_id, outcome, sep = "__")
      fits[[key]] <- fit
      rows[[length(rows) + 1L]] <- result_rows(fit, terms, analysis, variant)
    }
  }
  list(fits = fits, rows = rbind_frames(rows))
}

make_webb_draws <- function(gp) {
  n <- WILD_DRAWS * gp
  indices <- as.integer(readBin(draw_file, what = "raw", n = n))
  if (length(indices) != n || any(indices >= length(WEBB_SUPPORT))) {
    stop("The Webb draw file does not cover this model's province clusters.", call. = FALSE)
  }
  matrix(WEBB_SUPPORT[indices + 1L], nrow = WILD_DRAWS, ncol = gp, byrow = TRUE)
}

coordinate_path <- function(fit, term, draws) {
  j <- match(term, fit$names)
  if (is.na(j)) stop("Focal term is absent from model: ", term, call. = FALSE)
  if (ncol(draws) != fit$gp) stop("Wild draw matrix does not match province support.", call. = FALSE)
  q <- fit$Ainv[, j]
  se_observed <- sqrt(max(fit$cr1 * sum((fit$score_by_cluster %*% q)^2), 0))
  if (!is.finite(se_observed) || se_observed <= 0) stop("Non-finite focal CR1 standard error.", call. = FALSE)
  a <- q / fit$Ainv[j, j]
  s0 <- fit$score_by_cluster
  D <- do.call(rbind, lapply(fit$xxs, function(xx) as.numeric(xx %*% a)))
  H <- do.call(rbind, lapply(fit$xxs, function(xx) as.numeric(xx %*% q)))
  q_s0 <- as.numeric(s0 %*% q)
  q_d <- as.numeric(D %*% q)
  P0 <- s0 %*% fit$Ainv %*% t(H)
  P1 <- D %*% fit$Ainv %*% t(H)
  zq0 <- sweep(draws, 2L, q_s0, "*") - draws %*% P0
  zq1 <- sweep(draws, 2L, q_d, "*") - draws %*% P1
  list(
    beta_j = unname(fit$beta[[j]]), se_observed = se_observed,
    correction = fit$cr1, delta0 = as.numeric(draws %*% q_s0),
    delta1 = as.numeric(draws %*% q_d), variance0 = rowSums(zq0^2),
    variance1 = rowSums(zq0 * zq1), variance2 = rowSums(zq1^2),
    draws = nrow(draws), term = term, fit = fit
  )
}

wild_p_at_null <- function(path, null_value = 0) {
  c_value <- path$beta_j - null_value
  variance <- path$correction * (path$variance0 + 2 * path$variance1 * c_value + path$variance2 * c_value^2)
  se_draw <- sqrt(pmax(variance, 0))
  t_draw <- (path$delta0 + c_value * path$delta1) / se_draw
  t_observed <- c_value / path$se_observed
  finite <- is.finite(t_draw) & is.finite(t_observed)
  finite_draws <- sum(finite)
  exceedances <- sum(abs(t_draw[finite]) >= abs(t_observed))
  p_value <- if (finite_draws == path$draws) (exceedances + 1) / (path$draws + 1) else NA_real_
  list(
    null_value = null_value, t_observed = t_observed, p_value = p_value,
    exceedances = exceedances, finite_draws = finite_draws,
    denominator = path$draws + 1L
  )
}

cluster_roots <- function(coefficients) {
  scale <- max(abs(coefficients))
  if (!is.finite(scale) || scale == 0) return(numeric())
  tolerance <- sqrt(.Machine$double.eps) * scale
  degree <- max(which(abs(coefficients) > tolerance)) - 1L
  if (degree < 1L) return(numeric())
  roots <- polyroot(coefficients[seq_len(degree + 1L)])
  real <- Re(roots)[abs(Im(roots)) <= 1e-8 * pmax(1, abs(Re(roots)))]
  if (!length(real)) return(numeric())
  real <- sort(real)
  grouped <- list()
  start <- 1L
  for (i in seq_along(real)) {
    if (i == length(real) || abs(real[[i + 1L]] - real[[i]]) > 1e-8 * max(1, abs(real[[i]]), abs(real[[i + 1L]]))) {
      members <- real[start:i]
      if (length(members) %% 2L == 1L) grouped[[length(grouped) + 1L]] <- mean(members)
      start <- i + 1L
    }
  }
  unlist(grouped, use.names = FALSE)
}

wild_confidence_set <- function(path, alpha = ALPHA) {
  # The draw-wise test inequality has a quartic numerator in c = beta-null.
  # Sweep its real roots rather than relying on a coarse candidate-null grid.
  c0 <- path$delta0^2 * path$se_observed^2
  c1 <- 2 * path$delta0 * path$delta1 * path$se_observed^2
  c2 <- path$delta1^2 * path$se_observed^2 - path$correction * path$variance0
  c3 <- -2 * path$correction * path$variance1
  c4 <- -path$correction * path$variance2
  coefficients <- cbind(c0, c1, c2, c3, c4)
  event_parts <- vector("list", nrow(coefficients))
  all_roots <- numeric()
  for (i in seq_len(nrow(coefficients))) {
    roots <- cluster_roots(coefficients[i, ])
    if (length(roots)) {
      event_parts[[i]] <- data.frame(root = roots, draw = rep.int(i, length(roots)))
      all_roots <- c(all_roots, roots)
    }
  }
  events <- rbind_frames(event_parts)
  if (!nrow(events)) {
    p <- wild_p_at_null(path, path$beta_j)
    accepted <- is.finite(p$p_value) && p$p_value >= alpha
    return(list(
      ci_low = if (accepted) -Inf else NA_real_, ci_high = if (accepted) Inf else NA_real_,
      ci_status = if (accepted) "unbounded_both" else "no_acceptance_region",
      ci_component_count = as.integer(accepted), ci_components = if (accepted) "[-Inf, Inf]" else "",
      ci_method = "quartic-root-interval-vote", root_count = 0L
    ))
  }
  events <- events[order(events$root, events$draw), , drop = FALSE]
  max_root <- max(abs(all_roots))
  tail <- max(1, 2 * max_root + 1)
  left_probe <- -2 * tail
  polynomial_at <- function(c_value) {
    coefficients[, 1L] + coefficients[, 2L] * c_value + coefficients[, 3L] * c_value^2 +
      coefficients[, 4L] * c_value^3 + coefficients[, 5L] * c_value^4
  }
  state <- polynomial_at(left_probe) >= 0
  current_exceedances <- sum(state)
  accepted_intervals <- list()
  lower <- -Inf
  cursor <- 1L
  root_count <- 0L
  while (cursor <= nrow(events)) {
    end <- cursor
    while (end < nrow(events) && abs(events$root[[end + 1L]] - events$root[[cursor]]) <=
           1e-8 * max(1, abs(events$root[[cursor]]), abs(events$root[[end + 1L]]))) {
      end <- end + 1L
    }
    upper <- mean(events$root[cursor:end])
    if ((current_exceedances + 1) / (path$draws + 1) >= alpha) {
      accepted_intervals[[length(accepted_intervals) + 1L]] <- c(lower, upper)
    }
    toggles <- table(events$draw[cursor:end])
    flip <- as.integer(names(toggles)[toggles %% 2L == 1L])
    if (length(flip)) {
      state[flip] <- !state[flip]
      current_exceedances <- sum(state)
    }
    lower <- upper
    root_count <- root_count + (end - cursor + 1L)
    cursor <- end + 1L
  }
  if ((current_exceedances + 1) / (path$draws + 1) >= alpha) {
    accepted_intervals[[length(accepted_intervals) + 1L]] <- c(lower, Inf)
  }
  if (!length(accepted_intervals)) {
    return(list(
      ci_low = NA_real_, ci_high = NA_real_, ci_status = "no_acceptance_region",
      ci_component_count = 0L, ci_components = "", ci_method = "quartic-root-interval-vote",
      root_count = root_count
    ))
  }
  theta_components <- lapply(accepted_intervals, function(interval) {
    c(path$beta_j - interval[[2L]], path$beta_j - interval[[1L]])
  })
  lows <- vapply(theta_components, `[[`, numeric(1L), 1L)
  highs <- vapply(theta_components, `[[`, numeric(1L), 2L)
  ci_low <- if (any(is.infinite(lows) & lows < 0)) -Inf else min(lows)
  ci_high <- if (any(is.infinite(highs) & highs > 0)) Inf else max(highs)
  render_bound <- function(x) if (is.infinite(x)) if (x < 0) "-Inf" else "Inf" else formatC(x, digits = 12L, format = "fg")
  component_text <- paste(vapply(theta_components, function(x) {
    paste0("[", render_bound(x[[1L]]), ", ", render_bound(x[[2L]]), "]")
  }, character(1L)), collapse = "; ")
  list(
    ci_low = ci_low, ci_high = ci_high,
    ci_status = if (length(theta_components) == 1L) "finite" else "disconnected",
    ci_component_count = length(theta_components), ci_components = component_text,
    ci_method = "quartic-root-interval-vote", root_count = root_count
  )
}

wild_row <- function(fit, term, variant, want_ci = FALSE) {
  draws <- make_webb_draws(fit$gp)
  path <- coordinate_path(fit, term, draws)
  p <- wild_p_at_null(path, 0)
  ci <- if (want_ci) wild_confidence_set(path) else list(
    ci_low = NA_real_, ci_high = NA_real_, ci_status = "not_requested",
    ci_component_count = NA_integer_, ci_components = "", ci_method = "not_requested", root_count = NA_integer_
  )
  data.frame(
    variant = variant, spec_id = fit$spec_id, outcome = fit$outcome, term = term,
    estimate = path$beta_j, se = path$se_observed, t_stat = p$t_observed,
    wild_p_value = p$p_value, wild_exceedances = p$exceedances,
    wild_finite_draws = p$finite_draws, wild_p_denominator = p$denominator,
    wild_draws = path$draws, wild_seed = WILD_SEED,
    wild_weight_distribution = "Webb six-point iid (NumPy PCG64)",
    wild_method = "restricted wild cluster bootstrap-t; province clusters",
    ci_low_wild = ci$ci_low, ci_high_wild = ci$ci_high,
    ci_status = ci$ci_status, ci_component_count = ci$ci_component_count,
    ci_components = ci$ci_components, ci_method = ci$ci_method,
    ci_root_count = ci$root_count, n = fit$n, city_count = fit$city_count,
    province_clusters = fit$gp, K = fit$k, rank = fit$rank, df = fit$df,
    cr1_correction = fit$cr1, stringsAsFactors = FALSE
  )
}

attach_network_age <- function(frame) {
  if (any(!is.finite(frame[[RAW_FIRST_TOTAL]]))) stop("Missing raw first-total year.", call. = FALSE)
  out <- frame
  out$network_age <- out$year - out[[RAW_FIRST_TOTAL]]
  for (age in 0:3) out[[paste0("network_age_", age)]] <- as.numeric(out$network_age == age)
  out
}

switcher_keys <- function(frame, term) {
  lows <- tapply(frame[[term]], frame$city_key, min)
  highs <- tapply(frame[[term]], frame$city_key, max)
  sort(names(lows)[lows < 1 & highs >= 1])
}

leave_one_out <- function(frame, focal_term = POLICY_TERMS[[1L]]) {
  cities <- switcher_keys(frame, focal_term)
  rows <- list()
  for (city_key in cities) {
    kept <- frame[frame$city_key != city_key, , drop = FALSE]
    for (spec_id in c("C0", "C1")) {
      for (outcome in names(OUTCOMES)) {
        fit <- clustered_ols(kept, spec_id, outcome)
        one <- result_rows(fit, POLICY_TERMS, "leave_one_R_switcher_out")
        one$focal_city_key <- city_key
        one$focal_city <- frame$city[match(city_key, frame$city_key)]
        one$focal_province <- frame$province[match(city_key, frame$city_key)]
        one$focal_term <- focal_term
        one$term_role <- ifelse(one$term == focal_term, "focal", "other_policy")
        rows[[length(rows) + 1L]] <- one
      }
    }
  }
  detail <- rbind_frames(rows)
  keys <- unique(detail[, c("spec_id", "outcome", "term", "term_role"), drop = FALSE])
  summary_rows <- lapply(seq_len(nrow(keys)), function(i) {
    key <- keys[i, , drop = FALSE]
    sub <- detail[detail$spec_id == key$spec_id & detail$outcome == key$outcome &
                    detail$term == key$term & detail$term_role == key$term_role, , drop = FALSE]
    data.frame(
      spec_id = key$spec_id, outcome = key$outcome, term = key$term, term_role = key$term_role,
      refits = length(unique(sub$focal_city_key)), estimate_min = min(sub$estimate),
      estimate_median = stats::median(sub$estimate), estimate_max = max(sub$estimate),
      se_median = stats::median(sub$se), n_min = min(sub$n), n_max = max(sub$n),
      city_count_min = min(sub$city_count), city_count_max = max(sub$city_count),
      province_clusters_min = min(sub$province_clusters), province_clusters_max = max(sub$province_clusters),
      stringsAsFactors = FALSE
    )
  })
  list(detail = detail, summary = rbind_frames(summary_rows), switchers = cities)
}

shift_R_onset <- function(frame, advance_years, focal_cities) {
  if (!advance_years %in% c(1, 2)) stop("advance_years must be 1 or 2.", call. = FALSE)
  out <- frame
  audit <- list()
  for (city_key in focal_cities) {
    row <- out[out$city_key == city_key, , drop = FALSE]
    first_record <- unique(row[[R_FIRST_RECORD]])
    if (length(first_record) != 1L || !is.finite(first_record)) {
      stop("A switching R city lacks one valid first_R_record_year: ", city_key, call. = FALSE)
    }
    original_g <- first_record + 1
    shifted_g <- original_g - advance_years
    idx <- out$city_key == city_key
    prior_s <- out$S_prev_observed[idx]
    out$R_prev_observed[idx] <- as.numeric(out$year[idx] >= shifted_g)
    audit[[length(audit) + 1L]] <- data.frame(
      city_key = city_key, original_exposure_year = original_g, shifted_exposure_year = shifted_g,
      advance_years = advance_years, changed_R_rows = sum(idx & frame$R_prev_observed != out$R_prev_observed),
      post_original_onset_rows_retained = sum(idx & out$year >= original_g),
      S_unchanged = identical(as.numeric(out$S_prev_observed[idx]), as.numeric(prior_s)),
      stringsAsFactors = FALSE
    )
  }
  list(frame = out, audit = rbind_frames(audit))
}

make_timing_row <- function(diagnostic, outcome, estimate = NA_real_, ci_low = NA_real_, ci_high = NA_real_,
                            p_value = NA_real_, wild_p_value = NA_real_, estimate_min = NA_real_, estimate_max = NA_real_,
                            n = NA_real_, city_count = NA_real_, province_clusters = NA_real_, K = NA_real_, rank = NA_real_,
                            source = "") {
  data.frame(
    diagnostic = diagnostic, outcome = outcome, estimate = estimate,
    ci_low = ci_low, ci_high = ci_high, p_value = p_value, wild_p_value = wild_p_value,
    estimate_min = estimate_min, estimate_max = estimate_max, n = n,
    city_count = city_count, province_clusters = province_clusters, K = K, rank = rank,
    source = source, stringsAsFactors = FALSE
  )
}

input <- prepare_input(read_public_csv(input_path))
if (nrow(input) != 325L || length(unique(input$city_key)) != 94L) {
  stop("Unexpected public policy-sample support; expected 325 rows and 94 cities.", call. = FALSE)
}

# S18: the original annual policy specification under C0 and C1.
baseline_terms <- c(POLICY_TERMS, "lag1_B_count_later", COVID_SCALED)
baseline <- fit_grid(input, "annual_policy_baseline", terms = baseline_terms)
write_public_csv(baseline$rows, "policy_baseline.csv")

# S19 baseline inference: C1, R, all three outcomes, restricted Webb WCR-t.
baseline_wild_rows <- list()
for (outcome in names(OUTCOMES)) {
  fit <- baseline$fits[[paste("C1", outcome, sep = "__")]]
  baseline_wild_rows[[length(baseline_wild_rows) + 1L]] <- wild_row(fit, POLICY_TERMS[[1L]], "baseline_C1", want_ci = TRUE)
}
baseline_wild <- rbind_frames(baseline_wild_rows)

# S19 leave-one-switching-R-city-out check.  R and S remain jointly estimated.
loo <- leave_one_out(input)
write_public_csv(loo$detail, "policy_leave_one_R_switcher_out.csv")
write_public_csv(loo$summary, "policy_leave_one_R_switcher_summary.csv")

# S19 network-age diagnostics.  The facility onset is the supplied raw annual
# Total-positive first year, not a proxy based on recorded activity.
with_age <- attach_network_age(input)
network <- fit_grid(with_age, "network_age_indicators", include_network_age = TRUE,
                    terms = POLICY_TERMS)
write_public_csv(network$rows, "policy_network_age.csv")
network_wild_rows <- list()
for (outcome in names(OUTCOMES)) {
  fit <- network$fits[[paste("C1", outcome, sep = "__")]]
  network_wild_rows[[length(network_wild_rows) + 1L]] <- wild_row(fit, POLICY_TERMS[[1L]], "network_age_C1", want_ci = FALSE)
}
network_wild <- rbind_frames(network_wild_rows)

age2_frame <- with_age[with_age$network_age >= 2, , drop = FALSE]
if (nrow(age2_frame) != 161L || length(unique(age2_frame$city_key)) != 55L || length(unique(age2_frame$province)) != 21L) {
  stop("Unexpected raw-facility-age>=2 support; expected 161 rows, 55 cities, 21 provinces.", call. = FALSE)
}
age2 <- fit_grid(age2_frame, "facility_age_ge2", terms = POLICY_TERMS)
write_public_csv(age2$rows, "policy_facility_age_ge2.csv")
age2_wild_rows <- list()
for (outcome in names(OUTCOMES)) {
  fit <- age2$fits[[paste("C1", outcome, sep = "__")]]
  age2_wild_rows[[length(age2_wild_rows) + 1L]] <- wild_row(fit, POLICY_TERMS[[1L]], "facility_age_ge2_C1", want_ci = FALSE)
}
age2_wild <- rbind_frames(age2_wild_rows)

# S19 placebo: advance the onset of all actual R switchers, jointly preserving
# S, every non-switcher, and all observed post-onset rows.
r_switchers <- switcher_keys(input, POLICY_TERMS[[1L]])
if (length(r_switchers) != 10L) stop("Expected ten R switching cities.", call. = FALSE)
placebo_rows <- list()
placebo_audits <- list()
for (advance in c(1L, 2L)) {
  shifted <- shift_R_onset(input, advance, r_switchers)
  fits <- fit_grid(shifted$frame, paste0("R_onset_advanced_", advance, "y"), terms = POLICY_TERMS)
  rows <- fits$rows
  rows$advance_years <- advance
  rows$focal_switcher_count <- length(r_switchers)
  rows$focal_city_keys <- paste(r_switchers, collapse = ";")
  rows$true_onset_rule <- "first_R_record_year + 1"
  rows$term_role <- ifelse(rows$term == POLICY_TERMS[[1L]], "focal", "other_policy")
  placebo_rows[[length(placebo_rows) + 1L]] <- rows
  placebo_audits[[length(placebo_audits) + 1L]] <- shifted$audit
}
placebo <- rbind_frames(placebo_rows)
placebo_audit <- rbind_frames(placebo_audits)
write_public_csv(placebo, "policy_R_onset_placebo.csv")
write_public_csv(placebo_audit, "policy_R_onset_placebo_audit.csv")

wild <- rbind_frames(list(baseline_wild, network_wild, age2_wild))
write_public_csv(wild, "policy_R_wild_bootstrap.csv")

# Compact non-staggered S19 handoff.  _policy_timing.R appends the two
# staggered-estimator rows when the Python entry point coordinates both helpers.
timing_rows <- list()
for (outcome in names(OUTCOMES)) {
  b <- baseline_wild[baseline_wild$outcome == outcome, , drop = FALSE]
  timing_rows[[length(timing_rows) + 1L]] <- make_timing_row(
    "Baseline annual model", outcome, b$estimate, b$ci_low_wild, b$ci_high_wild,
    b$wild_p_value, b$wild_p_value, n = b$n, city_count = b$city_count,
    province_clusters = b$province_clusters, K = b$K, rank = b$rank,
    source = "C1; restricted Webb wild-cluster bootstrap-t"
  )
  l <- loo$summary[loo$summary$spec_id == "C1" & loo$summary$outcome == outcome &
                     loo$summary$term == POLICY_TERMS[[1L]] & loo$summary$term_role == "focal", , drop = FALSE]
  timing_rows[[length(timing_rows) + 1L]] <- make_timing_row(
    "Leave one switching R city out", outcome, estimate_min = l$estimate_min,
    estimate_max = l$estimate_max, n = l$n_max, city_count = l$city_count_max,
    province_clusters = l$province_clusters_max, source = "C1; ten R switcher refits"
  )
  nrow <- network_wild[network_wild$outcome == outcome, , drop = FALSE]
  timing_rows[[length(timing_rows) + 1L]] <- make_timing_row(
    "Network-age indicators", outcome, nrow$estimate, p_value = nrow$wild_p_value,
    wild_p_value = nrow$wild_p_value, n = nrow$n, city_count = nrow$city_count,
    province_clusters = nrow$province_clusters, K = nrow$K, rank = nrow$rank,
    source = "C1; four common raw-facility-age indicators"
  )
  arow <- age2_wild[age2_wild$outcome == outcome, , drop = FALSE]
  timing_rows[[length(timing_rows) + 1L]] <- make_timing_row(
    "Raw facility age >= 2 years", outcome, arow$estimate, p_value = arow$wild_p_value,
    wild_p_value = arow$wild_p_value, n = arow$n, city_count = arow$city_count,
    province_clusters = arow$province_clusters, K = arow$K, rank = arow$rank,
    source = "C1; raw facility age restriction"
  )
  for (advance in c(1L, 2L)) {
    p <- placebo[placebo$spec_id == "C1" & placebo$outcome == outcome &
                   placebo$term == POLICY_TERMS[[1L]] & placebo$advance_years == advance, , drop = FALSE]
    timing_rows[[length(timing_rows) + 1L]] <- make_timing_row(
      paste0("Placebo: R onset advanced ", advance, " year", if (advance == 1L) "" else "s"),
      outcome, p$estimate, p$ci_low_cr1, p$ci_high_cr1, p$p_value_cr1,
      n = p$n, city_count = p$city_count, province_clusters = p$province_clusters,
      K = p$K, rank = p$rank,
      source = "C1; all R switchers shifted from first R record + 1"
    )
  }
}
timing_nonstaggered <- rbind_frames(timing_rows)
write_public_csv(timing_nonstaggered, "policy_S19_nonstaggered.csv")

metadata <- data.frame(
  key = c(
    "input", "input_rows_used", "input_cities", "input_province_clusters", "R_switching_cities",
    "network_age_support", "wild_draws", "wild_seed", "wild_weight_distribution",
    "wild_method", "bootstrap_dependencies", "staggered_estimators"
  ),
  value = c(
    "data/policy_model_input.csv", nrow(input), length(unique(input$city_key)),
    length(unique(input$province)), length(r_switchers), "161 rows; 55 cities; 21 provinces",
    WILD_DRAWS, WILD_SEED, "Webb six-point iid (NumPy PCG64)",
    "Restricted WCR bootstrap-t with province CR1; exact quartic-root confidence-set inversion for baseline",
    "base R stats and NumPy PCG64 draws", "delegated to _policy_timing.R"
  ),
  stringsAsFactors = FALSE
)
write_public_csv(metadata, "policy_bootstrap_metadata.csv")

message("Wrote non-staggered policy diagnostics to ", output_dir)
