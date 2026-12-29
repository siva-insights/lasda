# LASDA test library for R (written and tested by LASDA; do not change).
#
# lasda_test(hypothesis_id, model, data, outcome = ..., predictors = c(...), ...) runs one hypothesis test, records the
# main result FIRST (record_result), runs the requested robustness checks of the same quantity (record_robustness), and
# saves a table "<id>_model" and, where it helps, a figure "<id>_plot". It is sourced by the analysis script, so it uses
# the script's helpers: record_result, record_robustness, save_table, save_figure, SEED. Needs base R plus MASS and
# nlme, which come with every R installation.

LASDA_MODELS <- c(ols = "OLS regression", logit = "Logistic regression", ordinal = "Ordinal logistic regression",
  poisson = "Poisson regression", negbin = "Negative binomial regression", ttest = "Welch t-test",
  paired_ttest = "Paired t-test", anova = "One-way ANOVA", chisq = "Chi-square test of independence",
  correlation = "Pearson correlation", spearman = "Spearman correlation", mannwhitney = "Mann-Whitney U test",
  kruskal = "Kruskal-Wallis test", mixed = "Linear mixed model", mediation = "Mediation analysis",
  process = "Mediation and moderation (PROCESS)")

# ---------- small helpers ----------

.lasda_clean <- function(data, cols) {
  cols <- unique(cols[nzchar(cols)])
  missing <- setdiff(cols, names(data))
  if (length(missing)) stop(paste("Not in the data:", paste(missing, collapse = ", ")))
  data[stats::complete.cases(data[cols]), cols, drop = FALSE]
}
.lasda_term <- function(df, v) if (is.numeric(df[[v]])) v else paste0("factor(", v, ")")
.lasda_two <- function(g) {
  lv <- sort(unique(as.character(g[!is.na(g)])))
  if (length(lv) != 2) stop(paste0("needs exactly two groups, found ", length(lv)))
  lv
}
.lasda_binary <- function(y) {
  if (is.numeric(y) && all(unique(stats::na.omit(y)) %in% c(0, 1))) return(list(y = y, one = "1"))
  lv <- .lasda_two(y)
  list(y = as.numeric(as.character(y) == lv[2]), one = lv[2])
}
.lasda_keys <- function(names, predictor, moderator = NULL, curved = FALSE) {
  # The coefficients that carry the hypothesis: one, or one per group of a categorical predictor; a curved effect: the squared term
  if (!is.null(moderator)) {
    hit <- names[grepl(":", names, fixed = TRUE) & grepl(predictor, names, fixed = TRUE) & grepl(moderator, names, fixed = TRUE)]
    if (length(hit)) return(hit)
  }
  if (isTRUE(curved) && .lasda_sq(predictor) %in% names) return(.lasda_sq(predictor))
  hit <- names[names == predictor]
  if (!length(hit)) hit <- names[startsWith(names, paste0("factor(", predictor, ")"))]
  if (!length(hit)) stop(paste("No coefficient for", predictor))
  hit
}
.lasda_key <- function(names, predictor, moderator = NULL) .lasda_keys(names, predictor, moderator)[1]
.lasda_sq <- function(v) paste0("I(", v, "^2)")
.lasda_sq_terms <- function(df, vars, squared) {
  v <- intersect(squared, vars)
  vapply(v[vapply(v, function(x) is.numeric(df[[x]]), TRUE)], .lasda_sq, "")
}
.lasda_curved <- function(squared, predictors, moderator = NULL) length(predictors) > 0 && is.null(moderator) && predictors[1] %in% squared
.lasda_curve_note <- function(b, x) {
  b1 <- if (x %in% names(b)) unname(b[x]) else NA; b2 <- unname(b[.lasda_sq(x)])
  turn <- if (!is.na(b1) && b2 != 0) -b1 / (2 * b2) else NA
  shape <- if (b2 < 0) "levels off / turns down as it grows (inverted U)" else "rises faster / turns up as it grows (U shape)"
  paste0(sprintf("Curved effect of %s: linear term %.4g, squared term %.4g (the hypothesis is decided on the squared term); the effect %s",
                 x, b1, b2, shape), if (!is.na(turn) && is.finite(turn)) sprintf(", turning at %s = %.4g", x, turn) else "", ".")
}
.lasda_level <- function(x, wanted, name = "the variable") {
  # The group the researcher named (spelling and case need not match exactly)
  groups <- unique(as.character(x[!is.na(x)]))
  hit <- groups[groups == as.character(wanted)]
  if (!length(hit)) hit <- groups[tolower(trimws(groups)) == tolower(trimws(as.character(wanted)))]
  if (!length(hit)) stop(sprintf('%s has no group "%s"; its groups are: %s', name, wanted,
                                 paste(utils::head(sort(groups), 12), collapse = ", ")))
  hit[1]
}
.lasda_overall <- function(res, b, V, keys, df, predictor, df2 = NA) {
  # Several groups: one Wald test of all of them together decides the hypothesis (F with df2, else chi-square)
  if (length(keys) < 2) return(res)
  k <- length(keys)
  W <- as.numeric(t(b[keys]) %*% solve(V[keys, keys, drop = FALSE]) %*% b[keys])
  if (!is.na(df2)) { stat <- W / k; p <- stats::pf(stat, k, df2, lower.tail = FALSE); test <- sprintf("F(%d, %.0f)", k, df2) }
  else { stat <- W; p <- stats::pchisq(W, k, lower.tail = FALSE); test <- sprintf("chi-square(%d)", k) }
  ref <- levels(factor(df[[predictor]]))[1]
  res$statistic <- stat; res$p_value <- p; res$df <- if (!is.na(df2)) df2 else k
  res$note <- sprintf("Overall test across the %d groups of %s: %s = %.2f, p %s. The estimate shown is the largest difference from the reference group (%s): %s.",
                      k + 1, predictor, test, stat, if (p < 0.001) "< 0.001" else sprintf("= %.3f", p), ref, res$term)
  res
}
.lasda_sandwich <- function(fit, cluster = NULL) {
  # HC3 (or cluster-robust) covariance: bread %*% meat %*% bread, from the working residuals and weights
  X <- stats::model.matrix(fit)
  glm_fit <- inherits(fit, "glm")
  w <- if (glm_fit) fit$weights else rep(1, nrow(X))
  r <- if (glm_fit) fit$residuals else stats::residuals(fit)
  U <- X * (w * r)
  bread <- if (glm_fit) summary(fit)$cov.unscaled else solve(crossprod(X))
  if (is.null(cluster)) {
    U <- U / (1 - stats::hatvalues(fit))
    meat <- crossprod(U)
  } else {
    Uc <- rowsum(U, cluster)
    G <- nrow(Uc); n <- nrow(X); k <- ncol(X)
    meat <- crossprod(Uc) * (G / (G - 1)) * ((n - 1) / (n - k))
  }
  bread %*% meat %*% bread
}
.lasda_trim <- function(df, cols) {
  keep <- rep(TRUE, nrow(df))
  for (c in cols) {
    x <- df[[c]]
    if (is.numeric(x) && length(unique(x)) > 2 && stats::sd(x) > 0) keep <- keep & abs((x - mean(x)) / stats::sd(x)) <= 3
  }
  df[keep, , drop = FALSE]
}

# ---------- models ----------

.lasda_regression <- function(kind, df, outcome, predictors, controls, moderator, cluster, cov = "classic", squared = c()) {
  terms <- c(vapply(c(predictors, controls), function(v) .lasda_term(df, v), ""), .lasda_sq_terms(df, c(predictors, controls), squared))
  if (!is.null(moderator)) {
    terms <- c(terms, paste0(.lasda_term(df, predictors[1]), ":", .lasda_term(df, moderator)))
    if (!(moderator %in% c(predictors, controls))) terms <- c(terms, .lasda_term(df, moderator))
  }
  f <- stats::as.formula(paste(outcome, "~", if (length(terms)) paste(terms, collapse = " + ") else "1"))
  one <- NULL
  if (kind == "logit") { b <- .lasda_binary(df[[outcome]]); df[[outcome]] <- b$y; one <- b$one }
  fit <- switch(kind, ols = stats::lm(f, df), logit = stats::glm(f, stats::binomial(), df),
                poisson = stats::glm(f, stats::poisson(), df), negbin = MASS::glm.nb(f, df))
  curved <- .lasda_curved(squared, predictors, moderator)
  keys <- .lasda_keys(names(stats::coef(fit)), predictors[1], moderator, curved)
  key <- keys[which.max(abs(stats::coef(fit)[keys]))]
  est <- unname(stats::coef(fit)[key])
  V <- if (cov == "HC3" || !is.null(cluster)) .lasda_sandwich(fit, if (!is.null(cluster)) df[[cluster]] else NULL) else stats::vcov(fit)
  se <- sqrt(V[key, key])
  stat <- est / se
  dfr <- stats::df.residual(fit)
  if (kind == "ols") { p <- 2 * stats::pt(-abs(stat), dfr); crit <- stats::qt(0.975, dfr) }
  else { p <- 2 * stats::pnorm(-abs(stat)); crit <- stats::qnorm(0.975) }
  ses <- sqrt(diag(V))
  table <- data.frame(term = names(stats::coef(fit)), estimate = unname(stats::coef(fit)), std_error = unname(ses),
                      statistic = unname(stats::coef(fit) / ses), stringsAsFactors = FALSE)
  es <- switch(kind, ols = summary(fit)$r.squared, exp(est))
  esn <- switch(kind, ols = "R squared", logit = paste0("odds ratio (outcome = ", one, ")"), "incidence rate ratio")
  res <- list(estimate = est, std_error = se, statistic = stat, p_value = p, ci_lower = est - crit * se, ci_upper = est + crit * se,
              n = stats::nobs(fit), df = dfr, effect_size = es, effect_size_name = esn, term = key, table = table, fit = fit)
  if (curved) res$note <- .lasda_curve_note(stats::coef(fit), predictors[1])
  .lasda_overall(res, stats::coef(fit), V, keys, df, predictors[1], if (kind == "ols") dfr else NA)
}

.lasda_ordinal <- function(df, outcome, predictors, controls, squared = c()) {
  terms <- c(vapply(c(predictors, controls), function(v) .lasda_term(df, v), ""), .lasda_sq_terms(df, c(predictors, controls), squared))
  df[[outcome]] <- factor(df[[outcome]], ordered = TRUE)
  fit <- MASS::polr(stats::as.formula(paste(outcome, "~", paste(terms, collapse = " + "))), df, Hess = TRUE)
  keys <- .lasda_keys(names(stats::coef(fit)), predictors[1], NULL, .lasda_curved(squared, predictors))
  key <- keys[which.max(abs(stats::coef(fit)[keys]))]
  est <- unname(stats::coef(fit)[key]); se <- sqrt(stats::vcov(fit)[key, key])
  res <- list(estimate = est, std_error = se, statistic = est / se, p_value = 2 * stats::pnorm(-abs(est / se)),
              ci_lower = est - 1.96 * se, ci_upper = est + 1.96 * se, n = nrow(df), effect_size = exp(est),
              effect_size_name = "proportional odds ratio", term = key, fit = fit)
  .lasda_overall(res, stats::coef(fit), stats::vcov(fit), keys, df, predictors[1])
}

.lasda_mixed <- function(df, outcome, predictors, controls, moderator, cluster, squared = c()) {
  terms <- c(vapply(c(predictors, controls), function(v) .lasda_term(df, v), ""), .lasda_sq_terms(df, c(predictors, controls), squared))
  if (!is.null(moderator)) terms <- c(terms, paste0(.lasda_term(df, predictors[1]), ":", .lasda_term(df, moderator)))
  fit <- nlme::lme(stats::as.formula(paste(outcome, "~", paste(terms, collapse = " + "))),
                   random = stats::as.formula(paste("~ 1 |", cluster)), data = df, method = "REML")
  tt <- summary(fit)$tTable
  keys <- .lasda_keys(rownames(tt), predictors[1], moderator, .lasda_curved(squared, predictors, moderator))
  key <- keys[which.max(abs(tt[keys, "Value"]))]
  est <- tt[key, "Value"]; se <- tt[key, "Std.Error"]; dfk <- tt[key, "DF"]
  res <- list(estimate = est, std_error = se, statistic = tt[key, "t-value"], p_value = tt[key, "p-value"], df = dfk,
              ci_lower = est - stats::qt(0.975, dfk) * se, ci_upper = est + stats::qt(0.975, dfk) * se, n = nrow(df),
              effect_size_name = paste("random intercept for", cluster), term = key,
              table = data.frame(term = rownames(tt), tt, check.names = FALSE, row.names = NULL), fit = fit)
  .lasda_overall(res, nlme::fixef(fit), stats::vcov(fit), keys, df, predictors[1], dfk)
}

.lasda_ttest <- function(df, outcome, group) {
  lv <- .lasda_two(df[[group]]); a <- df[[outcome]][df[[group]] == lv[1]]; b <- df[[outcome]][df[[group]] == lv[2]]
  t <- stats::t.test(b, a, var.equal = FALSE)
  sp <- sqrt(((length(a) - 1) * stats::var(a) + (length(b) - 1) * stats::var(b)) / (length(a) + length(b) - 2))
  diff <- mean(b) - mean(a)
  list(estimate = diff, std_error = unname(t$stderr), statistic = unname(t$statistic), p_value = t$p.value,
       ci_lower = t$conf.int[1], ci_upper = t$conf.int[2], n = length(a) + length(b), df = unname(t$parameter),
       effect_size = diff / sp, effect_size_name = "Cohen's d", note = paste("mean of", lv[2], "minus mean of", lv[1]))
}
.lasda_mannwhitney <- function(df, outcome, group) {
  lv <- .lasda_two(df[[group]]); a <- df[[outcome]][df[[group]] == lv[1]]; b <- df[[outcome]][df[[group]] == lv[2]]
  w <- stats::wilcox.test(b, a, exact = FALSE)
  list(estimate = stats::median(b) - stats::median(a), statistic = unname(w$statistic), p_value = w$p.value,
       n = length(a) + length(b), effect_size = 2 * unname(w$statistic) / (length(a) * length(b)) - 1,
       effect_size_name = "rank-biserial correlation", note = paste("median of", lv[2], "minus median of", lv[1]))
}
.lasda_paired <- function(df, outcome, second) {
  t <- stats::t.test(df[[second]], df[[outcome]], paired = TRUE)
  d <- df[[second]] - df[[outcome]]
  list(estimate = unname(t$estimate), std_error = unname(t$stderr), statistic = unname(t$statistic), p_value = t$p.value,
       ci_lower = t$conf.int[1], ci_upper = t$conf.int[2], n = nrow(df), df = unname(t$parameter),
       effect_size = mean(d) / stats::sd(d), effect_size_name = "Cohen's dz", note = paste(second, "minus", outcome))
}
.lasda_wilcoxon <- function(df, outcome, second) {
  w <- stats::wilcox.test(df[[second]], df[[outcome]], paired = TRUE, exact = FALSE)
  list(estimate = stats::median(df[[second]] - df[[outcome]]), statistic = unname(w$statistic), p_value = w$p.value,
       n = nrow(df), note = paste("median of", second, "minus", outcome))
}
.lasda_anova <- function(df, outcome, group) {
  s <- summary(stats::aov(stats::as.formula(paste(outcome, "~ factor(", group, ")")), df))[[1]]
  eta <- s[1, "Sum Sq"] / sum(s[, "Sum Sq"])
  list(estimate = eta, statistic = s[1, "F value"], p_value = s[1, "Pr(>F)"], n = nrow(df), df = s[1, "Df"],
       effect_size = eta, effect_size_name = "eta squared", note = "estimate is eta squared (share of variance explained by the groups)",
       table = data.frame(source = c(group, "residuals"), s, check.names = FALSE, row.names = NULL))
}
.lasda_kruskal <- function(df, outcome, group) {
  k <- stats::kruskal.test(df[[outcome]], factor(df[[group]]))
  h <- unname(k$statistic)
  list(estimate = h / (nrow(df) - 1), statistic = h, p_value = k$p.value, n = nrow(df), df = unname(k$parameter),
       effect_size = h / (nrow(df) - 1), effect_size_name = "epsilon squared", note = "estimate is epsilon squared")
}
.lasda_chisq <- function(df, outcome, predictor) {
  tab <- table(df[[predictor]], df[[outcome]])
  ch <- suppressWarnings(stats::chisq.test(tab))
  v <- sqrt(unname(ch$statistic) / (sum(tab) * (min(dim(tab)) - 1)))
  list(estimate = v, statistic = unname(ch$statistic), p_value = ch$p.value, n = sum(tab), df = unname(ch$parameter),
       effect_size = v, effect_size_name = "Cramer's V", note = "estimate is Cramer's V",
       table = as.data.frame.matrix(tab))
}
.lasda_corr <- function(df, x, y, method = "pearson") {
  ct <- suppressWarnings(stats::cor.test(df[[x]], df[[y]], method = method, exact = FALSE))
  r <- unname(ct$estimate); n <- nrow(df)
  se <- if (method == "pearson") 1 / sqrt(n - 3) else 1.06 / sqrt(n - 3)
  list(estimate = r, p_value = ct$p.value, ci_lower = tanh(atanh(r) - 1.96 * se), ci_upper = tanh(atanh(r) + 1.96 * se),
       n = n, df = n - 2, effect_size = r, effect_size_name = if (method == "pearson") "r" else "rho")
}
# ---------- PROCESS: mediation, moderation and moderated mediation (Hayes' models) ----------
# The same engine as in lasda_tests.py: any number of mediators (parallel, serial or both), up to two moderators (W, Z)
# on any path, X, W, Z and covariates as numbers, yes/no or several groups; OLS (or logistic for a yes/no outcome);
# indirect effects are products of the path coefficients, with percentile bootstrap CIs.
# Path codes: a = X -> every mediator, a1 = X -> the first, b = every mediator -> Y, bk = the last -> Y, c = X -> Y,
# d = every mediator -> mediator link; or one path by name, e.g. "X->M2" or "M1->M2".

PROCESS_MODELS <- list(
  "1" = c("none", "c", "", ""), "2" = c("none", "c", "c", ""), "3" = c("none", "c", "c", "c"),
  "4" = c("parallel", "", "", ""), "5" = c("parallel", "c", "", ""), "6" = c("serial", "", "", ""),
  "7" = c("parallel", "a", "", ""), "8" = c("parallel", "a c", "", ""), "9" = c("parallel", "a", "a", ""),
  "10" = c("parallel", "a c", "a c", ""), "11" = c("parallel", "a", "a", "a"), "12" = c("parallel", "a c", "a c", "a c"),
  "13" = c("parallel", "a c", "a", "a"), "14" = c("parallel", "b", "", ""), "15" = c("parallel", "b c", "", ""),
  "16" = c("parallel", "b", "b", ""), "17" = c("parallel", "b c", "b c", ""), "18" = c("parallel", "b", "b", "b"),
  "19" = c("parallel", "b c", "b c", "b c"), "20" = c("parallel", "b c", "b", "b"), "21" = c("parallel", "a", "b", ""),
  "22" = c("parallel", "a c", "b", ""), "28" = c("parallel", "a", "b c", ""), "29" = c("parallel", "a c", "b c", ""),
  "58" = c("parallel", "a b", "", ""), "59" = c("parallel", "a b c", "", ""), "60" = c("parallel", "a b", "a", ""),
  "61" = c("parallel", "a b c", "a", ""), "62" = c("parallel", "a b", "a c", ""), "63" = c("parallel", "a b c", "a c", ""),
  "64" = c("parallel", "a b", "b", ""), "65" = c("parallel", "a b c", "b", ""), "66" = c("parallel", "a b", "b c", ""),
  "67" = c("parallel", "a b c", "b c", ""), "68" = c("parallel", "a b", "a", "a"), "69" = c("parallel", "a b c", "a c", "a c"),
  "70" = c("parallel", "a b", "b", "b"), "71" = c("parallel", "a b c", "b c", "b c"), "72" = c("parallel", "a b", "a b", "a b"),
  "73" = c("parallel", "a b c", "a b c", "a b c"), "75" = c("parallel", "a b", "a b", ""), "76" = c("parallel", "a b c", "a b c", ""),
  "80" = c("into_last", "", "", ""), "81" = c("from_first", "", "", ""), "82" = c("two_chains", "", "", ""),
  "83" = c("serial", "a1", "", ""), "84" = c("serial", "a", "", ""), "85" = c("serial", "a c", "", ""),
  "86" = c("serial", "a1 c", "", ""), "87" = c("serial", "bk", "", ""), "88" = c("serial", "b", "", ""),
  "89" = c("serial", "b c", "", ""), "90" = c("serial", "bk c", "", ""), "91" = c("serial", "d", "", ""),
  "92" = c("serial", "a b c d", "", ""))

.lasda_p_links <- function(order, meds) {
  k <- length(meds); out <- character(0)
  if (order == "serial" && k > 1) for (i in 1:(k - 1)) for (j in (i + 1):k) out <- c(out, paste0(meds[i], "->", meds[j]))
  if (order == "into_last" && k > 1) out <- paste0(meds[-k], "->", meds[k])
  if (order == "from_first" && k > 1) out <- paste0(meds[1], "->", meds[-1])
  if (order == "two_chains" && k == 4) out <- c(paste0(meds[1], "->", meds[3]), paste0(meds[2], "->", meds[4]))
  out
}

.lasda_p_paths <- function(codes, x, y, meds, links) {
  if (is.null(codes)) return(character(0))
  codes <- unlist(strsplit(paste(codes, collapse = " "), "[ ,]+")); codes <- codes[nzchar(codes)]
  names_ <- c(X = x, Y = y, if (length(meds)) stats::setNames(meds, paste0("M", seq_along(meds))))
  out <- character(0)
  for (c0 in codes) {
    low <- tolower(gsub(" ", "", c0))
    if (low %in% c("a", "x->m")) out <- c(out, paste0(x, "->", meds))
    else if (low == "a1") out <- c(out, if (length(meds)) paste0(x, "->", meds[1]))
    else if (low %in% c("b", "m->y")) out <- c(out, paste0(meds, "->", y))
    else if (low == "bk") out <- c(out, if (length(meds)) paste0(meds[length(meds)], "->", y))
    else if (low %in% c("c", "x->y")) out <- c(out, paste0(x, "->", y))
    else if (low %in% c("d", "m->m")) out <- c(out, links)
    else if (grepl("->", c0, fixed = TRUE)) {
      ft <- trimws(strsplit(c0, "->", fixed = TRUE)[[1]])
      ft <- vapply(ft, function(s) if (s %in% names(names_)) names_[[s]] else if (toupper(s) %in% names(names_)) names_[[toupper(s)]] else s, "")
      out <- c(out, paste0(ft[1], "->", ft[2]))
    } else stop(sprintf('Unknown path "%s": use a, a1, b, bk, c, d or a path such as X->M1', c0))
  }
  unique(out)
}

.lasda_p_spec <- function(spec, x, y) {
  meds <- as.character(unlist(spec$mediators)); meds <- meds[nzchar(meds)]
  n <- spec$model; w <- spec$W; z <- spec$Z
  if (!is.null(n) && !is.na(n) && nzchar(as.character(n))) {
    n <- as.integer(n)
    t <- PROCESS_MODELS[[as.character(n)]]
    if (is.null(t)) stop(sprintf("PROCESS model %d is not one of the models LASDA runs: %s", n, paste(names(PROCESS_MODELS), collapse = ", ")))
    if (t[1] == "none" && length(meds)) stop(sprintf("PROCESS model %d has no mediator", n))
    if (t[1] != "none" && !length(meds)) stop(sprintf("PROCESS model %d needs at least one mediator", n))
    links <- .lasda_p_links(t[1], meds); wp <- t[2]; zp <- t[3]; tp <- t[4]
    if (nzchar(wp) && is.null(w)) stop(sprintf("PROCESS model %d needs a moderator (W)", n))
    if (nzchar(zp) && is.null(z)) stop(sprintf("PROCESS model %d needs a second moderator (Z)", n))
  } else {
    n <- NULL
    links <- if (length(spec$links)) vapply(spec$links, function(l) paste0(l[1], "->", l[2]), "") else
      .lasda_p_links(if (is.null(spec$order)) "parallel" else spec$order, meds)
    wp <- if (is.null(spec$W_paths)) "" else paste(spec$W_paths, collapse = " ")
    zp <- if (is.null(spec$Z_paths)) "" else paste(spec$Z_paths, collapse = " ")
    tp <- if (isTRUE(spec$three_way)) wp else ""
    if (!is.null(w) && !nzchar(wp)) wp <- if (length(meds)) "a" else "c"
  }
  if (!is.null(z) && is.null(w)) stop("a second moderator (Z) needs a first one (W)")
  P <- list(W = if (!is.null(w)) .lasda_p_paths(wp, x, y, meds, links) else character(0),
            Z = if (!is.null(z)) .lasda_p_paths(zp, x, y, meds, links) else character(0))
  P$WZ <- if (!is.null(w) && !is.null(z)) intersect(intersect(.lasda_p_paths(tp, x, y, meds, links), P$W), P$Z) else character(0)
  for (r in c("W", "Z")) for (p in P[[r]]) {
    ft <- strsplit(p, "->", fixed = TRUE)[[1]]
    if (!(ft[1] %in% c(x, meds)) || !(ft[2] %in% c(meds, y)) || (ft[1] %in% meds && ft[2] %in% meds && !(p %in% links)) || ft[1] == ft[2])
      stop(sprintf("%s cannot moderate %s -> %s: that path is not in the model", if (r == "W") w else z, ft[1], ft[2]))
  }
  if (is.null(n)) n <- .lasda_p_number(meds, links, P, x, y)
  list(meds = meds, links = links, W = w, Z = z, paths = P, model = n)
}

.lasda_p_number <- function(meds, links, P, x, y) {
  same <- function(a, b) setequal(a, b)
  for (nm in names(PROCESS_MODELS)) {
    t <- PROCESS_MODELS[[nm]]; o <- t[1]
    if ((o == "none") != (length(meds) == 0)) next
    if ((o == "serial" && length(meds) < 2) || (o == "two_chains" && length(meds) != 4) || (o %in% c("into_last", "from_first") && length(meds) < 3)) next
    if (o != "none" && !same(.lasda_p_links(o, meds), links)) next
    W <- .lasda_p_paths(t[2], x, y, meds, links); Z <- .lasda_p_paths(t[3], x, y, meds, links)
    if (same(W, P$W) && same(Z, P$Z) && same(intersect(intersect(.lasda_p_paths(t[4], x, y, meds, links), W), Z), P$WZ)) return(as.integer(nm))
  }
  NULL
}

.lasda_p_code <- function(df, v, ref = NULL) {
  s <- df[[v]]
  if (is.numeric(s)) {
    u <- sort(unique(s))
    pts <- if (length(u) <= 2) lapply(u, function(g) list(label = sprintf("%s = %g", v, g), val = stats::setNames(as.numeric(g), v))) else {
      q <- stats::quantile(s, c(0.16, 0.5, 0.84), type = 7, names = FALSE)
      lapply(1:3, function(i) list(label = sprintf("%s = %.4g (%dth percentile)", v, q[i], c(16, 50, 84)[i]), val = stats::setNames(q[i], v)))
    }
    return(list(cols = stats::setNames(list(as.numeric(s)), v), probes = pts, desc = ""))
  }
  lv <- sort(unique(as.character(s)))
  if (!is.null(ref)) { r <- .lasda_level(s, ref, v); lv <- c(r, setdiff(lv, r)) }
  if (length(lv) < 2) stop(paste(v, "has only one value"))
  if (length(lv) == 2) {
    return(list(cols = stats::setNames(list(as.numeric(as.character(s) == lv[2])), v),
                probes = list(list(label = paste(v, "=", lv[1]), val = stats::setNames(0, v)), list(label = paste(v, "=", lv[2]), val = stats::setNames(1, v))),
                desc = sprintf("%s: 1 = %s, 0 = %s", v, lv[2], lv[1])))
  }
  nm <- paste0(v, "=", lv[-1])
  cols <- stats::setNames(lapply(lv[-1], function(g) as.numeric(as.character(s) == g)), nm)
  pts <- c(list(list(label = paste(v, "=", lv[1]), val = stats::setNames(rep(0, length(nm)), nm))),
           lapply(lv[-1], function(g) list(label = paste(v, "=", g), val = stats::setNames(as.numeric(nm == paste0(v, "=", g)), nm))))
  list(cols = cols, probes = pts, desc = sprintf("%s: each group compared with %s", v, lv[1]))
}

.lasda_p_logit <- function(y, X) {
  b <- rep(0, ncol(X))
  for (i in 1:60) {
    p <- 1 / (1 + exp(-pmin(pmax(X %*% b, -30), 30)))
    step <- solve(crossprod(X, X * as.vector(p * (1 - p))), crossprod(X, y - p))
    b <- b + as.vector(step)
    if (max(abs(step)) < 1e-9) return(b)
  }
  stop("the logistic regression did not converge")
}
.lasda_p_fit <- function(y, X, logit) if (logit) .lasda_p_logit(y, X) else as.vector(qr.coef(qr(X), y))
.lasda_p_cov <- function(y, X, b, logit, hc3 = FALSE) {
  if (logit) { p <- as.vector(1 / (1 + exp(-pmin(pmax(X %*% b, -30), 30)))); return(solve(crossprod(X, X * (p * (1 - p))))) }
  XtXi <- solve(crossprod(X)); e <- as.vector(y - X %*% b)
  if (hc3) { h <- rowSums((X %*% XtXi) * X); return(XtXi %*% crossprod(X * (e / (1 - h))) %*% XtXi) }
  XtXi * sum(e^2) / (length(y) - ncol(X))
}

.lasda_process <- function(df, outcome, x, covariates, spec, boot = 5000, seed = NULL, level = NULL, hc3 = FALSE, ref = list()) {
  alpha <- if (exists("ALPHA")) ALPHA else 0.05
  if (is.null(level)) level <- 1 - alpha
  alpha <- 1 - level
  S <- .lasda_p_spec(spec, x, outcome)
  meds <- S$meds; links <- S$links; P <- S$paths; w <- S$W; z <- S$Z
  cols <- list(); notes <- character(0)
  cx <- .lasda_p_code(df, x, ref[[x]]); cols[names(cx$cols)] <- cx$cols; if (nzchar(cx$desc)) notes <- c(notes, cx$desc)
  X <- names(cx$cols)
  probes <- list(W = list(list(label = "", val = numeric(0))), Z = list(list(label = "", val = numeric(0))))
  mcols <- list()
  for (role in c("W", "Z")) {
    v <- if (role == "W") w else z
    if (is.null(v)) next
    cv <- .lasda_p_code(df, v, ref[[v]])
    pts <- cv$probes
    chosen <- spec$probes[[role]]
    if (length(chosen) && length(cv$cols) == 1 && is.numeric(df[[v]]))
      pts <- lapply(chosen, function(q) list(label = sprintf("%s = %.4g", v, q), val = stats::setNames(as.numeric(q), v)))
    cols[names(cv$cols)] <- cv$cols; mcols[[role]] <- names(cv$cols); probes[[role]] <- pts
    if (nzchar(cv$desc)) notes <- c(notes, cv$desc)
  }
  for (m in meds) {
    if (!is.numeric(df[[m]])) {
      cm <- .lasda_p_code(df, m)
      if (length(cm$cols) > 1) stop(paste("the mediator", m, "has several groups; a mediator must be a number or yes/no"))
      cols[[m]] <- cm$cols[[1]]; notes <- c(notes, paste("mediator", cm$desc))
    } else cols[[m]] <- as.numeric(df[[m]])
  }
  cov <- character(0)
  for (v in covariates) {
    if (v %in% c(x, w, z, meds)) next
    cc <- .lasda_p_code(df, v); cols[names(cc$cols)] <- cc$cols; cov <- c(cov, names(cc$cols))
  }
  yv <- df[[outcome]]
  logit <- !is.numeric(yv) || length(unique(yv)) == 2
  one <- ""
  if (logit) { bb <- .lasda_binary(yv); cols[[outcome]] <- bb$y; one <- bb$one
    notes <- c(notes, sprintf("%s is yes/no: logistic regression for it (effects on the log-odds scale; 1 = %s)", outcome, bb$one)) }
  else cols[[outcome]] <- as.numeric(yv)
  src_cols <- function(v) if (v == x) X else v
  inc_of <- function(target) {
    from_links <- vapply(strsplit(links[endsWith(links, paste0("->", target))], "->", fixed = TRUE), `[`, "", 1)
    unique(c(x, from_links, if (target == outcome) meds))
  }
  eqs <- list()
  for (target in c(meds, outcome)) {
    inc <- inc_of(target)
    terms <- c(unlist(lapply(inc, src_cols)), cov)
    for (src in inc) {
      pth <- paste0(src, "->", target)
      for (role in c("W", "Z")) if (pth %in% P[[role]])
        terms <- c(terms, mcols[[role]], as.vector(outer(src_cols(src), mcols[[role]], paste, sep = "*")))
      if (pth %in% P$WZ) {
        terms <- c(terms, as.vector(outer(mcols$W, mcols$Z, paste, sep = "*")))
        for (s in src_cols(src)) terms <- c(terms, as.vector(outer(paste0(s, "*", mcols$W), mcols$Z, paste, sep = "*")))
      }
    }
    eqs[[target]] <- c("const", unique(terms))
  }
  n <- nrow(df)
  column <- function(t) { if (t == "const") return(rep(1, n)); out <- rep(1, n); for (p in strsplit(t, "*", fixed = TRUE)[[1]]) out <- out * cols[[p]]; out }
  design <- lapply(eqs, function(terms) { M <- vapply(terms, column, numeric(n)); if (is.null(dim(M))) M <- matrix(M, nrow = n); M })
  fam <- stats::setNames(vapply(names(eqs), function(t) logit && t == outcome, TRUE), names(eqs))
  coefs <- function(idx = NULL) {
    out <- list()
    for (t in names(eqs)) {
      Xd <- if (is.null(idx)) design[[t]] else design[[t]][idx, , drop = FALSE]
      yy <- if (is.null(idx)) cols[[t]] else cols[[t]][idx]
      out[[t]] <- stats::setNames(.lasda_p_fit(yy, Xd, fam[[t]]), eqs[[t]])
    }
    out
  }
  g0 <- function(b, nm) if (nm %in% names(b)) b[[nm]] else 0
  slope <- function(b, src, wv, zv) {
    s <- g0(b, src)
    for (wc in names(wv)) s <- s + g0(b, paste0(src, "*", wc)) * wv[[wc]]
    for (zc in names(zv)) {
      s <- s + g0(b, paste0(src, "*", zc)) * zv[[zc]]
      for (wc in names(wv)) s <- s + g0(b, paste0(src, "*", wc, "*", zc)) * wv[[wc]] * zv[[zc]]
    }
    s
  }
  chains <- list()
  walk <- function(route) {
    chains[[length(chains) + 1]] <<- route
    last <- route[length(route)]
    for (l in links) { ft <- strsplit(l, "->", fixed = TRUE)[[1]]; if (ft[1] == last && !(ft[2] %in% route)) walk(c(route, ft[2])) }
  }
  for (m in meds) walk(m)
  chain_links <- function(ch) paste0(c(x, ch), "->", c(ch, outcome))
  uses <- function(ch, role) any(chain_links(ch) %in% P[[role]])
  route_name <- function(ch) paste(c(x, ch, outcome), collapse = " -> ")
  effects <- list()
  add <- function(kind, xl, route, wl, zl, f) effects[[length(effects) + 1]] <<- list(kind = kind, x = xl, route = route, W = wl, Z = zl, f = f)
  none <- list(list(label = "", val = numeric(0)))
  for (xc in X) {
    xl <- if (length(X) == 1) "" else sub("^[^=]*=", "", xc)
    ind <- local({ xc <- xc; function(ch, wv, zv) { force(ch); force(wv); force(zv); function(B) {
      fr <- c(x, ch); to <- c(ch, outcome); e <- 1
      for (i in seq_along(fr)) e <- e * slope(B[[to[i]]], if (fr[i] == x) xc else fr[i], wv, zv)
      e } } })
    for (ch in chains) {
      for (wp in (if (uses(ch, "W")) probes$W else none)) for (zp in (if (uses(ch, "Z")) probes$Z else none))
        add("indirect", xl, route_name(ch), wp$label, zp$label, ind(ch, wp$val, zp$val))
      for (role in c("W", "Z")) {
        if (!uses(ch, role)) next
        other <- if (role == "W") "Z" else "W"
        nl <- sum(chain_links(ch) %in% P[[role]])
        for (op in (if (uses(ch, other)) probes[[other]] else none)) {
          lab_other <- op$label
          if (nl == 1) {
            base <- stats::setNames(rep(0, length(mcols[[role]])), mcols[[role]])
            ones <- if (length(mcols[[role]]) > 1) probes[[role]][-1] else list(list(label = NULL, val = stats::setNames(1, mcols[[role]][1])))
            for (pp in ones) {
              lab <- paste0("index of moderated mediation (", if (role == "W") w else z, ")",
                            if (!is.null(pp$label)) paste0(": ", sub("^.* = ", "", pp$label), " vs ", sub("^.* = ", "", probes[[role]][[1]]$label)) else "")
              f <- local({ v1 <- pp$val; v0 <- base; o <- op$val; r <- role; cc <- ch
                function(B) if (r == "W") ind(cc, v1, o)(B) - ind(cc, v0, o)(B) else ind(cc, o, v1)(B) - ind(cc, o, v0)(B) })
              add("index", xl, route_name(ch), if (role == "W") lab else lab_other, if (role == "Z") lab else lab_other, f)
            }
          } else {
            hi <- probes[[role]][[length(probes[[role]])]]; lo <- probes[[role]][[1]]
            lab <- paste(hi$label, "minus", lo$label)
            f <- local({ h <- hi$val; l <- lo$val; o <- op$val; r <- role; cc <- ch
              function(B) if (r == "W") ind(cc, h, o)(B) - ind(cc, l, o)(B) else ind(cc, o, h)(B) - ind(cc, o, l)(B) })
            add("contrast", xl, route_name(ch), if (role == "W") lab else lab_other, if (role == "Z") lab else lab_other, f)
          }
        }
      }
    }
    if (length(chains) > 1) {
      dw <- any(vapply(chains, uses, TRUE, role = "W")); dz <- any(vapply(chains, uses, TRUE, role = "Z"))
      for (wp in (if (dw) probes$W else none)) for (zp in (if (dz) probes$Z else none)) {
        fs <- lapply(chains, function(ch) ind(ch, wp$val, zp$val))
        add("total indirect", xl, "all routes", wp$label, zp$label, local({ ff <- fs; function(B) sum(vapply(ff, function(f) f(B), 0)) }))
      }
    }
  }
  B0 <- tryCatch(coefs(), error = function(e) {
    if (logit) stop(.lasda_p_separation(design[[outcome]], eqs[[outcome]], cols[[outcome]], outcome, one), call. = FALSE)
    stop(e)
  })
  set.seed(if (!is.null(seed)) seed else if (exists("SEED")) SEED else 42)
  draws <- NULL; failed <- 0
  if (length(effects) && boot > 0) {
    keep <- vector("list", boot)
    for (i in seq_len(boot)) {
      idx <- sample.int(n, n, replace = TRUE)
      Bb <- tryCatch(coefs(idx), error = function(e) NULL)
      if (is.null(Bb)) { failed <- failed + 1; next }
      keep[[i]] <- vapply(effects, function(e) e$f(Bb), 0)
    }
    keep <- keep[!vapply(keep, is.null, TRUE)]
    if (length(keep)) draws <- do.call(rbind, keep)
  }
  rows <- list()
  for (i in seq_along(effects)) {
    e <- effects[[i]]; d <- if (!is.null(draws)) draws[, i] else numeric(0)
    q <- if (length(d)) stats::quantile(d, c(alpha / 2, 1 - alpha / 2), type = 7, names = FALSE) else c(NA, NA)
    rows[[i]] <- data.frame(effect = e$kind, x = e$x, route = e$route, W = e$W, Z = e$Z, estimate = e$f(B0),
                            boot_se = if (length(d) > 1) stats::sd(d) else NA, ci_lower = q[1], ci_upper = q[2], p_value = NA,
                            how = "bootstrap", stringsAsFactors = FALSE)
  }
  covs <- list(); tabs <- list()
  for (t in names(eqs)) {
    b <- unname(B0[[t]]); V <- .lasda_p_cov(cols[[t]], design[[t]], b, fam[[t]], hc3); covs[[t]] <- V
    se <- sqrt(diag(V)); dfree <- n - length(b); st <- b / se
    p <- if (fam[[t]]) 2 * stats::pnorm(-abs(st)) else 2 * stats::pt(-abs(st), dfree)
    crit <- if (fam[[t]]) stats::qnorm(1 - alpha / 2) else stats::qt(1 - alpha / 2, dfree)
    tabs[[t]] <- data.frame(equation = t, term = gsub("*", " x ", eqs[[t]], fixed = TRUE), estimate = b, std_error = se, statistic = st,
                            p_value = p, ci_lower = b - crit * se, ci_upper = b + crit * se, stringsAsFactors = FALSE)
  }
  coef_table <- do.call(rbind, tabs); rownames(coef_table) <- NULL
  lin <- function(t, grad) {
    g <- vapply(eqs[[t]], function(c0) if (c0 %in% names(grad)) grad[[c0]] else 0, 0)
    est <- sum(g * B0[[t]]); se <- sqrt(as.numeric(t(g) %*% covs[[t]] %*% g)); dfree <- n - length(g)
    st <- est / se; p <- if (fam[[t]]) 2 * stats::pnorm(-abs(st)) else 2 * stats::pt(-abs(st), dfree)
    crit <- if (fam[[t]]) stats::qnorm(1 - alpha / 2) else stats::qt(1 - alpha / 2, dfree)
    c(est, se, st, p, est - crit * se, est + crit * se)
  }
  grad_slope <- function(src, wv, zv) {
    g <- stats::setNames(1, src)
    for (wc in names(wv)) g[paste0(src, "*", wc)] <- wv[[wc]]
    for (zc in names(zv)) { g[paste0(src, "*", zc)] <- zv[[zc]]; for (wc in names(wv)) g[paste0(src, "*", wc, "*", zc)] <- wv[[wc]] * zv[[zc]] }
    g
  }
  dw <- paste0(x, "->", outcome) %in% P$W; dz <- paste0(x, "->", outcome) %in% P$Z
  for (xc in X) {
    xl <- if (length(X) == 1) "" else sub("^[^=]*=", "", xc)
    for (wp in (if (dw) probes$W else none)) for (zp in (if (dz) probes$Z else none)) {
      r <- lin(outcome, grad_slope(xc, wp$val, zp$val))
      rows[[length(rows) + 1]] <- data.frame(effect = if (length(meds)) "direct" else "conditional effect", x = xl,
                                             route = paste(x, "->", outcome), W = wp$label, Z = zp$label, estimate = r[1], boot_se = r[2],
                                             ci_lower = r[5], ci_upper = r[6], p_value = r[4], how = "regression", stringsAsFactors = FALSE)
    }
  }
  eff <- do.call(rbind, rows); rownames(eff) <- NULL
  label <- if (!is.null(S$model)) paste("PROCESS model", S$model) else "Mediation and moderation model (own paths)"
  res <- list(n = n, table = coef_table, effects = eff, failed = failed, draws = if (is.null(draws)) 0 else nrow(draws),
              model_number = S$model, spec = S, logit = logit, eqs = eqs, B = B0, covs = covs, probes = probes, mcols = mcols,
              design = design, yvec = cols[names(eqs)], fam = fam)
  fmt <- function(v) if (is.na(v)) "NA" else sprintf("%.4g", v)
  ptxt <- function(p) if (is.na(p)) "NA" else if (p < 0.001) "< 0.001" else sprintf("= %.3f", p)
  if (!length(meds)) {
    eq <- eqs[[outcome]]
    parts <- strsplit(eq, "*", fixed = TRUE)
    top <- eq[vapply(parts, function(p) length(p) == 3 && p[1] %in% X, TRUE)]
    if (!length(top)) top <- eq[vapply(parts, function(p) length(p) == 2 && p[1] %in% X && p[2] %in% mcols$W, TRUE)]
    if (!length(top)) stop("no interaction with X in the model: name a moderator")
    tab <- tabs[[outcome]]; rownames(tab) <- eq
    key <- top[which.max(abs(tab[top, "estimate"]))]
    r <- tab[key, ]
    res <- c(res, list(estimate = r$estimate, std_error = r$std_error, statistic = r$statistic, p_value = r$p_value,
                       ci_lower = r$ci_lower, ci_upper = r$ci_upper, df = if (logit) NA else n - length(eq),
                       term = gsub("*", " x ", key, fixed = TRUE), test = paste0(label, ": interaction ", gsub("*", " x ", key, fixed = TRUE))))
    if (length(top) > 1) {
      i <- match(top, eq); b <- B0[[outcome]][i]
      W_ <- as.numeric(t(b) %*% solve(covs[[outcome]][i, i, drop = FALSE]) %*% b); k <- length(top)
      if (logit) { res$statistic <- W_; res$p_value <- stats::pchisq(W_, k, lower.tail = FALSE); res$df <- k; how <- sprintf("chi-square(%d) = %.2f", k, W_) }
      else { res$statistic <- W_ / k; res$p_value <- stats::pf(W_ / k, k, n - length(eq), lower.tail = FALSE); how <- sprintf("F(%d, %d) = %.2f", k, n - length(eq), W_ / k) }
      notes <- c(notes, sprintf("Overall test of the %d interaction terms: %s, p %s; the estimate shown is the largest term.", k, how, ptxt(res$p_value)))
    }
    cond <- eff[eff$effect == "conditional effect", ]
    jn <- if (length(X) == 1 && !is.null(w) && is.null(z) && length(mcols$W) == 1 && length(probes$W) == 3) .lasda_p_jn(res, x, w, outcome, alpha) else ""
    notes <- c(notes, paste0("Effect of ", x, " on ", outcome, ": ", paste(vapply(seq_len(nrow(cond)), function(i)
      sprintf("%s at %s (p %s)", fmt(cond$estimate[i]), paste(Filter(nzchar, c(cond$W[i], cond$Z[i])), collapse = ", "), ptxt(cond$p_value[i])), ""), collapse = "; "), ".", jn))
    res$note <- paste(notes, collapse = " ")
    return(res)
  }
  cand <- eff[eff$how == "bootstrap", ]
  pick <- NULL
  for (kind in c("index", "contrast")) { c0 <- cand[cand$effect == kind, ]; if (nrow(c0)) { pick <- c0[which.max(abs(c0$estimate)), ]; break } }
  if (is.null(pick)) { c0 <- cand[cand$effect == "total indirect", ]; if (!nrow(c0)) c0 <- cand[cand$effect == "indirect", ]; pick <- c0[which.max(abs(c0$estimate)), ] }
  what <- switch(pick$effect, index = "index of moderated mediation", contrast = "difference in the indirect effect",
                 "total indirect" = "total indirect effect", indirect = "indirect effect")
  if (pick$effect == "index") what <- Filter(function(v) startsWith(v, "index of"), c(pick$W, pick$Z))[1]
  where <- Filter(function(v) nzchar(v) && !startsWith(v, "index of"), c(if (nzchar(pick$x)) paste(x, "=", pick$x) else "", pick$W, pick$Z))
  res <- c(res, list(estimate = pick$estimate, std_error = pick$boot_se, statistic = NA, p_value = NA, ci_lower = pick$ci_lower,
                     ci_upper = pick$ci_upper, df = NA, term = paste0(what, " (", pick$route, if (length(where)) paste0("; ", paste(where, collapse = ", ")), ")"),
                     test = paste0(label, ": ", what)))
  ind <- utils::head(cand[cand$effect %in% c("indirect", "total indirect"), ], 8)
  notes <- c(notes, paste0(sprintf("Decided on the %d%% percentile bootstrap CI (%d resamples%s): it must not include 0. Indirect effects: ",
                                   round(level * 100), res$draws, if (failed) sprintf(", %d failed", failed) else ""),
                           paste(vapply(seq_len(nrow(ind)), function(i) sprintf("%s%s %s [%s, %s]", ind$route[i],
                             if (nzchar(ind$W[i]) || nzchar(ind$Z[i])) paste0(" at ", paste(Filter(nzchar, c(ind$W[i], ind$Z[i])), collapse = ", ")) else "",
                             fmt(ind$estimate[i]), fmt(ind$ci_lower[i]), fmt(ind$ci_upper[i])), ""), collapse = "; "), "."))
  res$note <- paste(notes, collapse = " ")
  res
}

.lasda_p_separation <- function(X, terms, y, outcome, one) {
  for (j in seq_along(terms)) {
    if (terms[j] == "const") next
    a <- X[y == 1, j]; b <- X[y == 0, j]
    if (length(a) && length(b) && (min(a) > max(b) || max(a) < min(b))) {
      cut <- if (min(a) > max(b)) sprintf("above %g", max(b)) else sprintf("below %g", min(b))
      nm <- gsub("*", " x ", terms[j], fixed = TRUE)
      return(sprintf("Cannot be tested: %s is perfectly predicted by %s (every case with %s %s has %s = %s, and no other case has). A logistic regression has no estimate then. If %s is computed from %s, test %s as the outcome instead.",
                     outcome, nm, nm, cut, outcome, one, outcome, nm, nm))
    }
  }
  sprintf("Cannot be tested: the logistic regression for %s has no estimate (its predictors predict it perfectly or almost perfectly). Check whether a predictor is computed from the outcome, or combine small groups.", outcome)
}

.lasda_p_jn <- function(res, x, w, y, alpha) {
  eq <- res$eqs[[y]]; B <- res$B[[y]]; V <- res$covs[[y]]; iw <- paste0(x, "*", w)
  if (!(x %in% eq) || !(iw %in% eq)) return("")
  i <- match(x, eq); j <- match(iw, eq)
  b1 <- B[[x]]; b3 <- B[[iw]]
  crit <- if (res$logit) stats::qnorm(1 - alpha / 2) else stats::qt(1 - alpha / 2, res$n - length(eq))
  A <- b3^2 - crit^2 * V[j, j]; Bq <- 2 * (b1 * b3 - crit^2 * V[i, j]); C <- b1^2 - crit^2 * V[i, i]
  disc <- Bq^2 - 4 * A * C
  if (A == 0 || disc < 0) return(paste0(" Johnson-Neyman: no value of ", w, " where the significance changes."))
  roots <- sort(c((-Bq - sqrt(disc)) / (2 * A), (-Bq + sqrt(disc)) / (2 * A)))
  lo <- res$probes$W[[1]]$val[[w]]; hi <- res$probes$W[[length(res$probes$W)]]$val[[w]]
  sprintf(" Johnson-Neyman: the significance of the effect of %s changes at %s = %s (16th to 84th percentile of %s: %.4g to %.4g).",
          x, w, paste(sprintf("%.4g", roots), collapse = " and "), w, lo, hi)
}

.lasda_process_result <- function(df, outcome, predictors, controls, moderator, process, cov = "classic", reference = list()) {
  p <- process
  if (!is.null(moderator) && is.null(p$W)) p$W <- moderator
  res <- .lasda_process(df, outcome, predictors[1], c(predictors[-1], controls), p,
                        boot = if (is.null(p$boot)) 5000 else p$boot, hc3 = cov == "HC3", ref = reference)
  res$effect_size <- NA; res$effect_size_name <- ""
  res
}

.lasda_process_figure <- function(key, res, outcome, x) {
  eff <- res$effects
  sh <- if (!length(res$spec$meds)) eff[eff$effect == "conditional effect", ] else utils::head(eff[eff$effect %in% c("indirect", "total indirect"), ], 14)
  lab <- vapply(seq_len(nrow(sh)), function(i) { extra <- Filter(nzchar, c(sh$x[i], sh$W[i], sh$Z[i]))
    substr(if (length(res$spec$meds)) paste0(sh$route[i], if (length(extra)) paste0(" (", paste(extra, collapse = ", "), ")") else "") else paste(extra, collapse = ", "), 1, 60) }, "")
  title <- paste0(toupper(key), ": ", if (!is.null(res$model_number)) paste("PROCESS model", res$model_number) else "mediation and moderation")
  save_figure(paste0(key, "_plot"), function() {
    k <- nrow(sh); yy <- rev(seq_len(k))
    graphics::par(mar = c(4, 14, 3, 1))
    graphics::plot(sh$estimate, yy, xlim = range(c(sh$ci_lower, sh$ci_upper, 0), na.rm = TRUE), yaxt = "n", pch = 16, col = "#2346c4",
                   xlab = if (length(res$spec$meds)) "indirect effect (bootstrap CI)" else paste("effect of", x, "on", outcome), ylab = "", main = title)
    graphics::segments(sh$ci_lower, yy, sh$ci_upper, yy, col = "#2346c4"); graphics::abline(v = 0, col = "#b42318")
    graphics::axis(2, at = yy, labels = lab, las = 1, cex.axis = 0.6)
  })
}

# ---------- the entry point ----------

.lasda_run <- function(model, data, outcome, predictors, controls, moderator, mediator, cluster, second,
                       cov = "classic", trim = FALSE, squared = c(), process = list(), reference = list()) {
  if (model %in% c("process", "mediation")) {
    if (!is.null(mediator) && !length(process$mediators)) process$mediators <- mediator
    df <- .lasda_clean(data, c(outcome, predictors, controls, moderator, cluster, unlist(process$mediators), process$W, process$Z))
    if (trim) df <- .lasda_trim(df, c(outcome, predictors[1]))
    return(.lasda_process_result(df, outcome, predictors, controls, moderator, process, cov, reference))
  }
  df <- .lasda_clean(data, c(outcome, predictors, controls, moderator, mediator, cluster, second))
  if (trim) df <- .lasda_trim(df, c(outcome, predictors[1]))
  x <- if (length(predictors)) predictors[1] else NULL
  switch(model,
    ols = , logit = , poisson = , negbin = .lasda_regression(model, df, outcome, predictors, controls, moderator, cluster, cov, squared),
    ordinal = .lasda_ordinal(df, outcome, predictors, controls, squared),
    mixed = .lasda_mixed(df, outcome, predictors, controls, moderator, cluster, squared),
    ttest = .lasda_ttest(df, outcome, x), mannwhitney = .lasda_mannwhitney(df, outcome, x),
    paired_ttest = .lasda_paired(df, outcome, second), anova = .lasda_anova(df, outcome, x),
    kruskal = .lasda_kruskal(df, outcome, x), chisq = .lasda_chisq(df, outcome, x),
    correlation = .lasda_corr(df, x, outcome, "pearson"), spearman = .lasda_corr(df, x, outcome, "spearman"),
    stop(paste("Unknown model", model)))
}

.lasda_nonparametric <- c(ttest = "mannwhitney", anova = "kruskal", correlation = "spearman", paired_ttest = "wilcoxon")
.lasda_nonparametric_name <- c(mannwhitney = "Mann-Whitney U test", kruskal = "Kruskal-Wallis test",
                               spearman = "Spearman correlation", wilcoxon = "Wilcoxon signed-rank test")

lasda_test <- function(hypothesis_id, model, data, outcome, predictors = c(), controls = c(), moderator = NULL,
                       mediator = NULL, cluster = NULL, second = NULL, robustness = c(), figure = TRUE,
                       squared = c(), reference = list(), versus_rest = list(), process = list(), only = list()) {
  # Run one hypothesis test from the LASDA library, record it, run its robustness checks, save table and figure.
  # squared: variables entered with a squared term too (a curved effect: decided on the squared term of the first predictor).
  # reference: list(variable = "group") the other groups are compared with. versus_rest: list(variable = "group") compares
  # that group with all the others together (a 0/1 variable takes its place; missing values stay missing). only:
  # list(variable = c("group", "group")) keeps only those groups of the variable for this test (the hypothesis names them).
  data <- as.data.frame(data)
  for (v in names(only)) {
    if (!(v %in% names(data))) stop(paste("Not in the data:", v))
    lv <- vapply(only[[v]], function(g) .lasda_level(data[[v]], g, v), character(1))
    data <- data[!is.na(data[[v]]) & as.character(data[[v]]) %in% lv, , drop = FALSE]
    if (is.factor(data[[v]])) data[[v]] <- droplevels(data[[v]])
  }
  for (v in names(versus_rest)) {
    if (!(v %in% names(data))) stop(paste("Not in the data:", v))
    level <- .lasda_level(data[[v]], versus_rest[[v]], v)
    new <- paste0(v, "_", gsub("^_+|_+$", "", gsub("[^A-Za-z0-9]+", "_", level)))
    data[[new]] <- ifelse(is.na(data[[v]]), NA, as.numeric(as.character(data[[v]]) == level))
    swap <- function(x) if (is.null(x)) x else replace(x, x == v, new)
    predictors <- swap(predictors); controls <- swap(controls); moderator <- swap(moderator); outcome <- swap(outcome)
    squared <- swap(squared)
    if (length(process$mediators)) process$mediators <- swap(unlist(process$mediators))
    if (!is.null(process$Z)) process$Z <- swap(process$Z)
  }
  for (v in names(reference)) {
    if (v %in% names(data) && !is.numeric(data[[v]])) data[[v]] <- stats::relevel(factor(data[[v]]), ref = .lasda_level(data[[v]], reference[[v]], v))
  }
  if (model == "mediation") model <- "process"
  label <- if (model %in% names(LASDA_MODELS)) LASDA_MODELS[[model]] else model
  res <- .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, squared = squared,
                    process = process, reference = reference)
  what <- if (!is.null(res$term)) res$term else if (length(predictors)) predictors[1] else second
  if (model == "process") { label <- sub(":.*$", "", res$test); what <- res$term }
  record_result(hypothesis_id, if (!is.null(what)) paste0(label, " (", what, ")") else label,
                estimate = res$estimate, std_error = res$std_error, statistic = res$statistic, df = res$df,
                p_value = res$p_value, ci_lower = res$ci_lower, ci_upper = res$ci_upper, n = res$n,
                effect_size = res$effect_size,
                effect_size_name = if (is.null(res$effect_size_name)) "" else res$effect_size_name,
                note = if (is.null(res$note)) "" else res$note)
  key <- tolower(hypothesis_id)
  if (model == "process") {   # the other effects as secondary rows, and the table of every effect
    save_table(res$effects, paste0(key, "_effects"))
    e <- res$effects
    for (i in seq_len(nrow(e))) {
      if (startsWith(res$term, e$effect[i]) || (e$effect[i] == "index" && grepl("index", res$term))) next
      extra <- Filter(nzchar, c(e$x[i], e$W[i], e$Z[i]))
      record_result(hypothesis_id, substr(paste0(e$effect[i], ": ", e$route[i], if (length(extra)) paste0(" (", paste(extra, collapse = ", "), ")") else ""), 1, 150),
                    estimate = e$estimate[i], std_error = e$boot_se[i], ci_lower = e$ci_lower[i], ci_upper = e$ci_upper[i],
                    p_value = e$p_value[i], n = res$n, note = if (e$how[i] == "bootstrap") "bootstrap CI" else "")
    }
    process$boot <- min(if (is.null(process$boot)) 5000 else process$boot, 1000)   # robustness reruns
  }
  if (!is.null(res$table)) save_table(res$table, paste0(key, "_model"))
  else save_table(as.data.frame(res[!vapply(res, function(v) is.list(v) || is.null(v) || inherits(v, "lm"), TRUE)]), paste0(key, "_model"))

  for (check in robustness) {
    r <- tryCatch({
      out <- NULL
      if (check == "robust_se" && (model %in% c("ols", "logit", "poisson", "negbin") || (model == "process" && !is.na(res$p_value))) && is.null(cluster)) {
        out <- list(name = "Robust (HC3) standard errors",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov = "HC3", squared = squared,
                                   process = process, reference = reference))
      } else if (check == "controls" && length(controls) && model %in% c("ols", "logit", "poisson", "negbin", "ordinal", "mixed", "process")) {
        out <- list(name = "Without control variables",
                    r = .lasda_run(model, data, outcome, predictors, c(), moderator, mediator, cluster, second, squared = squared,
                                   process = process, reference = reference))
      } else if (check == "nonparametric" && model != "process" && !length(squared) && (model %in% names(.lasda_nonparametric) ||
                 (model == "ols" && length(predictors) == 1 && !length(controls) && is.null(moderator) && is.numeric(data[[predictors[1]]])))) {
        alt <- if (model %in% names(.lasda_nonparametric)) .lasda_nonparametric[[model]] else "spearman"
        rr <- if (alt == "wilcoxon") .lasda_wilcoxon(.lasda_clean(data, c(outcome, second)), outcome, second)
              else .lasda_run(alt, data, outcome, predictors, controls, moderator, mediator, cluster, second)
        out <- list(name = .lasda_nonparametric_name[[alt]], r = rr)
      } else if (check == "outliers" && model != "chisq" && is.numeric(data[[outcome]]) && length(unique(data[[outcome]])) > 2) {
        out <- list(name = "Without extreme values (|z| > 3)",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, trim = TRUE, squared = squared,
                                   process = process, reference = reference))
      }
      out
    }, error = function(e) list(name = paste0(check, " (could not run)"), r = list(), note = conditionMessage(e)))
    if (is.null(r)) next
    record_robustness(hypothesis_id, r$name, estimate = r$r$estimate, p_value = r$r$p_value, std_error = r$r$std_error,
                      n = r$r$n, ci_lower = r$r$ci_lower, ci_upper = r$r$ci_upper,
                      note = if (is.null(r$note)) "" else substr(r$note, 1, 120))
  }

  chk <- tryCatch(.lasda_checks(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res),
                  error = function(e) data.frame(check = "model checks", result = "not run", advice = substr(conditionMessage(e), 1, 150)))
  save_table(chk, paste0(key, "_checks"))
  if (isTRUE(figure) && model == "process") try(.lasda_process_figure(key, res, outcome, predictors[1]), silent = TRUE)
  else if (isTRUE(figure)) try(.lasda_figure(key, model, .lasda_clean(data, c(outcome, if (length(predictors)) predictors[1], second)),
                                        outcome, predictors, second, .lasda_curved(squared, predictors, moderator)), silent = TRUE)
  invisible(res)
}

.lasda_figure <- function(key, model, df, outcome, predictors, second, curved = FALSE) {
  x <- if (length(predictors)) predictors[1] else NULL
  title <- paste0(toupper(key), ": ", outcome, if (!is.null(x)) paste(" by", x) else "")
  num <- function(v) is.numeric(df[[v]]) && length(unique(df[[v]])) > 2
  if (model == "paired_ttest") {
    save_figure(paste0(key, "_plot"), function() graphics::boxplot(df[c(outcome, second)], col = "#b9cbf5", main = title))
  } else if (!is.null(x) && num(x) && num(outcome)) {
    save_figure(paste0(key, "_plot"), function() { graphics::plot(df[[x]], df[[outcome]], pch = 16, col = "#2346c480",
      xlab = x, ylab = outcome, main = title)
      xs <- seq(min(df[[x]]), max(df[[x]]), length.out = 50)
      fit <- if (curved) stats::lm(df[[outcome]] ~ df[[x]] + I(df[[x]]^2)) else stats::lm(df[[outcome]] ~ df[[x]])
      b <- stats::coef(fit); graphics::lines(xs, b[1] + b[2] * xs + (if (curved) b[3] * xs^2 else 0), col = "#b42318", lwd = 2) })
  } else if (!is.null(x) && num(outcome)) {
    save_figure(paste0(key, "_plot"), function() graphics::boxplot(df[[outcome]] ~ factor(df[[x]]), col = "#b9cbf5",
      xlab = x, ylab = outcome, main = title))
  } else if (!is.null(x)) {
    save_figure(paste0(key, "_plot"), function() graphics::barplot(prop.table(table(df[[outcome]], df[[x]]), 2),
      col = c("#2346c4", "#b9cbf5", "#667085", "#d0d5dd"), xlab = x, main = title, legend.text = TRUE))
  }
}


# ---------- model checks (assumptions), saved as "<id>_checks" ----------

.lasda_row <- function(check, statistic = NA, p = NA, ok = TRUE, advice = "", aid = "")
  data.frame(assumption = aid, check = check, statistic = round(as.numeric(statistic), 4), p_value = as.numeric(p),
             result = if (ok) "OK" else "Check", advice = if (ok) "" else advice, stringsAsFactors = FALSE)
.lasda_normality <- function(x, what, aid = "normality") {
  x <- stats::na.omit(as.numeric(x))
  if (length(x) < 8) return(.lasda_row(paste("Normality of", what, "(too few cases to test)"), aid = aid))
  sw <- stats::shapiro.test(if (length(x) > 5000) sample(x, 5000) else x)
  .lasda_row(paste0("Normality of ", what, " (Shapiro-Wilk)"), sw$statistic, sw$p.value, ok = sw$p.value >= 0.05 || length(x) >= 100,
             advice = "not normal and the sample is small: rely on the nonparametric robustness check", aid = aid)
}
.lasda_vif <- function(fit, X = stats::model.matrix(fit)) {
  X <- X[, colnames(X) != "(Intercept)", drop = FALSE]
  if (ncol(X) < 2) return(NULL)
  v <- vapply(seq_len(ncol(X)), function(j) 1 / (1 - summary(stats::lm(X[, j] ~ X[, -j]))$r.squared), 0)
  .lasda_row(paste0("Multicollinearity (largest VIF: ", colnames(X)[which.max(v)], ")"), max(v), NA, ok = max(v) < 5,
             advice = "predictors overlap strongly: coefficients are unstable; consider dropping or combining predictors",
             aid = "multicollinearity")
}
.lasda_lm_test <- function(e, X) {
  # Breusch-Pagan (Koenker): n R^2 of e^2 on the design X (with a constant column)
  u <- e^2; b <- qr.coef(qr(X), u); b[is.na(b)] <- 0
  r2 <- 1 - sum((u - X %*% b)^2) / sum((u - mean(u))^2)
  dfree <- max(qr(X)$rank - 1, 1)
  c(length(u) * r2, stats::pchisq(length(u) * r2, dfree, lower.tail = FALSE))
}
.lasda_box_tidwell <- function(fit, names) {
  # Linearity of the log-odds for number predictors: adds x*ln(x) (x shifted to start at 1) and compares the fits
  X <- stats::model.matrix(fit); extra <- list()
  for (v in intersect(names, colnames(X))) {
    x <- X[, v]; if (min(x) <= 0) x <- x - min(x) + 1
    extra[[v]] <- x * log(x)
  }
  if (!length(extra)) return(NULL)
  big <- stats::glm.fit(cbind(X, do.call(cbind, extra)), fit$y, family = stats::binomial())
  lr <- max(fit$deviance - big$deviance, 0)
  c(lr, stats::pchisq(lr, length(extra), lower.tail = FALSE), length(extra))
}
.lasda_brant <- function(X, y) {
  # Brant's Wald test of proportional odds: one binary logit per cut-point (y > j), slopes compared jointly
  y <- as.integer(y); lv <- sort(unique(y)); J <- length(lv); K <- ncol(X); n <- nrow(X)
  if (J < 3 || K < 1) return(NULL)
  Xc <- cbind(1, X); betas <- list(); pis <- list()
  for (j in seq_len(J - 1)) {
    g <- stats::glm.fit(Xc, as.numeric(y > lv[j]), family = stats::binomial())
    betas[[j]] <- g$coefficients[-1]; pis[[j]] <- as.vector(1 / (1 + exp(-(Xc %*% g$coefficients))))
  }
  inv <- lapply(pis, function(p) solve(crossprod(Xc, Xc * (p * (1 - p)))))
  m <- J - 1; V <- matrix(0, m * K, m * K)
  for (j in seq_len(m)) for (l in j:m) {
    w <- pis[[l]] - pis[[j]] * pis[[l]]
    C <- (inv[[j]] %*% crossprod(Xc, Xc * w) %*% inv[[l]])[-1, -1, drop = FALSE]
    V[(j - 1) * K + 1:K, (l - 1) * K + 1:K] <- C
    V[(l - 1) * K + 1:K, (j - 1) * K + 1:K] <- t(C)
  }
  D <- matrix(0, (m - 1) * K, m * K)
  for (i in seq_len(m - 1)) { D[(i - 1) * K + 1:K, 1:K] <- diag(K); D[(i - 1) * K + 1:K, i * K + 1:K] <- -diag(K) }
  d <- D %*% unlist(betas)
  chi <- as.numeric(t(d) %*% solve(D %*% V %*% t(D), d)); dfree <- (m - 1) * K
  c(chi, stats::pchisq(chi, dfree, lower.tail = FALSE), dfree)
}
.lasda_cooks_row <- function(ck, what = "result")
  .lasda_row(paste0("Influential cases (largest Cook's distance; ", sum(ck > 4 / length(ck)), " above 4/n)"),
             max(ck), NA, ok = max(ck) < 1, aid = "influence",
             advice = paste0("a few cases drive the ", what, ": see the check without extreme values"))
.lasda_checks <- function(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res) {
  rows <- list()
  add <- function(r) if (!is.null(r)) rows[[length(rows) + 1]] <<- r
  fit <- res$fit
  if (model == "process") {
    for (t in names(res$design)) {
      if (isTRUE(res$fam[[t]])) next   # the yes/no outcome: no errors to check
      X <- res$design[[t]]; yv <- res$yvec[[t]]
      b <- qr.coef(qr(X), yv); b[is.na(b)] <- 0; e <- as.vector(yv - X %*% b)
      bp <- .lasda_lm_test(e, X)
      add(.lasda_row(paste0("Equal variance of errors, ", t, " regression (Breusch-Pagan)"), bp[1], bp[2], ok = bp[2] >= 0.05,
                     aid = "eq_equal_variance", advice = "unequal variance in this regression: read the HC3 check"))
      add(.lasda_normality(e, paste0("the errors of the ", t, " regression"), aid = "eq_normality"))
    }
    b <- res$draws; f <- res$failed
    if (b + f > 0) add(.lasda_row(sprintf("Bootstrap resamples: %d used, %d failed", b, f), b, NA, ok = f <= 0.05 * max(b + f, 1),
      aid = "bootstrap", advice = "many resamples failed (small groups or a yes/no outcome that is almost always the same): interpret with care"))
    add(.lasda_row(paste("Cases used:", res$n), res$n, NA, ok = res$n >= 100, aid = "sample_size",
      advice = "a small sample makes bootstrap intervals of indirect effects unstable"))
    return(do.call(rbind, rows))
  }
  df <- .lasda_clean(data, c(outcome, predictors, controls, moderator, mediator, cluster, second))
  if (model == "ols" && !is.null(fit)) {
    fv <- stats::fitted(fit)
    reset <- tryCatch(stats::anova(fit, stats::update(fit, . ~ . + I(fv^2) + I(fv^3), data = cbind(df, fv = fv))), error = function(e) NULL)
    if (!is.null(reset)) add(.lasda_row("Linearity (RESET)", reset$F[2], reset$`Pr(>F)`[2], ok = reset$`Pr(>F)`[2] >= 0.05,
      aid = "linearity", advice = "the relationship may be curved: consider a squared term or a transformation"))
    bp <- .lasda_lm_test(stats::residuals(fit), stats::model.matrix(fit))
    add(.lasda_row("Equal variance of residuals (Breusch-Pagan)", bp[1], bp[2], ok = bp[2] >= 0.05, aid = "equal_variance",
      advice = "unequal variance: trust the robust (HC3) standard errors in the robustness checks"))
    add(.lasda_normality(stats::residuals(fit), "residuals"))
    add(.lasda_vif(fit))
    add(.lasda_cooks_row(stats::cooks.distance(fit)))
  } else if (model %in% c("logit", "poisson", "negbin") && !is.null(fit)) {
    if (model == "logit") {
      nums <- Filter(function(v) v %in% names(df) && is.numeric(df[[v]]) && length(unique(df[[v]])) > 2, c(predictors, controls))
      bt <- tryCatch(.lasda_box_tidwell(fit, nums), error = function(e) NULL)
      if (!is.null(bt)) add(.lasda_row(sprintf("Linearity of the log-odds (Box-Tidwell, %d number predictor(s))", bt[3]), bt[1], bt[2],
        ok = bt[2] >= 0.05, aid = "logit_linearity", advice = "a number predictor's effect on the log-odds is curved: consider a squared term"))
    }
    add(.lasda_vif(fit))
    if (model == "poisson") {
      ratio <- sum(stats::residuals(fit, type = "pearson")^2) / stats::df.residual(fit)
      add(.lasda_row("Overdispersion (Pearson chi2 / df)", ratio, NA, ok = ratio < 1.5, aid = "dispersion",
        advice = "variance well above the mean: use negative binomial regression instead"))
    }
    if (model == "logit") {
      pr <- stats::fitted(fit); y <- fit$y
      big <- max(abs(stats::coef(fit)))
      add(.lasda_row("Separation (largest coefficient)", big, NA, ok = big < 10, aid = "separation",
        advice = "a predictor (almost) perfectly predicts the outcome: estimates are unreliable"))
      rare <- min(sum(y), length(y) - sum(y)); k <- max(length(stats::coef(fit)) - 1, 1)
      add(.lasda_row(sprintf("Cases of the rarer outcome per coefficient (%d for %d)", as.integer(rare), as.integer(k)), rare / k, NA,
        ok = rare / k >= 10, aid = "events", advice = "too few cases of the rarer outcome for the number of predictors"))
      g <- cut(pr, unique(stats::quantile(pr, seq(0, 1, 0.1), type = 7)), include.lowest = TRUE)
      o <- tapply(y, g, sum); e <- tapply(pr, g, sum); n <- tapply(y, g, length)
      hl <- sum((o - e)^2 / (e * (1 - e / n))); php <- stats::pchisq(hl, max(length(o) - 2, 1), lower.tail = FALSE)
      add(.lasda_row("Model fit (Hosmer-Lemeshow)", hl, php, ok = php >= 0.05, aid = "fit",
        advice = "predicted probabilities do not match the observed rates: check for missing terms"))
    }
  } else if (model == "ordinal" && !is.null(fit)) {
    X <- stats::model.matrix(fit)[, -1, drop = FALSE]
    add(.lasda_vif(fit, X))
    b <- tryCatch(.lasda_brant(X, as.integer(fit$model[[1]])), error = function(e) NULL)
    if (!is.null(b)) add(.lasda_row(sprintf("Proportional odds (Brant test, df = %d)", as.integer(b[3])), b[1], b[2], ok = b[2] >= 0.05,
      aid = "proportional_odds", advice = "a predictor's effect differs between steps of the scale"))
  } else if (model %in% c("ttest", "mannwhitney", "anova", "kruskal")) {
    g <- factor(df[[predictors[1]]]); y <- df[[outcome]]
    if (model != "ttest") {   # the Welch t-test does not assume equal spread
      dev <- abs(y - stats::ave(y, g, FUN = stats::median))
      lev <- summary(stats::aov(dev ~ g))[[1]]
      add(.lasda_row("Equal variance across groups (Levene)", lev[1, "F value"], lev[1, "Pr(>F)"], ok = lev[1, "Pr(>F)"] >= 0.05,
        aid = if (model == "anova") "group_variance" else "similar_spread",
        advice = "variances differ: the Welch test or the Kruskal-Wallis check is safer"))
    }
    if (model %in% c("ttest", "anova"))
      for (lvl in utils::head(levels(g), 8)) add(.lasda_normality(y[g == lvl], paste0(outcome, " in group ", lvl), aid = "group_normality"))
    small <- min(table(g))
    add(.lasda_row(paste("Smallest group size:", small), small, NA, ok = small >= 20, aid = "group_size",
      advice = "a small group makes the test fragile: interpret with care"))
  } else if (model == "chisq") {
    tab <- table(df[[predictors[1]]], df[[outcome]])
    ex <- suppressWarnings(stats::chisq.test(tab))$expected
    add(.lasda_row("Cells with expected counts below 5 (%)", mean(ex < 5) * 100, NA, ok = mean(ex < 5) <= 0.2, aid = "expected_counts",
      advice = "too many small cells: combine categories or use Fisher's exact test"))
  } else if (model == "correlation") {
    x <- as.numeric(df[[predictors[1]]]); y <- as.numeric(df[[outcome]]); xc <- x - mean(x)
    q <- summary(stats::lm(y ~ xc + I(xc^2)))$coefficients
    add(.lasda_row("Linearity (squared term in a regression of one on the other)", q[3, 3], q[3, 4], ok = q[3, 4] >= 0.05,
      aid = "linearity", advice = "the relationship is curved: the correlation understates or misdescribes it"))
    for (v in c(predictors[1], outcome)) {
      z <- as.numeric(df[[v]]); m <- length(z)
      sk <- m * sqrt(m - 1) / (m - 2) * sum((z - mean(z))^3) / sum((z - mean(z))^2)^1.5   # the adjusted skewness pandas reports
      add(.lasda_row(paste("Skewness of", v), sk, NA, ok = abs(sk) < 2, aid = "no_skew",
        advice = "strongly skewed: the Spearman correlation is safer"))
    }
    add(.lasda_cooks_row(stats::cooks.distance(stats::lm(y ~ x)), "correlation"))
  } else if (model == "paired_ttest") {
    add(.lasda_normality(df[[second]] - df[[outcome]], "the paired differences", aid = "diff_normality"))
  } else if (model == "mixed" && !is.null(fit)) {
    e <- as.vector(stats::residuals(fit)); f <- as.vector(stats::fitted(fit))
    add(.lasda_normality(e, "residuals"))
    bp <- .lasda_lm_test(e, cbind(1, f))
    add(.lasda_row("Equal variance of residuals (Breusch-Pagan on the fitted values)", bp[1], bp[2], ok = bp[2] >= 0.05,
      aid = "equal_variance", advice = "unequal variance: interpret the intervals with care"))
    re <- nlme::ranef(fit)[, 1]
    if (length(re) >= 8) add(.lasda_normality(re, paste0("the ", cluster, " group effects"), aid = "re_normality"))
    vc <- as.numeric(nlme::VarCorr(fit)[, "Variance"])
    add(.lasda_row(paste0("Share of variance between ", cluster, " groups (ICC)"), vc[1] / sum(vc), NA, ok = TRUE))
  }
  if (!length(rows)) return(data.frame(assumption = "", check = "No standard checks for this model", result = "Not tested", advice = ""))
  do.call(rbind, rows)
}

# ---------- descriptive: what happened? ----------

.lasda_is_cat <- function(x) !is.numeric(x) || length(unique(stats::na.omit(x))) <= 2

.lasda_is_id <- function(data, v) {
  # An identifier (student_id, ID ...) with a different value in nearly every row: not a variable to summarise
  nm <- tolower(v); x <- stats::na.omit(data[[v]])
  (nm == "id" || endsWith(nm, "_id") || startsWith(nm, "id_") || endsWith(nm, " id")) && length(x) > 0 && length(unique(x)) >= 0.9 * length(x)
}
lasda_describe <- function(item_id, data, variables = names(data), group_by = NULL, time_var = NULL, keep_ids = FALSE) {
  # Descriptive statistics: a 'Table 1' (overall and by group), group means with 95% CIs, cross-tabs, a trend over time.
  # Identifier columns are left out (a mean of IDs means nothing); keep_ids = TRUE keeps them.
  key <- tolower(item_id)
  variables <- setdiff(intersect(variables, names(data)), c(group_by, time_var))
  if (!keep_ids) variables <- Filter(function(v) !.lasda_is_id(data, v), variables)
  cols <- c(list(NULL), if (!is.null(group_by)) as.list(sort(unique(as.character(stats::na.omit(data[[group_by]]))))))
  rows <- list()
  for (v in variables) {
    x <- data[[v]]
    if (.lasda_is_cat(x)) {
      for (lvl in sort(unique(as.character(stats::na.omit(x))))) {
        row <- list(variable = v, statistic = paste0(lvl, ": n (%)"))
        for (c in cols) {
          sub <- if (is.null(c)) x else x[as.character(data[[group_by]]) == c]
          k <- sum(as.character(sub) == lvl, na.rm = TRUE); n <- sum(!is.na(sub))
          row[[if (is.null(c)) "overall" else c]] <- if (n) sprintf("%d (%.1f%%)", k, 100 * k / n) else ""
        }
        rows[[length(rows) + 1]] <- as.data.frame(row, check.names = FALSE)
      }
    } else {
      row <- list(variable = v, statistic = "mean (SD); median [IQR]")
      for (c in cols) {
        sub <- stats::na.omit(if (is.null(c)) x else x[as.character(data[[group_by]]) == c])
        q <- stats::quantile(sub, c(.25, .5, .75))
        row[[if (is.null(c)) "overall" else c]] <- if (length(sub)) sprintf("%.2f (%.2f); %.2f [%.2f, %.2f]", mean(sub), stats::sd(sub), q[2], q[1], q[3]) else ""
      }
      rows[[length(rows) + 1]] <- as.data.frame(row, check.names = FALSE)
    }
  }
  save_table(do.call(rbind, rows), paste0(key, "_table1"))
  nums <- Filter(function(v) !.lasda_is_cat(data[[v]]), variables)
  if (!is.null(group_by) && length(nums)) {
    out <- do.call(rbind, lapply(nums, function(v) do.call(rbind, lapply(split(data[[v]], data[[group_by]]), function(x) {
      x <- stats::na.omit(x); h <- stats::qt(0.975, length(x) - 1) * stats::sd(x) / sqrt(length(x))
      data.frame(variable = v, n = length(x), mean = round(mean(x), 4), ci_lower = round(mean(x) - h, 4), ci_upper = round(mean(x) + h, 4))
    }))))
    out$group <- sub("^[^.]*\\.", "", rownames(out)); rownames(out) <- NULL
    out <- out[c("variable", "group", "n", "mean", "ci_lower", "ci_upper")]
    save_table(out, paste0(key, "_by_group"))
    for (v in utils::head(unique(out$variable), 3)) {
      d <- out[out$variable == v, ]
      save_figure(paste0(key, "_by_group_", v), function() { b <- graphics::barplot(d$mean, names.arg = d$group, col = "#2346c4",
        ylim = range(0, d$ci_upper, d$ci_lower), main = paste0(v, " by ", group_by, " (mean, 95% CI)"))
        graphics::arrows(b, d$ci_lower, b, d$ci_upper, angle = 90, code = 3, length = 0.05) })
    }
    for (v in utils::head(Filter(function(v) .lasda_is_cat(data[[v]]), variables), 4)) {
      ct <- round(100 * prop.table(table(data[[group_by]], data[[v]]), 1), 1)
      save_table(data.frame(group = rownames(ct), as.data.frame.matrix(ct), check.names = FALSE), paste0(key, "_crosstab_", v))
    }
  }
  if (!is.null(time_var) && length(nums)) {
    tv <- data[[time_var]]
    period <- if (is.numeric(tv)) tv else format(as.Date(tv), "%Y-%m")
    tr <- stats::aggregate(data[utils::head(nums, 4)], list(period = period), mean, na.rm = TRUE)
    names(tr)[1] <- time_var
    save_table(tr, paste0(key, "_trend"))
    save_figure(paste0(key, "_trend"), function() graphics::matplot(seq_len(nrow(tr)), tr[-1], type = "b", pch = 16, lty = 1,
      xaxt = "n", xlab = time_var, ylab = "mean", main = paste("Trend over", time_var)))
  }
}

# ---------- explore patterns (no hypothesis) ----------

.lasda_assoc <- function(df, a, b) {
  d <- stats::na.omit(df[c(a, b)])
  if (nrow(d) < 10) return(NULL)
  na <- !.lasda_is_cat(d[[a]]); nb <- !.lasda_is_cat(d[[b]])
  if (na && nb) { ct <- suppressWarnings(stats::cor.test(d[[a]], d[[b]], method = "spearman", exact = FALSE))
    return(list("Spearman rho", unname(ct$estimate), ct$p.value)) }
  if (na || nb) { num <- if (na) a else b; cat <- if (na) b else a
    k <- stats::kruskal.test(d[[num]], factor(d[[cat]])); return(list("epsilon squared", unname(k$statistic) / (nrow(d) - 1), k$p.value)) }
  tab <- table(d[[a]], d[[b]])
  if (min(dim(tab)) < 2) return(NULL)
  ch <- suppressWarnings(stats::chisq.test(tab))
  list("Cramer's V", sqrt(unname(ch$statistic) / (sum(tab) * (min(dim(tab)) - 1))), ch$p.value)
}

lasda_explore <- function(item_id, kind, data, variables = names(data), outcome = NULL) {
  # Exploratory pattern-finding without a hypothesis: associations | segments | anomalies | drivers. Patterns are found
  # in one random half and re-checked in the other; p-values are corrected for many tests (false discovery rate).
  key <- tolower(item_id)
  set.seed(if (exists("SEED")) SEED else 42)
  n <- nrow(data)
  variables <- Filter(function(v) v %in% names(data) && !grepl("_outlier$", v) &&
    !((v == "id" || grepl("_id$", v)) && length(unique(data[[v]])) >= 0.9 * n), variables)
  if (kind == "associations") {
    half <- stats::runif(n) < 0.5; A <- data[half, ]; B <- data[!half, ]
    rows <- list()
    for (i in seq_along(variables)) for (j in seq_along(variables)) if (j > i) {
      a <- variables[i]; b <- variables[j]; ra <- .lasda_assoc(A, a, b); rb <- .lasda_assoc(B, a, b)
      if (!is.null(ra) && !is.null(rb)) rows[[length(rows) + 1]] <- data.frame(variable_1 = a, variable_2 = b, measure = ra[[1]],
        strength_discovery = round(ra[[2]], 4), p_discovery = ra[[3]], strength_confirmation = round(rb[[2]], 4), p_confirmation = rb[[3]])
    }
    t <- do.call(rbind, rows)
    t$p_discovery_fdr <- stats::p.adjust(t$p_discovery, "BH")
    t$confirmed <- t$p_discovery_fdr < 0.05 & t$p_confirmation < 0.05 & sign(t$strength_discovery) == sign(t$strength_confirmation)
    t <- t[order(-abs(t$strength_discovery)), ]
    save_table(utils::head(t, 25), paste0(key, "_associations"))
  } else if (kind == "segments") {
    nums <- Filter(function(v) !.lasda_is_cat(data[[v]]), variables)
    d <- stats::na.omit(data[nums]); X <- scale(d)
    idx <- if (nrow(X) > 2000) sample(nrow(X), 2000) else seq_len(nrow(X))
    D <- stats::dist(X[idx, ])
    scores <- vapply(2:6, function(k) mean(cluster::silhouette(stats::kmeans(X[idx, ], k, nstart = 10)$cluster, D)[, 3]), 0)
    best <- (2:6)[which.max(scores)]
    km <- stats::kmeans(X, best, nstart = 20)
    prof <- stats::aggregate(d, list(segment = km$cluster), mean)
    prof <- cbind(prof["segment"], n = as.vector(table(km$cluster)), round(prof[nums], 3))
    save_table(prof, paste0(key, "_segments"))
    save_table(data.frame(k = 2:6, silhouette = round(scores, 4)), paste0(key, "_segment_choice"))
    z <- t(scale(prof[nums], center = colMeans(d), scale = apply(d, 2, stats::sd)))
    save_figure(paste0(key, "_segments"), function() graphics::image(seq_along(nums), seq_len(best), z[, seq_len(best), drop = FALSE],
      col = grDevices::hcl.colors(11, "Blue-Red 3"), zlim = c(-1.5, 1.5), axes = FALSE, xlab = "", ylab = "segment",
      main = paste(best, "segments: difference from the average (SD units)")))
  } else if (kind == "anomalies") {
    nums <- Filter(function(v) !.lasda_is_cat(data[[v]]), variables)
    z <- abs(sapply(nums, function(v) { x <- data[[v]]; (x - stats::median(x, na.rm = TRUE)) / stats::mad(x, na.rm = TRUE) }))
    z[!is.finite(z)] <- NA
    flag <- z > 3.5
    save_table(data.frame(variable = nums, n_unusual = colSums(flag, na.rm = TRUE), pct_unusual = round(100 * colMeans(flag, na.rm = TRUE), 2)),
               paste0(key, "_anomalies"))
    top <- cbind(data, .n_unusual = rowSums(flag, na.rm = TRUE), .max_robust_z = round(apply(z, 1, max, na.rm = TRUE), 2))
    top <- top[top$.n_unusual > 0, ]
    save_table(utils::head(top[order(-top$.max_robust_z), ], 15), paste0(key, "_unusual_rows"))
  } else if (kind == "drivers") {
    preds <- utils::head(setdiff(variables, outcome), 8)
    d <- stats::na.omit(data[c(outcome, preds)])
    if (!is.numeric(d[[outcome]])) {   # a yes/no outcome: share of explained variance of the 0/1 version
      if (length(unique(d[[outcome]])) != 2) stop(outcome, ": drivers need a numeric or yes/no outcome")
      d[[outcome]] <- .lasda_binary(d[[outcome]])$y
    }
    r2 <- function(S) if (!length(S)) 0 else summary(stats::lm(stats::reformulate(vapply(S, function(v) .lasda_term(d, v), ""), outcome), d))$r.squared
    P <- length(preds)
    share <- vapply(preds, function(p) {
      others <- setdiff(preds, p); total <- 0
      for (k in 0:length(others)) {
        w <- factorial(k) * factorial(P - k - 1) / factorial(P)
        sets <- if (k == 0) list(character(0)) else utils::combn(others, k, simplify = FALSE)
        for (S in sets) total <- total + w * (r2(c(S, p)) - r2(S))
      }
      total
    }, 0)
    full <- r2(preds)
    t <- data.frame(driver = preds, share_of_r2 = round(share, 4), percent_of_explained = round(100 * share / full, 1))
    t <- t[order(-t$share_of_r2), ]
    save_table(t, paste0(key, "_drivers"))
    save_figure(paste0(key, "_drivers"), function() graphics::barplot(rev(t$percent_of_explained), names.arg = rev(t$driver), horiz = TRUE,
      las = 1, col = "#2346c4", xlab = "% of explained variance (Shapley)", main = sprintf("What drives %s (R2 = %.2f)", outcome, full)))
  } else stop(paste("Unknown exploration", kind))
}

# ---------- predictive (held-out test set, baseline, leakage checks) ----------
# Same steps, tables and checks as the Python library. Uses glmnet (ridge/lasso) and ranger (random forest), which
# LASDA installs on first use; gradient boosting is in the Python library only.

.lasda_prep_fit <- function(train, preds) {
  # Imputation values and category levels learned on the training cases only; returns a function that turns any
  # rows into a numeric model matrix with the same columns
  info <- lapply(preds, function(p) {
    x <- train[[p]]
    if (is.numeric(x)) list(num = TRUE, fill = stats::median(x, na.rm = TRUE))
    else {
      x <- as.character(x); tab <- sort(table(x), decreasing = TRUE)
      lv <- names(tab)[tab >= 5]; if (!length(lv)) lv <- names(tab)[1]
      list(num = FALSE, fill = names(tab)[1], levels = lv)
    }
  })
  names(info) <- preds
  function(d) {
    cols <- lapply(preds, function(p) {
      i <- info[[p]]; x <- d[[p]]
      if (i$num) { x <- as.numeric(x); x[is.na(x)] <- i$fill; m <- matrix(x, ncol = 1, dimnames = list(NULL, p)); return(m) }
      x <- as.character(x); x[is.na(x)] <- i$fill; x[!x %in% i$levels] <- i$levels[1]
      m <- sapply(i$levels[-1], function(l) as.numeric(x == l))
      if (!length(i$levels[-1])) return(NULL)
      m <- matrix(m, nrow = length(x)); colnames(m) <- paste0(p, "_", i$levels[-1]); m
    })
    do.call(cbind, Filter(Negate(is.null), cols))
  }
}

.lasda_auc <- function(y01, p) {
  r <- rank(p); n1 <- sum(y01 == 1); n0 <- sum(y01 == 0)
  if (!n1 || !n0) return(NA_real_)
  (sum(r[y01 == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

.lasda_pscore <- function(task, y, pred, proba, classes) {
  if (task == "regression") {
    return(c(RMSE = sqrt(mean((y - pred)^2)), MAE = mean(abs(y - pred)), R2 = 1 - sum((y - pred)^2) / sum((y - mean(y))^2)))
  }
  out <- c(accuracy = mean(pred == y), balanced_accuracy = mean(sapply(classes, function(c) if (any(y == c)) mean(pred[y == c] == c) else NA), na.rm = TRUE))
  if (length(unique(y)) < 2) return(out)
  if (task == "binary") {
    p1 <- proba[, classes[2]]; y1 <- as.numeric(y == classes[2])
    out <- c(out, AUC = .lasda_auc(y1, p1), Brier = mean((p1 - y1)^2))
  } else {
    out <- c(out, AUC = mean(sapply(classes, function(c) .lasda_auc(as.numeric(y == c), proba[, c])), na.rm = TRUE))
  }
  out
}

.lasda_pmodels <- function(task) {
  fam <- if (task == "regression") "gaussian" else if (task == "binary") "binomial" else "multinomial"
  glm_fit <- function(alpha) function(X, y, seed) {
    set.seed(seed)
    f <- glmnet::cv.glmnet(X, if (task == "regression") y else factor(y), family = fam, alpha = alpha, nfolds = 5)
    function(Xn) {
      if (task == "regression") return(list(pred = as.numeric(stats::predict(f, Xn, s = "lambda.min"))))
      pr <- stats::predict(f, Xn, s = "lambda.min", type = "response")
      pr <- if (task == "binary") cbind(1 - as.numeric(pr), as.numeric(pr)) else pr[, , 1]
      colnames(pr) <- levels(factor(y)); list(pred = colnames(pr)[max.col(pr, ties.method = "first")], proba = pr)
    }
  }
  base <- function(X, y, seed) {
    if (task == "regression") { m <- mean(y); return(function(Xn) list(pred = rep(m, nrow(Xn)))) }
    pr <- prop.table(table(factor(y))); top <- names(pr)[which.max(pr)]
    function(Xn) list(pred = rep(top, nrow(Xn)), proba = matrix(rep(as.numeric(pr), each = nrow(Xn)), nrow(Xn), dimnames = list(NULL, names(pr))))
  }
  rf <- function(X, y, seed) {
    d <- data.frame(X, check.names = TRUE); d$.y <- if (task == "regression") y else factor(y)
    f <- ranger::ranger(.y ~ ., data = d, num.trees = 200, min.node.size = 5, seed = seed,
                        probability = task != "regression", num.threads = 1)
    function(Xn) {
      p <- stats::predict(f, data.frame(Xn, check.names = TRUE))$predictions
      if (task == "regression") return(list(pred = as.numeric(p)))
      list(pred = colnames(p)[max.col(p, ties.method = "first")], proba = p)
    }
  }
  if (task == "regression")
    return(list("Baseline (training mean)" = base, "Ridge regression" = glm_fit(0), "Lasso regression" = glm_fit(1), "Random forest" = rf))
  list("Baseline (most common class)" = base, "Logistic regression (ridge)" = glm_fit(0), "Random forest" = rf)
}

lasda_predict <- function(item_id, data, outcome, predictors = setdiff(names(data), outcome), time_var = NULL,
                          test_share = 0.2, folds = 5) {
  # Predict an outcome for cases the model has not seen, honestly: test cases set aside first (random, stratified, or
  # the latest by time_var); models compared by k-fold CV on the training cases with preprocessing learned inside each
  # fold; the simplest model within one standard error of the best is chosen and scored once on the test cases next
  # to a baseline, with bootstrap 95% CIs; leakage checks; permutation importance; partial dependence.
  for (pk in c("glmnet", "ranger")) if (!requireNamespace(pk, quietly = TRUE))
    stop("The R package ", pk, " is needed for predictive analysis: install.packages(\"", pk, "\")")
  key <- tolower(item_id)
  seed <- if (exists("SEED")) SEED else 42
  set.seed(seed)
  if (!outcome %in% names(data)) stop("Not in the data: ", outcome)
  predictors <- unique(Filter(function(p) p %in% names(data) && p != outcome && !identical(p, time_var) && !grepl("_outlier$", p), predictors))
  d <- data[!is.na(data[[outcome]]), c(outcome, predictors, time_var), drop = FALSE]
  predictors <- Filter(function(p) any(!is.na(d[[p]])), predictors)
  yr <- d[[outcome]]
  if (length(unique(yr)) < 2) stop(outcome, " has only one value in the prepared data: there is nothing to predict. ",
                                   "Check the data preparation (a recode may have gone wrong).")
  task <- if (is.numeric(yr) && length(unique(yr)) > 2) "regression" else if (length(unique(yr)) == 2) "binary" else "multiclass"
  y <- if (task == "regression") as.numeric(yr) else as.character(yr)
  classes <- if (task == "regression") NULL else sort(unique(y))
  if (task != "regression" && min(table(y)) < 10) stop(outcome, ": every category needs at least 10 cases to predict it; merge rare categories.")
  n <- nrow(d)

  # 1. Set the test cases aside
  if (!is.null(time_var)) {
    tt <- d[[time_var]]; if (!is.numeric(tt)) tt <- as.numeric(as.Date(as.character(tt)))
    ord <- order(tt); cut <- round(n * (1 - test_share)); tr <- ord[seq_len(cut)]; te <- ord[(cut + 1):n]
    split_text <- sprintf("latest %.0f%% of cases by %s (training on earlier cases only)", 100 * test_share, time_var)
  } else {
    idx <- sample(n)
    if (task != "regression") {
      te <- unlist(lapply(classes, function(c) { i <- idx[y[idx] == c]; i[seq_len(max(1, round(length(i) * test_share)))] }))
      tr <- setdiff(idx, te)
    } else { nt <- round(n * test_share); te <- idx[seq_len(nt)]; tr <- idx[-seq_len(nt)] }
    split_text <- sprintf("random %.0f%% of cases%s", 100 * test_share, if (task != "regression") " (stratified by outcome)" else "")
  }
  Dtr <- d[tr, , drop = FALSE]; Dte <- d[te, , drop = FALSE]; ytr <- y[tr]; yte <- y[te]
  metric <- if (task == "regression") "RMSE" else "AUC"
  sign <- if (task == "regression") -1 else 1
  better <- function(a, b) if (task == "regression") a < b else a > b

  # 2. Compare models by cross-validation on the training cases only (preprocessing learned inside each fold)
  ntr <- length(tr)
  fold_of <- if (!is.null(time_var)) {
    blk <- cut(seq_len(ntr), folds + 1, labels = FALSE); blk   # expanding window: train on blocks 1..k, test on k+1
  } else if (task != "regression") {
    f <- integer(ntr); for (c in classes) { i <- which(ytr == c); f[i] <- sample(rep_len(seq_len(folds), length(i))) }; f
  } else sample(rep_len(seq_len(folds), ntr))
  models <- .lasda_pmodels(task)
  fit_predict <- function(m, A, ya, B) {
    prep <- .lasda_prep_fit(A, predictors)
    pf <- models[[m]](prep(A), ya, seed)
    pf(prep(B))
  }
  rows <- lapply(names(models), function(m) {
    ks <- if (!is.null(time_var)) seq_len(folds) else seq_len(folds)
    s <- sapply(ks, function(k) {
      tri <- if (!is.null(time_var)) which(fold_of <= k) else which(fold_of != k)
      tei <- if (!is.null(time_var)) which(fold_of == k + 1) else which(fold_of == k)
      r <- fit_predict(m, Dtr[tri, , drop = FALSE], ytr[tri], Dtr[tei, , drop = FALSE])
      .lasda_pscore(task, ytr[tei], r$pred, r$proba, classes)[[metric]]
    })
    data.frame(model = m, mean = round(mean(s, na.rm = TRUE), 4), se = round(stats::sd(s, na.rm = TRUE) / sqrt(sum(!is.na(s))), 4))
  })
  tab <- do.call(rbind, rows)
  cand <- tab[-1, ]
  best <- cand[if (task == "regression") which.min(cand$mean) else which.max(cand$mean), ]
  limit <- best$mean - sign * best$se
  chosen <- cand$model[which(!sapply(cand$mean, function(v) better(limit, v)))[1]]
  out_tab <- data.frame(model = tab$model, tab$mean, tab$se, chosen = tab$model == chosen)
  names(out_tab)[2:3] <- c(paste0("cv_", metric, "_mean"), paste0("cv_", metric, "_se"))
  save_table(out_tab, paste0(key, "_models"))

  # 3. Score the chosen model and the baseline once on the test cases
  prep <- .lasda_prep_fit(Dtr, predictors)
  Xtr <- prep(Dtr); Xte <- prep(Dte)
  model <- models[[chosen]](Xtr, ytr, seed); basem <- models[[1]](Xtr, ytr, seed)
  r <- model(Xte); b <- basem(Xte); rt <- model(Xtr)
  sc <- .lasda_pscore(task, yte, r$pred, r$proba, classes); bsc <- .lasda_pscore(task, yte, b$pred, b$proba, classes)
  trn <- .lasda_pscore(task, ytr, rt$pred, rt$proba, classes)
  boots <- matrix(NA, 1000, length(sc), dimnames = list(NULL, names(sc))); diff <- rep(NA, 1000)
  for (i in 1:1000) {
    j <- sample(length(yte), replace = TRUE)
    if (task != "regression" && length(unique(yte[j])) < length(classes)) next
    s1 <- .lasda_pscore(task, yte[j], r$pred[j], if (is.null(r$proba)) NULL else r$proba[j, , drop = FALSE], classes)
    s0 <- .lasda_pscore(task, yte[j], b$pred[j], if (is.null(b$proba)) NULL else b$proba[j, , drop = FALSE], classes)
    boots[i, ] <- s1[names(sc)]; diff[i] <- s1[[metric]] - s0[[metric]]
  }
  q <- function(x) stats::quantile(x, c(0.025, 0.975), na.rm = TRUE)
  test <- do.call(rbind, lapply(names(sc), function(k) data.frame(metric = k, chosen_model = round(sc[[k]], 4),
    ci_lower = round(q(boots[, k])[[1]], 4), ci_upper = round(q(boots[, k])[[2]], 4), baseline = round(bsc[[k]], 4),
    training_cases = round(trn[[k]], 4))))
  test <- rbind(test, data.frame(metric = paste(metric, "gain over baseline"), chosen_model = round(sc[[metric]] - bsc[[metric]], 4),
    ci_lower = round(q(diff)[[1]], 4), ci_upper = round(q(diff)[[2]], 4), baseline = NA, training_cases = NA))
  test <- cbind(model = chosen, test, n_train = length(ytr), n_test = length(yte), test_set = split_text)
  save_table(test, paste0(key, "_test"))

  # 4. Leakage and overfitting checks
  checks <- list()
  hit <- Filter(function(p) grepl(tolower(outcome), tolower(p), fixed = TRUE), predictors)
  checks[[1]] <- .lasda_row("Predictor names that contain the outcome name", length(hit), NA, !length(hit),
    paste0(paste(hit, collapse = ", "), ": make sure these are not the outcome itself or computed from it."))
  id_like <- function(p) {
    s <- stats::na.omit(d[[p]]); nm <- tolower(p)
    if (nm == "id" || grepl("_id$", nm) || grepl("^id_", nm)) return(TRUE)
    if (!length(s) || length(unique(s)) < 0.95 * length(s)) return(FALSE)
    if (!is.numeric(s)) return(TRUE)
    all(s == round(s)) && max(s) - min(s) + 1 == length(unique(s))
  }
  ids <- Filter(id_like, predictors)
  checks[[2]] <- .lasda_row("ID-like predictors (a different value for almost every case)", length(ids), NA, !length(ids),
    paste0(paste(ids, collapse = ", "), ": identifiers do not generalise; remove them from the predictors."))
  solo <- Filter(function(p) {
    dd <- stats::na.omit(data.frame(x = d[[p]], y = y))
    if (nrow(dd) < 20) return(FALSE)
    if (task == "regression" && is.numeric(dd$x)) return(abs(stats::cor(dd$x, dd$y)) > 0.95)
    g <- if (is.numeric(dd$x) && length(unique(dd$x)) > 20) cut(rank(dd$x, ties.method = "first"), 20) else as.character(dd$x)
    if (task == "regression") return(sqrt(max(0, 1 - stats::var(dd$y - stats::ave(dd$y, g)) / stats::var(dd$y))) > 0.95)
    hitr <- sum(tapply(dd$y, g, function(v) max(table(v)))) / nrow(dd)
    maj <- max(table(dd$y)) / nrow(dd)
    maj < 1 && (hitr - maj) / (1 - maj) > 0.9
  }, predictors)
  checks[[3]] <- .lasda_row("A single predictor predicts the outcome almost perfectly", length(solo), NA, !length(solo),
    paste0(paste(solo, collapse = ", "), ": this is usually leakage (the predictor is measured after, or is part of, the outcome)."))
  if (is.null(time_var)) {
    keyc <- c(predictors, outcome)
    trk <- do.call(paste, c(lapply(Dtr[keyc], as.character), sep = "\r"))
    dup <- sum(do.call(paste, c(lapply(Dte[keyc], as.character), sep = "\r")) %in% trk)
    checks[[length(checks) + 1]] <- .lasda_row("Test cases that also appear in the training cases", dup, NA, dup <= 0.01 * length(te),
      "Duplicate rows inflate the test score; remove duplicates in data preparation.")
  }
  cv_best <- tab$mean[tab$model == chosen]; cv_se <- tab$se[tab$model == chosen]
  tol <- 3 * cv_se + 0.02 * abs(cv_best) + 0.02 * abs(bsc[[metric]])
  checks[[length(checks) + 1]] <- .lasda_row(sprintf("Test %s far better than cross-validated %s", metric, metric), sc[[metric]] - cv_best, NA,
    !(better(sc[[metric]], cv_best) && abs(sc[[metric]] - cv_best) > tol),
    "A lucky or leaky test set: check how the test cases were chosen and for duplicates.")
  checks[[length(checks) + 1]] <- .lasda_row(sprintf("Test %s far worse than cross-validated %s", metric, metric), sc[[metric]] - cv_best, NA,
    !(better(cv_best, sc[[metric]]) && abs(sc[[metric]] - cv_best) > tol + 0.03 * abs(cv_best)),
    paste0("The test cases differ from the training cases", if (!is.null(time_var)) " (the pattern changed over time)" else "",
           "; the test score is the honest one."))

  # 5. Permutation importance on the test cases
  imp <- do.call(rbind, lapply(predictors, function(p) {
    drops <- sapply(1:10, function(i) {
      D2 <- Dte; D2[[p]] <- D2[[p]][sample(nrow(D2))]
      r2 <- model(prep(D2)); s2 <- .lasda_pscore(task, yte, r2$pred, r2$proba, classes)[[metric]]
      sign * (sc[[metric]] - s2)
    })
    data.frame(predictor = p, importance = round(mean(drops), 4), sd = round(stats::sd(drops), 4))
  }))
  imp <- imp[order(-imp$importance), ]
  save_table(imp, paste0(key, "_importance"))
  pos <- pmax(imp$importance, 0)
  near <- if (task == "regression") sc[["R2"]] >= 0.95 else sc[[metric]] >= 0.97
  dominant <- if (near && sum(pos) > 0 && pos[1] >= 0.8 * sum(pos)) imp$predictor[1] else character(0)
  checks[[length(checks) + 1]] <- .lasda_row("A near-perfect test score that rests on one predictor", if (sum(pos) > 0) pos[1] / sum(pos) else 0,
    NA, !length(dominant), paste0(paste(dominant, collapse = ", "), ": real outcomes are rarely this predictable from one variable; ",
                                  "check that it is measured before the outcome and is not a consequence of it."))
  solo <- unique(c(solo, dominant))
  beats <- if (task == "regression") q(diff)[[2]] < 0 else q(diff)[[1]] > 0
  checks[[length(checks) + 1]] <- .lasda_row("The chosen model beats the baseline on the test cases (with no leaking predictor)",
    sc[[metric]] - bsc[[metric]], NA, isTRUE(beats) && !length(solo),
    if (length(solo)) paste0("The score comes from a leaking predictor (", paste(solo, collapse = ", "), "): remove it and run again; this score cannot be trusted.")
    else "The predictors add no reliable predictive value over the baseline in this data.")
  save_table(do.call(rbind, checks), paste0(key, "_checks"))
  top <- utils::head(imp, 12)
  save_figure(paste0(key, "_importance"), function() {
    graphics::par(mar = c(4, 10, 3, 1))
    graphics::barplot(rev(top$importance), names.arg = rev(top$predictor), horiz = TRUE, las = 1, col = "#2346c4",
      xlab = if (task == "regression") "rise in test RMSE when the predictor is shuffled" else paste("drop in test", metric, "when the predictor is shuffled"),
      main = paste("What the", tolower(chosen), "relies on"))
  })

  # 6. Partial dependence for the top numeric predictors (one shared scale)
  tops <- utils::head(Filter(function(p) is.numeric(d[[p]]), imp$predictor), 3)
  if (length(tops)) {
    smp <- Dtr[sample(nrow(Dtr), min(nrow(Dtr), 500)), , drop = FALSE]
    curves <- lapply(tops, function(p) {
      grid <- unique(stats::quantile(Dtr[[p]], seq(0.05, 0.95, length.out = 15), na.rm = TRUE))
      v <- sapply(grid, function(g) { s <- smp; s[[p]] <- g; r2 <- model(prep(s))
        if (task == "regression") mean(r2$pred) else mean(r2$proba[, ncol(r2$proba)]) })
      list(p = p, grid = grid, v = v)
    })
    yl <- range(unlist(lapply(curves, `[[`, "v")))
    save_figure(paste0(key, "_dependence"), function() {
      graphics::par(mfrow = c(1, length(curves)), oma = c(0, 0, 2, 0))
      for (cv in curves) graphics::plot(cv$grid, cv$v, type = "l", col = "#2346c4", lwd = 2, ylim = yl, xlab = cv$p,
        ylab = if (task == "regression") paste("predicted", outcome) else paste0("P(", outcome, " = ", utils::tail(classes, 1), ")"))
      graphics::mtext("Partial dependence (association in this data, not a causal effect)", outer = TRUE)
    }, width = 3.2 * length(curves) + 1, height = 3.6)
  }

  # 7. Fit on the test cases
  save_figure(paste0(key, "_fit"), function() {
    if (task == "regression") {
      graphics::plot(yte, r$pred, pch = 16, cex = 0.6, col = grDevices::adjustcolor("#2346c4", 0.5),
        xlab = paste("actual", outcome), ylab = "predicted", main = "Test cases: actual vs predicted"); graphics::abline(0, 1, col = "#667085")
    } else if (task == "binary") {
      p1 <- r$proba[, classes[2]]; br <- unique(stats::quantile(p1, seq(0, 1, 0.1)))
      g <- cut(p1, br, include.lowest = TRUE)
      graphics::plot(tapply(p1, g, mean), tapply(yte == classes[2], g, mean), type = "b", pch = 16, col = "#2346c4",
        xlim = c(0, 1), ylim = c(0, 1), xlab = "predicted probability", ylab = "observed share", main = "Test cases: calibration")
      graphics::abline(0, 1, col = "#667085")
    } else {
      cm <- table(factor(yte, classes), factor(r$pred, classes))
      graphics::image(seq_along(classes), seq_along(classes), t(cm)[, rev(seq_along(classes))], col = grDevices::hcl.colors(20, "Blues", rev = TRUE),
        axes = FALSE, xlab = "predicted", ylab = "actual", main = "Test cases: confusion matrix")
      graphics::axis(1, seq_along(classes), classes); graphics::axis(2, seq_along(classes), rev(classes), las = 1)
    }
  })
  invisible(model)
}

# ---------- forecasting (one series over time; base R: arima and HoltWinters) ----------

.lasda_period <- function(t, f) {
  switch(f, D = t, W = t - (as.integer(format(t, "%u")) - 1),
         M = as.Date(format(t, "%Y-%m-01")),
         Q = as.Date(sprintf("%s-%02d-01", format(t, "%Y"), (as.integer(format(t, "%m")) - 1) %/% 3 * 3 + 1)),
         Y = as.Date(format(t, "%Y-01-01")))
}
.lasda_plabel <- function(p, f) switch(f, D = format(p), W = format(p), M = format(p, "%Y-%m"),
  Q = paste0(format(p, "%Y"), "-Q", (as.integer(format(p, "%m")) - 1) %/% 3 + 1), Y = format(p, "%Y"))
.lasda_pby <- c(D = "day", W = "week", M = "month", Q = "quarter", Y = "year")

lasda_forecast <- function(item_id, data, outcome, time_var, horizon = NULL, agg = "sum", freq = NULL, origins = 3) {
  # Forecast one series honestly: the outcome summed (or averaged) per period; the last `horizon` periods held out;
  # naive, seasonal naive, exponential smoothing (Holt-Winters) and ARIMA compared by rolling origin on the earlier
  # periods; the best scored once on the held-out periods next to the seasonal naive baseline; then refitted on all
  # periods to forecast ahead with 80% and 95% intervals. Same tables and figure as the Python library.
  key <- tolower(item_id)
  d <- data[!is.na(data[[outcome]]) & !is.na(data[[time_var]]), c(time_var, outcome)]
  tt <- d[[time_var]]
  t <- if (is.numeric(tt) && all(tt >= 1000 & tt <= 3000) && all(tt == round(tt))) as.Date(paste0(tt, "-01-01")) else as.Date(as.character(tt))
  d <- d[!is.na(t), ]; t <- t[!is.na(t)]
  if (is.null(freq)) {
    freq <- "Y"
    for (f in c("D", "W", "M", "Q", "Y")) {
      p <- .lasda_period(t, f); span <- length(seq(min(p), max(p), by = .lasda_pby[[f]]))
      if (length(unique(p)) >= 0.9 * span) { freq <- f; break }
    }
  }
  unit <- .lasda_pby[[freq]]; m <- c(D = 7, W = 52, M = 12, Q = 4, Y = 1)[[freq]]
  p <- .lasda_period(t, freq)
  s <- tapply(d[[outcome]], p, if (agg == "mean") mean else sum)
  full <- seq(min(p), max(p), by = unit)
  y_all <- as.numeric(s[format(full)]); filled <- sum(is.na(y_all))
  if (filled) y_all <- stats::approx(seq_along(y_all), y_all, seq_along(y_all), rule = 2)$y
  n <- length(y_all)
  if (n < 12) stop(outcome, ": ", n, " ", unit, "s is too short to forecast honestly (needs at least 12).")
  seasonal <- m > 1 && n >= 3 * m
  h <- if (!is.null(horizon)) horizon else if (m > 1 && m <= 12) m else if (m == 1) 4 else min(m, 13)
  h <- max(1, min(h, n %/% 4))
  lag <- if (seasonal) m else 1
  aorder <- NULL
  naive <- function(y, h) list(f = rep(utils::tail(y, 1), h), se = stats::sd(diff(y)) * sqrt(seq_len(h)))
  snaive <- function(y, h) {
    if (!seasonal) return(naive(y, h))
    e <- y[(m + 1):length(y)] - y[1:(length(y) - m)]
    list(f = rep_len(utils::tail(y, m), h), se = stats::sd(e) * sqrt(floor((seq_len(h) - 1) / m) + 1))
  }
  hw <- function(y, h) {
    fit <- stats::HoltWinters(stats::ts(y, frequency = if (seasonal) m else 1), gamma = if (seasonal) NULL else FALSE)
    pr <- stats::predict(fit, h, prediction.interval = TRUE, level = 0.95)
    list(f = as.numeric(pr[, "fit"]), se = as.numeric(pr[, "upr"] - pr[, "fit"]) / 1.96)
  }
  sarg <- if (seasonal && m <= 12) list(order = c(0, 1, 1), period = m) else list(order = c(0, 0, 0))
  ar <- function(y, h) {
    if (is.null(aorder)) {   # the order is chosen once, by AIC on the training periods
      best <- NULL; bestaic <- Inf
      for (pp in 0:2) for (dd in 0:1) for (qq in 0:1) {
        f <- tryCatch(suppressWarnings(stats::arima(y, order = c(pp, dd, qq), seasonal = sarg, method = "ML")), error = function(e) NULL)
        if (!is.null(f) && f$aic < bestaic) { bestaic <- f$aic; best <- c(pp, dd, qq) }
      }
      aorder <<- best
    }
    pr <- stats::predict(suppressWarnings(stats::arima(y, order = aorder, seasonal = sarg, method = "ML")), n.ahead = h)
    list(f = as.numeric(pr$pred), se = as.numeric(pr$se))
  }
  methods <- list("Naive (last value)" = naive)
  if (seasonal) methods[["Seasonal naive (same period last cycle)"]] <- snaive
  methods[["Exponential smoothing (Holt-Winters)"]] <- hw
  methods[["ARIMA (order chosen by AIC)"]] <- ar
  train <- y_all[1:(n - h)]; test <- y_all[(n - h + 1):n]
  scale <- mean(abs(diff(train, lag = lag))); if (!is.finite(scale) || scale == 0) scale <- 1
  invisible(tryCatch(ar(train, 1), error = function(e) NULL))

  # 1. Rolling origin on the training periods
  starts <- Filter(function(st) st >= max(2 * lag + 2, 8), length(train) - h * (origins:1))
  tab <- do.call(rbind, lapply(names(methods), function(nm) {
    errs <- sapply(starts, function(st) tryCatch({
      fc <- methods[[nm]](train[1:st], h)$f; obs <- train[(st + 1):min(st + h, length(train))]
      mean(abs(obs - fc[seq_along(obs)]))
    }, error = function(e) NA))
    data.frame(method = nm, rolling_origin_MAE = if (all(is.na(errs))) NA else round(mean(errs, na.rm = TRUE), 4),
               origins = length(starts), chosen = FALSE,
               detail = if (nm == "ARIMA (order chosen by AIC)" && !is.null(aorder))
                 paste0("order (", paste(aorder, collapse = " "), ")", if (seasonal && m <= 12) paste0(" with seasonal (0 1 1) every ", m) else "") else "")
  }))
  ok <- tab[!is.na(tab$rolling_origin_MAE), ]
  chosen <- if (nrow(ok)) ok$method[which.min(ok$rolling_origin_MAE)] else "Naive (last value)"
  tab$chosen <- tab$method == chosen
  save_table(tab, paste0(key, "_models"))

  # 2. Held-out periods
  base_name <- if (seasonal) "Seasonal naive (same period last cycle)" else "Naive (last value)"
  r <- methods[[chosen]](train, h); b <- methods[[base_name]](train, h)
  score <- function(f) c(MAE = mean(abs(test - f)), RMSE = sqrt(mean((test - f)^2)), MASE = mean(abs(test - f)) / scale)
  sc <- score(r$f); bsc <- score(b$f)
  cover <- if (all(is.finite(r$se))) mean(abs(test - r$f) <= 1.96 * r$se) else NA
  labels <- .lasda_plabel(full, freq)
  tt2 <- data.frame(method = chosen, metric = c(names(sc), "95% interval coverage of held-out periods"),
                    chosen_method = round(c(sc, cover), 4), baseline = c(round(bsc, 4), NA), baseline_method = base_name,
                    held_out = sprintf("last %d %ss (%s to %s)", h, unit, labels[n - h + 1], labels[n]))
  save_table(tt2, paste0(key, "_test"))

  # 3. Forecast ahead from all periods
  fut <- methods[[chosen]](y_all, h)
  ahead <- seq(max(full), by = unit, length.out = h + 1)[-1]
  fdf <- data.frame(period = .lasda_plabel(ahead, freq), forecast = round(fut$f, 4),
                    lower_80 = round(fut$f - 1.2816 * fut$se, 4), upper_80 = round(fut$f + 1.2816 * fut$se, 4),
                    lower_95 = round(fut$f - 1.96 * fut$se, 4), upper_95 = round(fut$f + 1.96 * fut$se, 4))
  names(fdf)[1] <- unit
  save_table(fdf, paste0(key, "_forecast"))

  # 4. Checks
  checks <- rbind(
    .lasda_row("Length of the series", n, NA, if (m > 1) n >= max(24, 2 * m + h) else n >= 15,
      sprintf("Only %d %ss: forecasts and their intervals are unreliable; seasonality needs at least 2-3 full cycles.", n, unit)),
    .lasda_row("Missing periods filled by interpolation", filled, NA, filled <= 0.05 * n,
      sprintf("%d of %d %ss had no data and were interpolated; check whether they are true zeros or gaps.", filled, n, unit)),
    .lasda_row("The chosen method beats the baseline on the held-out periods", sc[["MAE"]] - bsc[["MAE"]], NA, sc[["MAE"]] < bsc[["MAE"]],
      if (chosen == base_name) "No method beat the simple baseline in the rolling-origin comparison, so the baseline forecast is shown: the series has no pattern beyond its last values."
      else "The simple baseline forecasts as well on the held-out periods: treat these forecasts with caution."),
    .lasda_row("Held-out periods inside the 95% intervals", cover, NA, is.na(cover) || cover >= 0.7,
      "Fewer held-out values fell inside the intervals than expected: the intervals are too narrow."))
  save_table(checks, paste0(key, "_checks"))

  # 5. Figure
  save_figure(paste0(key, "_forecast"), function() {
    x <- seq_len(n); xf <- n + seq_len(h)
    graphics::plot(x, y_all, type = "l", col = "#344054", xlim = c(1, n + h),
      ylim = range(c(y_all, fut$f - 1.96 * fut$se, fut$f + 1.96 * fut$se)), xaxt = "n", xlab = "", ylab = outcome,
      main = sprintf("%s: forecast for the next %d %ss", outcome, h, unit))
    graphics::polygon(c(xf, rev(xf)), c(fut$f - 1.96 * fut$se, rev(fut$f + 1.96 * fut$se)), col = grDevices::adjustcolor("#2346c4", 0.15), border = NA)
    graphics::polygon(c(xf, rev(xf)), c(fut$f - 1.2816 * fut$se, rev(fut$f + 1.2816 * fut$se)), col = grDevices::adjustcolor("#2346c4", 0.25), border = NA)
    graphics::lines(xf, fut$f, col = "#2346c4", lwd = 2)
    graphics::lines((n - h + 1):n, r$f, col = "#b54708", lty = 2)
    at <- unique(round(seq(1, n + h, length.out = 6)))
    graphics::axis(1, at, c(labels, .lasda_plabel(ahead, freq))[at], las = 2, cex.axis = 0.7)
    graphics::legend("topleft", c(paste(outcome, "(", agg, "per", unit, ")"), "held-out test forecast", "forecast with 80% / 95% intervals"),
      col = c("#344054", "#b54708", "#2346c4"), lty = c(1, 2, 1), bty = "n", cex = 0.7)
  }, width = 7, height = 4)
  invisible(fdf)
}

# ---------- Prescriptive: what-if scenarios and budget allocation from a fitted model ----------
.lasda_change <- function(spec) {
  s <- gsub(" ", "", as.character(spec))
  if (startsWith(s, "=")) return(list(op = "set", v = as.numeric(substring(s, 2))))
  if (endsWith(s, "%")) return(list(op = "pct", v = as.numeric(sub("%$", "", s))))
  list(op = "add", v = as.numeric(s))
}
.lasda_apply_changes <- function(d, changes) {
  for (l in names(changes)) {
    ch <- .lasda_change(changes[[l]]); x <- as.numeric(d[[l]])
    d[[l]] <- switch(ch$op, pct = x * (1 + ch$v / 100), add = x + ch$v, set = rep(ch$v, length(x)))
  }
  d
}
.lasda_presc_fit <- function(d, outcome, levers, controls, binary, curved = FALSE) {
  terms <- c(if (curved) paste0(levers, " + I(", levers, "^2)") else levers, vapply(controls, function(v) .lasda_term(d, v), ""))
  f <- stats::as.formula(paste(outcome, "~", paste(terms, collapse = " + ")))
  if (binary) stats::glm(f, stats::binomial(), d) else stats::lm(f, d)
}
.lasda_pmean <- function(fit, d) mean(stats::predict(fit, newdata = d, type = "response"))
.lasda_greedy <- function(fit, d, levers, costs, bounds, budget, goal, steps = 20) {
  sgn <- if (goal == "max") 1 else -1
  alloc <- setNames(pmax(0, vapply(levers, function(l) bounds[[l]][1], 0)), levers)
  spent <- sum(costs[levers] * alloc)
  cur <- .lasda_pmean(fit, .lasda_apply_changes(d, as.list(alloc)))
  step <- setNames(vapply(levers, function(l) (bounds[[l]][2] - max(0, bounds[[l]][1])) / steps, 0), levers)
  for (i in seq_len(steps * length(levers))) {
    best <- NULL; best_ratio <- 0; best_val <- NA
    for (l in levers) {
      if (step[l] <= 0 || alloc[l] + step[l] > bounds[[l]][2] + 1e-12 || spent + costs[l] * step[l] > budget + 1e-9) next
      trial <- alloc; trial[l] <- trial[l] + step[l]
      val <- .lasda_pmean(fit, .lasda_apply_changes(d, as.list(trial)))
      gain <- sgn * (val - cur)
      ratio <- if (costs[l] > 0) gain / (costs[l] * step[l]) else if (gain > 0) Inf else 0
      if (gain > 1e-12 && ratio > best_ratio) { best <- l; best_ratio <- ratio; best_val <- val }
    }
    if (is.null(best)) break
    alloc[best] <- alloc[best] + step[best]; spent <- spent + costs[best] * step[best]; cur <- best_val
  }
  list(alloc = alloc, spent = spent, value = cur)
}
lasda_prescribe <- function(item_id, data, outcome, levers, controls = c(), scenarios = NULL, costs = NULL, bounds = NULL,
                            budget = NULL, goal = "max", assumption_accepted = FALSE, n_boot = 300) {
  # What would happen if we changed what we can change? The same method, tables and checks as the Python library:
  # scenarios list(name = list(lever = "+10%" | "-5" | "=3")); budget with costs list(lever = cost per unit) and
  # bounds list(lever = c(min change, max change)). Causal only if the researcher's assumption holds.
  key <- tolower(item_id)
  seed <- if (exists("SEED")) SEED else 42; alpha <- if (exists("ALPHA")) ALPHA else 0.05
  set.seed(seed)
  levers <- unique(levers[nzchar(levers)])
  controls <- setdiff(unique(controls[nzchar(controls)]), c(levers, outcome))
  if (!length(levers)) stop("Name at least one lever: a variable the organisation can change.")
  d <- .lasda_clean(data, c(outcome, levers, controls))
  not_num <- levers[!vapply(levers, function(l) is.numeric(d[[l]]), TRUE)]
  if (length(not_num)) stop(paste0("Levers must be numbers that can be changed (e.g. price, staff hours): ",
                                   paste(not_num, collapse = ", "), " are categories."))
  binary <- length(unique(d[[outcome]])) == 2
  one <- NULL
  if (binary) { b <- .lasda_binary(d[[outcome]]); d[[outcome]] <- b$y; one <- b$one }
  else if (!is.numeric(d[[outcome]])) stop(paste(outcome, "must be a number or a yes/no outcome."))
  if (nrow(d) < 30) stop(paste("Only", nrow(d), "complete cases: too few to fit the model."))
  fit <- .lasda_presc_fit(d, outcome, levers, controls, binary)
  what <- if (binary) paste0("P(", outcome, " = ", one, ")") else paste("mean", outcome)
  base <- .lasda_pmean(fit, d)
  co <- summary(fit)$coefficients
  save_table(data.frame(term = rownames(co), estimate = co[, 1], std_error = co[, 2], statistic = co[, 3], p_value = co[, 4],
                        stringsAsFactors = FALSE), paste0(key, "_model"))
  lo <- vapply(levers, function(l) min(d[[l]]), 0); hi <- vapply(levers, function(l) max(d[[l]]), 0)
  outside <- function(ch) mean(apply(vapply(levers, function(l) ch[[l]] < lo[l] - 1e-9 | ch[[l]] > hi[l] + 1e-9,
                                            logical(nrow(ch))), 1, any))
  scenarios <- Filter(length, lapply(if (is.null(scenarios)) list() else scenarios, function(ch) ch[intersect(names(ch), levers)]))
  do_opt <- !is.null(budget) && length(costs)
  if (do_opt) {
    olev <- intersect(names(costs), levers)
    costs <- setNames(vapply(olev, function(l) as.numeric(costs[[l]]), 0), olev)
    bounds <- setNames(lapply(olev, function(l) as.numeric(if (!is.null(bounds[[l]])) bounds[[l]] else c(0, stats::sd(d[[l]])))), olev)
    budget <- as.numeric(budget)
    opt <- .lasda_greedy(fit, d, olev, costs, bounds, budget, goal)
    top <- if (any(opt$alloc > 0)) names(which.max(opt$alloc * pmax(costs[olev], 1e-9))) else NULL
  }
  sc_vals <- vapply(scenarios, function(ch) .lasda_pmean(fit, .lasda_apply_changes(d, ch)), 0)
  boot <- lapply(scenarios, function(x) numeric(0)); boot_opt <- numeric(0); same_top <- logical(0)
  for (b in seq_len(n_boot)) {
    db <- d[sample.int(nrow(d), nrow(d), replace = TRUE), , drop = FALSE]
    fb <- tryCatch(suppressWarnings(.lasda_presc_fit(db, outcome, levers, controls, binary)), error = function(e) NULL)
    if (is.null(fb)) next
    bb <- .lasda_pmean(fb, d)
    for (k in names(scenarios)) boot[[k]] <- c(boot[[k]], .lasda_pmean(fb, .lasda_apply_changes(d, scenarios[[k]])) - bb)
    if (do_opt) {
      boot_opt <- c(boot_opt, .lasda_pmean(fb, .lasda_apply_changes(d, as.list(opt$alloc))) - bb)
      if (b <= 100 && !is.null(top)) {
        ab <- .lasda_greedy(fb, d, olev, costs, bounds, budget, goal, steps = 10)$alloc
        same_top <- c(same_top, any(ab > 0) && names(which.max(ab * pmax(costs[olev], 1e-9))) == top)
      }
    }
  }
  ci <- function(x) if (length(x) >= 20) unname(stats::quantile(x, c(0.025, 0.975))) else c(NA, NA)
  checks <- rbind(
    .lasda_row("Causal assumption accepted by the researcher", NA, NA, isTRUE(assumption_accepted),
               "Not accepted: read every result here as 'cases with higher X had higher Y', not as what a change would cause."),
    .lasda_row("Other causes of the outcome adjusted for (controls)", length(controls), NA, length(controls) > 0,
               "No controls: anything that drives both a lever and the outcome is counted as the lever's effect."))
  for (l in levers) {
    p <- co[l, 4]
    checks <- rbind(checks, .lasda_row(paste("Effect of", l, "clearly different from zero"), co[l, 1], p, p < alpha,
                    paste0("The data cannot tell the effect of ", l, " from zero: a recommendation that rests on it is uncertain.")))
  }
  curved <- tryCatch(suppressWarnings(.lasda_presc_fit(d, outcome, levers, controls, binary, curved = TRUE)), error = function(e) NULL)
  rows <- NULL
  for (k in names(scenarios)) {
    ch <- .lasda_apply_changes(d, scenarios[[k]]); diff <- sc_vals[[k]] - base; cc <- ci(boot[[k]]); os <- outside(ch)
    cdiff <- if (!is.null(curved)) .lasda_pmean(curved, ch) - .lasda_pmean(curved, d) else NA
    rows <- rbind(rows, data.frame(scenario = k, changes = paste(names(scenarios[[k]]), unlist(scenarios[[k]]), collapse = ", "),
      outcome = what, predicted_now = round(base, 4), predicted_after = round(sc_vals[[k]], 4), difference = round(diff, 4),
      ci_lower = round(cc[1], 4), ci_upper = round(cc[2], 4), difference_curved_model = round(cdiff, 4),
      share_outside_observed_range = round(os, 3), stringsAsFactors = FALSE))
    checks <- rbind(checks, .lasda_row(paste0("Scenario '", k, "' stays within the observed values"), os, NA, os <= 0.05,
                    paste0(round(100 * os), "% of the cases get lever values never seen in the data: the model extrapolates.")))
    if (!is.na(cdiff)) {
      same <- sign(cdiff) == sign(diff) && abs(cdiff - diff) <= 0.5 * max(abs(diff), 1e-9)
      checks <- rbind(checks, .lasda_row(paste0("Scenario '", k, "': same answer with curved effects"), cdiff, NA, same,
                      "Allowing the lever effects to curve (diminishing returns) changes this answer a lot: the straight-line effect is not reliable this far out."))
    }
  }
  if (!is.null(rows)) {
    save_table(rows, paste0(key, "_scenarios"))
    save_figure(paste0(key, "_scenarios"), function() {
      op <- par(mar = c(4, 10, 2, 1)); on.exit(par(op))
      y <- barplot(rev(rows$difference), names.arg = rev(rows$scenario), horiz = TRUE, las = 1, col = "#2346c4",
                   xlim = range(c(0, rows$ci_lower, rows$ci_upper, rows$difference), na.rm = TRUE),
                   xlab = paste("Change in", what, "vs now (95% CI)"), main = "What-if scenarios")
      ok <- !is.na(rev(rows$ci_lower))
      arrows(rev(rows$ci_lower)[ok], y[ok], rev(rows$ci_upper)[ok], y[ok], angle = 90, code = 3, length = 0.04)
      abline(v = 0, col = "#667085")
    }, height = 1.2 + 0.6 * nrow(rows))
  }
  if (do_opt) {
    ch <- .lasda_apply_changes(d, as.list(opt$alloc)); gain <- opt$value - base; cc <- ci(boot_opt)
    ot <- data.frame(lever = olev, change = round(opt$alloc[olev], 4), cost = round(costs[olev] * opt$alloc[olev], 2),
                     mean_now = round(vapply(olev, function(l) mean(d[[l]]), 0), 4),
                     mean_after = round(vapply(olev, function(l) mean(ch[[l]]), 0), 4),
                     allowed_change = vapply(olev, function(l) paste(format(bounds[[l]][1]), "to", format(bounds[[l]][2])), ""),
                     stringsAsFactors = FALSE)
    ot <- rbind(ot, data.frame(lever = "TOTAL", change = NA, cost = round(opt$spent, 2), mean_now = round(base, 4),
                               mean_after = round(opt$value, 4), allowed_change = paste("budget", format(budget))))
    ot$goal <- paste(if (goal == "max") "raise" else "lower", what)
    ot$predicted_change <- round(gain, 4); ot$ci_lower <- round(cc[1], 4); ot$ci_upper <- round(cc[2], 4)
    save_table(ot, paste0(key, "_optimum"))
    os <- outside(ch)
    checks <- rbind(checks, .lasda_row("The best allocation stays within the observed values", os, NA, os <= 0.05,
                    paste0(round(100 * os), "% of the cases get lever values never seen in the data: the allocation relies on extrapolation.")))
    if (length(same_top)) {
      sh <- mean(same_top)
      checks <- rbind(checks, .lasda_row("Resampled data pick the same main lever", sh, NA, sh >= 0.7,
                      paste0("Only ", round(100 * sh), "% of resamples put most of the budget on ", top, ": the choice between levers is uncertain.")))
    }
    improves <- !is.na(cc[1]) && (if (goal == "max") cc[1] > 0 else cc[2] < 0)
    checks <- rbind(checks, .lasda_row("The allocation clearly improves the outcome", gain, NA, improves,
                    "The 95% CI of the improvement includes no change: the budget may not move the outcome."))
    save_figure(paste0(key, "_optimum"), function() {
      op <- par(mar = c(4, 10, 2, 1)); on.exit(par(op))
      barplot(rev(costs[olev] * opt$alloc[olev]), names.arg = rev(olev), horiz = TRUE, las = 1, col = "#2346c4",
              xlab = paste("Budget spent (of", format(budget), ")"), main = paste0("Best use of the budget: ", what, " ", sprintf("%+.3g", gain)))
    }, height = 1.2 + 0.6 * length(olev))
  }
  save_table(checks, paste0(key, "_checks"))
  invisible(fit)
}
