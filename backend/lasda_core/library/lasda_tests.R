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
  kruskal = "Kruskal-Wallis test", mixed = "Linear mixed model", mediation = "Mediation analysis")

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
              effect_size_name = "proportional odds ratio", term = key)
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
              table = data.frame(term = rownames(tt), tt, check.names = FALSE, row.names = NULL))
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
.lasda_mediation <- function(df, outcome, x, m, controls, n_boot = 1000) {
  ctrl <- if (length(controls)) paste("+", paste(vapply(controls, function(v) .lasda_term(df, v), ""), collapse = " + ")) else ""
  fa <- function(d) stats::lm(stats::as.formula(paste(m, "~", .lasda_term(d, x), ctrl)), d)
  fb <- function(d) stats::lm(stats::as.formula(paste(outcome, "~", m, "+", .lasda_term(d, x), ctrl)), d)
  ma <- fa(df); mb <- fb(df); mc <- stats::lm(stats::as.formula(paste(outcome, "~", .lasda_term(df, x), ctrl)), df)
  ka <- .lasda_key(names(stats::coef(ma)), x)
  a <- stats::coef(ma)[[ka]]; b <- stats::coef(mb)[[m]]
  sa <- sqrt(stats::vcov(ma)[ka, ka]); sb <- sqrt(stats::vcov(mb)[m, m])
  set.seed(if (exists("SEED")) SEED else 42)
  boots <- replicate(n_boot, { s <- df[sample.int(nrow(df), replace = TRUE), , drop = FALSE]
    stats::coef(fa(s))[[ka]] * stats::coef(fb(s))[[m]] })
  ind <- a * b; z <- ind / sqrt(b^2 * sa^2 + a^2 * sb^2)
  total <- stats::coef(mc)[[.lasda_key(names(stats::coef(mc)), x)]]
  list(estimate = ind, std_error = stats::sd(boots), statistic = z, p_value = 2 * stats::pnorm(-abs(z)),
       ci_lower = unname(stats::quantile(boots, 0.025)), ci_upper = unname(stats::quantile(boots, 0.975)), n = nrow(df),
       effect_size = if (total != 0) ind / total else NA, effect_size_name = "proportion mediated",
       note = paste0("indirect effect of ", x, " through ", m, "; percentile bootstrap CI (", n_boot, " resamples), Sobel p"),
       table = data.frame(path = c("a: x -> mediator", "b: mediator -> outcome", "c': direct effect", "c: total effect",
                                   "indirect effect (a*b)"),
                          estimate = c(a, b, stats::coef(mb)[[.lasda_key(names(stats::coef(mb)), x)]], total, ind)))
}

# ---------- the entry point ----------

.lasda_run <- function(model, data, outcome, predictors, controls, moderator, mediator, cluster, second,
                       cov = "classic", trim = FALSE, squared = c()) {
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
    mediation = .lasda_mediation(df, outcome, x, mediator, controls),
    stop(paste("Unknown model", model)))
}

.lasda_nonparametric <- c(ttest = "mannwhitney", anova = "kruskal", correlation = "spearman", paired_ttest = "wilcoxon")
.lasda_nonparametric_name <- c(mannwhitney = "Mann-Whitney U test", kruskal = "Kruskal-Wallis test",
                               spearman = "Spearman correlation", wilcoxon = "Wilcoxon signed-rank test")

lasda_test <- function(hypothesis_id, model, data, outcome, predictors = c(), controls = c(), moderator = NULL,
                       mediator = NULL, cluster = NULL, second = NULL, robustness = c(), figure = TRUE,
                       squared = c(), reference = list(), versus_rest = list()) {
  # Run one hypothesis test from the LASDA library, record it, run its robustness checks, save table and figure.
  # squared: variables entered with a squared term too (a curved effect: decided on the squared term of the first predictor).
  # reference: list(variable = "group") the other groups are compared with. versus_rest: list(variable = "group") compares
  # that group with all the others together (a 0/1 variable takes its place; missing values stay missing).
  data <- as.data.frame(data)
  for (v in names(versus_rest)) {
    if (!(v %in% names(data))) stop(paste("Not in the data:", v))
    level <- .lasda_level(data[[v]], versus_rest[[v]], v)
    new <- paste0(v, "_", gsub("^_+|_+$", "", gsub("[^A-Za-z0-9]+", "_", level)))
    data[[new]] <- ifelse(is.na(data[[v]]), NA, as.numeric(as.character(data[[v]]) == level))
    swap <- function(x) if (is.null(x)) x else replace(x, x == v, new)
    predictors <- swap(predictors); controls <- swap(controls); moderator <- swap(moderator); outcome <- swap(outcome)
    squared <- swap(squared)
  }
  for (v in names(reference)) {
    if (v %in% names(data) && !is.numeric(data[[v]])) data[[v]] <- stats::relevel(factor(data[[v]]), ref = .lasda_level(data[[v]], reference[[v]], v))
  }
  label <- if (model %in% names(LASDA_MODELS)) LASDA_MODELS[[model]] else model
  res <- .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, squared = squared)
  what <- if (!is.null(res$term)) res$term else if (length(predictors)) predictors[1] else second
  record_result(hypothesis_id, if (!is.null(what)) paste0(label, " (", what, ")") else label,
                estimate = res$estimate, std_error = res$std_error, statistic = res$statistic, df = res$df,
                p_value = res$p_value, ci_lower = res$ci_lower, ci_upper = res$ci_upper, n = res$n,
                effect_size = res$effect_size,
                effect_size_name = if (is.null(res$effect_size_name)) "" else res$effect_size_name,
                note = if (is.null(res$note)) "" else res$note)
  key <- tolower(hypothesis_id)
  if (!is.null(res$table)) save_table(res$table, paste0(key, "_model"))
  else save_table(as.data.frame(res[!vapply(res, function(v) is.list(v) || is.null(v) || inherits(v, "lm"), TRUE)]), paste0(key, "_model"))

  for (check in robustness) {
    r <- tryCatch({
      out <- NULL
      if (check == "robust_se" && model %in% c("ols", "logit", "poisson", "negbin") && is.null(cluster)) {
        out <- list(name = "Robust (HC3) standard errors",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov = "HC3", squared = squared))
      } else if (check == "controls" && length(controls) && model %in% c("ols", "logit", "poisson", "negbin", "ordinal", "mixed")) {
        out <- list(name = "Without control variables",
                    r = .lasda_run(model, data, outcome, predictors, c(), moderator, mediator, cluster, second, squared = squared))
      } else if (check == "nonparametric" && !length(squared) && (model %in% names(.lasda_nonparametric) ||
                 (model == "ols" && length(predictors) == 1 && !length(controls) && is.null(moderator) && is.numeric(data[[predictors[1]]])))) {
        alt <- if (model %in% names(.lasda_nonparametric)) .lasda_nonparametric[[model]] else "spearman"
        rr <- if (alt == "wilcoxon") .lasda_wilcoxon(.lasda_clean(data, c(outcome, second)), outcome, second)
              else .lasda_run(alt, data, outcome, predictors, controls, moderator, mediator, cluster, second)
        out <- list(name = .lasda_nonparametric_name[[alt]], r = rr)
      } else if (check == "outliers" && model != "chisq" && is.numeric(data[[outcome]]) && length(unique(data[[outcome]])) > 2) {
        out <- list(name = "Without extreme values (|z| > 3)",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, trim = TRUE, squared = squared))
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
  if (isTRUE(figure)) try(.lasda_figure(key, model, .lasda_clean(data, c(outcome, if (length(predictors)) predictors[1], second)),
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

.lasda_row <- function(check, statistic = NA, p = NA, ok = TRUE, advice = "")
  data.frame(check = check, statistic = round(as.numeric(statistic), 4), p_value = as.numeric(p),
             result = if (ok) "OK" else "Check", advice = if (ok) "" else advice, stringsAsFactors = FALSE)
.lasda_normality <- function(x, what) {
  x <- stats::na.omit(x)
  if (length(x) < 8) return(.lasda_row(paste("Normality of", what)))
  sw <- stats::shapiro.test(if (length(x) > 5000) sample(x, 5000) else x)
  .lasda_row(paste0("Normality of ", what, " (Shapiro-Wilk)"), sw$statistic, sw$p.value, ok = sw$p.value >= 0.05 || length(x) >= 100,
             advice = "not normal and the sample is small: rely on the nonparametric robustness check")
}
.lasda_vif <- function(fit) {
  X <- stats::model.matrix(fit)[, -1, drop = FALSE]
  if (ncol(X) < 2) return(NULL)
  v <- vapply(seq_len(ncol(X)), function(j) 1 / (1 - summary(stats::lm(X[, j] ~ X[, -j]))$r.squared), 0)
  .lasda_row(paste0("Multicollinearity (largest VIF: ", colnames(X)[which.max(v)], ")"), max(v), NA, ok = max(v) < 5,
             advice = "predictors overlap strongly: coefficients are unstable; consider dropping or combining predictors")
}
.lasda_checks <- function(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res) {
  rows <- list()
  fit <- res$fit
  df <- .lasda_clean(data, c(outcome, predictors, controls, moderator, mediator, cluster, second))
  if (model == "ols" && !is.null(fit)) {
    e2 <- stats::residuals(fit)^2; X <- stats::model.matrix(fit)
    aux <- stats::lm(e2 ~ X[, -1, drop = FALSE]); bp <- length(e2) * summary(aux)$r.squared
    pbp <- stats::pchisq(bp, ncol(X) - 1, lower.tail = FALSE)
    rows[[length(rows) + 1]] <- .lasda_row("Equal variance of residuals (Breusch-Pagan)", bp, pbp, ok = pbp >= 0.05,
      advice = "unequal variance: trust the robust (HC3) standard errors in the robustness checks")
    rows[[length(rows) + 1]] <- .lasda_normality(stats::residuals(fit), "residuals")
    fv <- stats::fitted(fit)
    reset <- tryCatch(stats::anova(fit, stats::update(fit, . ~ . + I(fv^2) + I(fv^3), data = cbind(df, fv = fv))), error = function(e) NULL)
    if (!is.null(reset)) rows[[length(rows) + 1]] <- .lasda_row("Linearity (RESET)", reset$F[2], reset$`Pr(>F)`[2],
      ok = reset$`Pr(>F)`[2] >= 0.05, advice = "the relationship may be curved: consider a squared term or a transformation")
    ck <- stats::cooks.distance(fit)
    rows[[length(rows) + 1]] <- .lasda_row(paste0("Influential cases (Cook's distance > 4/n: ", sum(ck > 4 / length(ck)), ")"),
      max(ck), NA, ok = max(ck) < 1, advice = "a few cases drive the result: see the check without extreme values")
    rows[[length(rows) + 1]] <- .lasda_vif(fit)
  } else if (model %in% c("logit", "poisson", "negbin") && !is.null(fit)) {
    rows[[length(rows) + 1]] <- .lasda_vif(fit)
    if (model == "poisson") {
      ratio <- sum(stats::residuals(fit, type = "pearson")^2) / stats::df.residual(fit)
      rows[[length(rows) + 1]] <- .lasda_row("Overdispersion (Pearson chi2 / df)", ratio, NA, ok = ratio < 1.5,
        advice = "variance well above the mean: use negative binomial regression instead")
    }
    if (model == "logit") {
      pr <- stats::fitted(fit); y <- fit$y
      g <- cut(pr, unique(stats::quantile(pr, seq(0, 1, 0.1))), include.lowest = TRUE)
      o <- tapply(y, g, sum); e <- tapply(pr, g, sum); n <- tapply(y, g, length)
      hl <- sum((o - e)^2 / (e * (1 - e / n))); php <- stats::pchisq(hl, max(length(o) - 2, 1), lower.tail = FALSE)
      rows[[length(rows) + 1]] <- .lasda_row("Model fit (Hosmer-Lemeshow)", hl, php, ok = php >= 0.05,
        advice = "predicted probabilities do not match the observed rates: check for missing terms")
      big <- max(abs(stats::coef(fit)))
      rows[[length(rows) + 1]] <- .lasda_row("Separation (largest coefficient)", big, NA, ok = big < 10,
        advice = "a predictor (almost) perfectly predicts the outcome: estimates are unreliable")
    }
  } else if (model %in% c("ttest", "mannwhitney", "anova", "kruskal")) {
    g <- factor(df[[predictors[1]]]); y <- df[[outcome]]
    dev <- abs(y - stats::ave(y, g, FUN = stats::median))
    lev <- summary(stats::aov(dev ~ g))[[1]]
    rows[[length(rows) + 1]] <- .lasda_row("Equal variance across groups (Levene)", lev[1, "F value"], lev[1, "Pr(>F)"],
      ok = lev[1, "Pr(>F)"] >= 0.05 || model == "ttest", advice = "variances differ: the Welch test or the Kruskal-Wallis check is safer")
    small <- min(table(g))
    rows[[length(rows) + 1]] <- .lasda_row(paste("Smallest group size:", small), small, NA, ok = small >= 20,
      advice = "a small group makes the test fragile: interpret with care")
  } else if (model == "chisq") {
    tab <- table(df[[predictors[1]]], df[[outcome]])
    ex <- suppressWarnings(stats::chisq.test(tab))$expected
    rows[[length(rows) + 1]] <- .lasda_row("Expected counts below 5", mean(ex < 5) * 100, NA, ok = mean(ex < 5) <= 0.2,
      advice = "too many small cells: combine categories or use Fisher's exact test")
  } else if (model %in% c("correlation", "spearman")) {
    for (v in c(predictors[1], outcome)) {
      x <- df[[v]]; sk <- mean((x - mean(x))^3) / stats::sd(x)^3
      rows[[length(rows) + 1]] <- .lasda_row(paste("Skewness of", v), sk, NA, ok = abs(sk) < 2 || model == "spearman",
        advice = "strongly skewed: the Spearman correlation is safer")
    }
  } else if (model == "paired_ttest") {
    rows[[length(rows) + 1]] <- .lasda_normality(df[[second]] - df[[outcome]], "the paired differences")
  }
  rows <- Filter(Negate(is.null), rows)
  if (!length(rows)) return(data.frame(check = "No standard checks for this model", result = "Not tested", advice = ""))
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
