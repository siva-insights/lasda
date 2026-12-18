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
.lasda_key <- function(names, predictor, moderator = NULL) {
  if (!is.null(moderator)) {
    hit <- names[grepl(":", names, fixed = TRUE) & grepl(predictor, names, fixed = TRUE) & grepl(moderator, names, fixed = TRUE)]
    if (length(hit)) return(hit[1])
  }
  hit <- names[names == predictor]
  if (!length(hit)) hit <- names[startsWith(names, paste0("factor(", predictor, ")"))]
  if (!length(hit)) stop(paste("No coefficient for", predictor))
  hit[1]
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

.lasda_regression <- function(kind, df, outcome, predictors, controls, moderator, cluster, cov = "classic") {
  terms <- vapply(c(predictors, controls), function(v) .lasda_term(df, v), "")
  if (!is.null(moderator)) {
    terms <- c(terms, paste0(.lasda_term(df, predictors[1]), ":", .lasda_term(df, moderator)))
    if (!(moderator %in% c(predictors, controls))) terms <- c(terms, .lasda_term(df, moderator))
  }
  f <- stats::as.formula(paste(outcome, "~", if (length(terms)) paste(terms, collapse = " + ") else "1"))
  one <- NULL
  if (kind == "logit") { b <- .lasda_binary(df[[outcome]]); df[[outcome]] <- b$y; one <- b$one }
  fit <- switch(kind, ols = stats::lm(f, df), logit = stats::glm(f, stats::binomial(), df),
                poisson = stats::glm(f, stats::poisson(), df), negbin = MASS::glm.nb(f, df))
  key <- .lasda_key(names(stats::coef(fit)), predictors[1], moderator)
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
  list(estimate = est, std_error = se, statistic = stat, p_value = p, ci_lower = est - crit * se, ci_upper = est + crit * se,
       n = stats::nobs(fit), df = dfr, effect_size = es, effect_size_name = esn, term = key, table = table)
}

.lasda_ordinal <- function(df, outcome, predictors, controls) {
  terms <- vapply(c(predictors, controls), function(v) .lasda_term(df, v), "")
  df[[outcome]] <- factor(df[[outcome]], ordered = TRUE)
  fit <- MASS::polr(stats::as.formula(paste(outcome, "~", paste(terms, collapse = " + "))), df, Hess = TRUE)
  key <- .lasda_key(names(stats::coef(fit)), predictors[1])
  est <- unname(stats::coef(fit)[key]); se <- sqrt(stats::vcov(fit)[key, key])
  list(estimate = est, std_error = se, statistic = est / se, p_value = 2 * stats::pnorm(-abs(est / se)),
       ci_lower = est - 1.96 * se, ci_upper = est + 1.96 * se, n = nrow(df), effect_size = exp(est),
       effect_size_name = "proportional odds ratio", term = key)
}

.lasda_mixed <- function(df, outcome, predictors, controls, moderator, cluster) {
  terms <- vapply(c(predictors, controls), function(v) .lasda_term(df, v), "")
  if (!is.null(moderator)) terms <- c(terms, paste0(.lasda_term(df, predictors[1]), ":", .lasda_term(df, moderator)))
  fit <- nlme::lme(stats::as.formula(paste(outcome, "~", paste(terms, collapse = " + "))),
                   random = stats::as.formula(paste("~ 1 |", cluster)), data = df, method = "REML")
  tt <- summary(fit)$tTable
  key <- .lasda_key(rownames(tt), predictors[1], moderator)
  est <- tt[key, "Value"]; se <- tt[key, "Std.Error"]; dfk <- tt[key, "DF"]
  list(estimate = est, std_error = se, statistic = tt[key, "t-value"], p_value = tt[key, "p-value"], df = dfk,
       ci_lower = est - stats::qt(0.975, dfk) * se, ci_upper = est + stats::qt(0.975, dfk) * se, n = nrow(df),
       effect_size_name = paste("random intercept for", cluster), term = key,
       table = data.frame(term = rownames(tt), tt, check.names = FALSE, row.names = NULL))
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
                       cov = "classic", trim = FALSE) {
  df <- .lasda_clean(data, c(outcome, predictors, controls, moderator, mediator, cluster, second))
  if (trim) df <- .lasda_trim(df, c(outcome, predictors[1]))
  x <- if (length(predictors)) predictors[1] else NULL
  switch(model,
    ols = , logit = , poisson = , negbin = .lasda_regression(model, df, outcome, predictors, controls, moderator, cluster, cov),
    ordinal = .lasda_ordinal(df, outcome, predictors, controls),
    mixed = .lasda_mixed(df, outcome, predictors, controls, moderator, cluster),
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
                       mediator = NULL, cluster = NULL, second = NULL, robustness = c(), figure = TRUE) {
  # Run one hypothesis test from the LASDA library, record it, run its robustness checks, save table and figure.
  label <- if (model %in% names(LASDA_MODELS)) LASDA_MODELS[[model]] else model
  res <- .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second)
  what <- if (!is.null(res$term)) res$term else if (length(predictors)) predictors[1] else second
  record_result(hypothesis_id, if (!is.null(what)) paste0(label, " (", what, ")") else label,
                estimate = res$estimate, std_error = res$std_error, statistic = res$statistic, df = res$df,
                p_value = res$p_value, ci_lower = res$ci_lower, ci_upper = res$ci_upper, n = res$n,
                effect_size = res$effect_size,
                effect_size_name = if (is.null(res$effect_size_name)) "" else res$effect_size_name,
                note = if (is.null(res$note)) "" else res$note)
  key <- tolower(hypothesis_id)
  if (!is.null(res$table)) save_table(res$table, paste0(key, "_model"))
  else save_table(as.data.frame(res[!vapply(res, function(v) is.list(v) || is.null(v), TRUE)]), paste0(key, "_model"))

  for (check in robustness) {
    r <- tryCatch({
      out <- NULL
      if (check == "robust_se" && model %in% c("ols", "logit", "poisson", "negbin") && is.null(cluster)) {
        out <- list(name = "Robust (HC3) standard errors",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov = "HC3"))
      } else if (check == "controls" && length(controls) && model %in% c("ols", "logit", "poisson", "negbin", "ordinal", "mixed")) {
        out <- list(name = "Without control variables",
                    r = .lasda_run(model, data, outcome, predictors, c(), moderator, mediator, cluster, second))
      } else if (check == "nonparametric" && (model %in% names(.lasda_nonparametric) ||
                 (model == "ols" && length(predictors) == 1 && !length(controls) && is.null(moderator) && is.numeric(data[[predictors[1]]])))) {
        alt <- if (model %in% names(.lasda_nonparametric)) .lasda_nonparametric[[model]] else "spearman"
        rr <- if (alt == "wilcoxon") .lasda_wilcoxon(.lasda_clean(data, c(outcome, second)), outcome, second)
              else .lasda_run(alt, data, outcome, predictors, controls, moderator, mediator, cluster, second)
        out <- list(name = .lasda_nonparametric_name[[alt]], r = rr)
      } else if (check == "outliers" && model != "chisq" && is.numeric(data[[outcome]]) && length(unique(data[[outcome]])) > 2) {
        out <- list(name = "Without extreme values (|z| > 3)",
                    r = .lasda_run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, trim = TRUE))
      }
      out
    }, error = function(e) list(name = paste0(check, " (could not run)"), r = list(), note = conditionMessage(e)))
    if (is.null(r)) next
    record_robustness(hypothesis_id, r$name, estimate = r$r$estimate, p_value = r$r$p_value, std_error = r$r$std_error,
                      n = r$r$n, ci_lower = r$r$ci_lower, ci_upper = r$r$ci_upper,
                      note = if (is.null(r$note)) "" else substr(r$note, 1, 120))
  }

  if (isTRUE(figure)) try(.lasda_figure(key, model, .lasda_clean(data, c(outcome, if (length(predictors)) predictors[1], second)),
                                        outcome, predictors, second), silent = TRUE)
  invisible(res)
}

.lasda_figure <- function(key, model, df, outcome, predictors, second) {
  x <- if (length(predictors)) predictors[1] else NULL
  title <- paste0(toupper(key), ": ", outcome, if (!is.null(x)) paste(" by", x) else "")
  num <- function(v) is.numeric(df[[v]]) && length(unique(df[[v]])) > 2
  if (model == "paired_ttest") {
    save_figure(paste0(key, "_plot"), function() graphics::boxplot(df[c(outcome, second)], col = "#b9cbf5", main = title))
  } else if (!is.null(x) && num(x) && num(outcome)) {
    save_figure(paste0(key, "_plot"), function() { graphics::plot(df[[x]], df[[outcome]], pch = 16, col = "#2346c480",
      xlab = x, ylab = outcome, main = title); graphics::abline(stats::lm(df[[outcome]] ~ df[[x]]), col = "#b42318", lwd = 2) })
  } else if (!is.null(x) && num(outcome)) {
    save_figure(paste0(key, "_plot"), function() graphics::boxplot(df[[outcome]] ~ factor(df[[x]]), col = "#b9cbf5",
      xlab = x, ylab = outcome, main = title))
  } else if (!is.null(x)) {
    save_figure(paste0(key, "_plot"), function() graphics::barplot(prop.table(table(df[[outcome]], df[[x]]), 2),
      col = c("#2346c4", "#b9cbf5", "#667085", "#d0d5dd"), xlab = x, main = title, legend.text = TRUE))
  }
}
