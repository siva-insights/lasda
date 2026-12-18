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
       n = stats::nobs(fit), df = dfr, effect_size = es, effect_size_name = esn, term = key, table = table, fit = fit)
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
  else save_table(as.data.frame(res[!vapply(res, function(v) is.list(v) || is.null(v) || inherits(v, "lm"), TRUE)]), paste0(key, "_model"))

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

  chk <- tryCatch(.lasda_checks(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res),
                  error = function(e) data.frame(check = "model checks", result = "not run", advice = substr(conditionMessage(e), 1, 150)))
  save_table(chk, paste0(key, "_checks"))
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

lasda_describe <- function(item_id, data, variables = names(data), group_by = NULL, time_var = NULL) {
  # Descriptive statistics: a 'Table 1' (overall and by group), group means with 95% CIs, cross-tabs, a trend over time.
  key <- tolower(item_id)
  variables <- setdiff(intersect(variables, names(data)), c(group_by, time_var))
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
