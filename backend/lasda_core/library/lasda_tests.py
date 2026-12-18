# LASDA test library for Python (written and tested by LASDA; do not change).
#
# lasda_test(hypothesis_id, model, data, outcome=..., predictors=[...], ...) runs one hypothesis test, records the main
# result FIRST (record_result), runs the requested robustness checks of the same quantity (record_robustness), and saves
# a table "<id>_model" and, where it helps, a figure "<id>_plot". It is loaded by the analysis script (exec), so it uses
# the script's helpers: record_result, record_robustness, save_table, save_figure, pd, np, plt, SEED, ALPHA.
import warnings as _warnings

import numpy as _np
import pandas as _pd
import statsmodels.api as _sm
import statsmodels.formula.api as _smf
from scipy import stats as _st

_warnings.filterwarnings("ignore")

LASDA_MODELS = {
    "ols": "OLS regression", "logit": "Logistic regression", "ordinal": "Ordinal logistic regression",
    "poisson": "Poisson regression", "negbin": "Negative binomial regression", "ttest": "Welch t-test",
    "paired_ttest": "Paired t-test", "anova": "One-way ANOVA", "chisq": "Chi-square test of independence",
    "correlation": "Pearson correlation", "spearman": "Spearman correlation", "mannwhitney": "Mann-Whitney U test",
    "kruskal": "Kruskal-Wallis test", "mixed": "Linear mixed model", "mediation": "Mediation analysis",
}


# ---------- small helpers ----------

def _numeric(s):
    return _pd.api.types.is_numeric_dtype(s) and not _pd.api.types.is_bool_dtype(s)


def _term(df, v):
    return v if _numeric(df[v]) else f"C({v})"


def _clean(data, cols):
    cols = [c for c in dict.fromkeys(cols) if c]
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"Not in the data: {', '.join(missing)}")
    return data[cols].dropna().copy()


def _two_levels(s):
    levels = sorted(s.dropna().unique(), key=str)
    if len(levels) != 2:
        raise ValueError(f"{s.name} needs exactly two groups, found {len(levels)}: {levels[:6]}")
    return levels


def _as_binary(s):
    """0/1 version of a two-category variable; the second level (sorted) is 1."""
    if _numeric(s) and set(_pd.unique(s.dropna())) <= {0, 1}:
        return s.astype(float), "1"
    a, b = _two_levels(s)
    return (s == b).astype(float), str(b)


def _ci_t(est, se, df, level=0.95):
    t = _st.t.ppf(0.5 + level / 2, df)
    return est - t * se, est + t * se


def _key_param(params, predictor, moderator=None):
    """The parameter that carries the hypothesis: the predictor's coefficient, or the interaction with a moderator."""
    names = list(params.index)
    if moderator:
        hits = [n for n in names if ":" in n and predictor in n and moderator in n]
        if hits:
            return hits[0]
    hits = [n for n in names if n == predictor] or [n for n in names if n.startswith(f"C({predictor})")]
    if hits:
        return hits[0]
    raise KeyError(f"No coefficient for {predictor} in the model")


def _coef_table(fit):
    ci = fit.conf_int()
    t = _pd.DataFrame({"term": fit.params.index, "estimate": fit.params.values, "std_error": fit.bse.values,
                       "statistic": fit.tvalues.values, "p_value": fit.pvalues.values,
                       "ci_lower": ci.iloc[:, 0].values, "ci_upper": ci.iloc[:, 1].values})
    return t.round(6)


def _without_outliers(df, cols):
    keep = _pd.Series(True, index=df.index)
    for c in cols:
        if c in df and _numeric(df[c]) and df[c].nunique() > 2 and df[c].std() > 0:
            z = (df[c] - df[c].mean()) / df[c].std()
            keep &= z.abs() <= 3
    return df[keep]


# ---------- regression family ----------

def _regress(kind, df, outcome, predictors, controls, moderator, cluster, cov="nonrobust"):
    terms = [_term(df, v) for v in predictors + controls]
    if moderator:
        terms.append(f"{_term(df, predictors[0])}:{_term(df, moderator)}")
        if moderator not in predictors + controls:
            terms.append(_term(df, moderator))
    formula = f"{outcome} ~ " + (" + ".join(terms) if terms else "1")
    kw = {}
    if cluster:
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": _pd.factorize(df[cluster])[0]}}
    elif cov != "nonrobust":
        kw = {"cov_type": cov}
    if kind == "ols":
        return _smf.ols(formula, df).fit(**kw)
    if kind == "logit":
        return _smf.logit(formula, df).fit(disp=0, **kw)
    if kind == "poisson":
        return _smf.glm(formula, df, family=_sm.families.Poisson()).fit(**kw)
    if kind == "negbin":
        return _smf.negativebinomial(formula, df).fit(disp=0, maxiter=200, **kw)
    raise ValueError(kind)


def _regression_result(kind, df, outcome, predictors, controls, moderator, cluster, cov="nonrobust"):
    if kind == "logit":
        df = df.copy()
        df[outcome], one = _as_binary(df[outcome])
    fit = _regress(kind, df, outcome, predictors, controls, moderator, cluster, cov)
    key = _key_param(fit.params, predictors[0], moderator)
    est, se, p = float(fit.params[key]), float(fit.bse[key]), float(fit.pvalues[key])
    lo, hi = [float(x) for x in fit.conf_int().loc[key]]
    out = {"estimate": est, "std_error": se, "statistic": float(fit.tvalues[key]), "p_value": p, "ci_lower": lo,
           "ci_upper": hi, "n": int(fit.nobs), "df": float(getattr(fit, "df_resid", _np.nan)), "fit": fit, "term": key}
    if kind == "logit":
        out.update(effect_size=float(_np.exp(est)), effect_size_name=f"odds ratio (outcome = {one})")
    elif kind in ("poisson", "negbin"):
        out.update(effect_size=float(_np.exp(est)), effect_size_name="incidence rate ratio")
    elif kind == "ols":
        out.update(effect_size=float(fit.rsquared), effect_size_name="R squared")
    return out


def _ordinal_result(df, outcome, predictors, controls, moderator, cluster, cov=None):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    X = _pd.get_dummies(df[predictors + controls], drop_first=True).astype(float)
    y = _pd.Categorical(df[outcome], ordered=True)
    fit = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    key = next(c for c in X.columns if c == predictors[0] or c.startswith(predictors[0] + "_"))
    est, se = float(fit.params[key]), float(fit.bse[key])
    return {"estimate": est, "std_error": se, "statistic": est / se, "p_value": float(fit.pvalues[key]),
            "ci_lower": est - 1.96 * se, "ci_upper": est + 1.96 * se, "n": int(fit.nobs), "df": _np.nan,
            "effect_size": float(_np.exp(est)), "effect_size_name": "proportional odds ratio", "fit": fit, "term": key}


def _mixed_result(df, outcome, predictors, controls, moderator, cluster, cov=None):
    terms = [_term(df, v) for v in predictors + controls]
    if moderator:
        terms.append(f"{_term(df, predictors[0])}:{_term(df, moderator)}")
    fit = _smf.mixedlm(f"{outcome} ~ " + " + ".join(terms), df, groups=df[cluster]).fit(reml=True)
    key = _key_param(fit.params, predictors[0], moderator)
    lo, hi = [float(x) for x in fit.conf_int().loc[key]]
    return {"estimate": float(fit.params[key]), "std_error": float(fit.bse[key]), "statistic": float(fit.tvalues[key]),
            "p_value": float(fit.pvalues[key]), "ci_lower": lo, "ci_upper": hi, "n": int(fit.nobs), "df": _np.nan,
            "effect_size": _np.nan, "effect_size_name": f"random intercept for {cluster}", "fit": fit, "term": key}


# ---------- group comparisons and associations ----------

def _ttest(df, outcome, group):
    a, b = _two_levels(df[group])
    x, y = df.loc[df[group] == a, outcome], df.loc[df[group] == b, outcome]
    diff = y.mean() - x.mean()
    v1, v2, n1, n2 = x.var(ddof=1), y.var(ddof=1), len(x), len(y)
    se = _np.sqrt(v1 / n1 + v2 / n2)
    dof = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    t, p = _st.ttest_ind(y, x, equal_var=False)
    lo, hi = _ci_t(diff, se, dof)
    sp = _np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return {"estimate": float(diff), "std_error": float(se), "statistic": float(t), "p_value": float(p), "ci_lower": float(lo),
            "ci_upper": float(hi), "n": int(n1 + n2), "df": float(dof), "effect_size": float(diff / sp) if sp else _np.nan,
            "effect_size_name": "Cohen's d", "note": f"mean of {b} minus mean of {a}"}


def _mannwhitney(df, outcome, group):
    a, b = _two_levels(df[group])
    x, y = df.loc[df[group] == a, outcome], df.loc[df[group] == b, outcome]
    u, p = _st.mannwhitneyu(y, x, alternative="two-sided")
    return {"estimate": float(y.median() - x.median()), "statistic": float(u), "p_value": float(p), "n": int(len(x) + len(y)),
            "effect_size": float(2 * u / (len(x) * len(y)) - 1), "effect_size_name": "rank-biserial correlation",
            "note": f"median of {b} minus median of {a}"}


def _paired(df, outcome, second):
    d = df[second] - df[outcome]
    t, p = _st.ttest_rel(df[second], df[outcome])
    se = d.std(ddof=1) / _np.sqrt(len(d))
    lo, hi = _ci_t(d.mean(), se, len(d) - 1)
    return {"estimate": float(d.mean()), "std_error": float(se), "statistic": float(t), "p_value": float(p),
            "ci_lower": float(lo), "ci_upper": float(hi), "n": int(len(d)), "df": float(len(d) - 1),
            "effect_size": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) else _np.nan, "effect_size_name": "Cohen's dz",
            "note": f"{second} minus {outcome}"}


def _wilcoxon(df, outcome, second):
    d = df[second] - df[outcome]
    w, p = _st.wilcoxon(df[second], df[outcome])
    return {"estimate": float(d.median()), "statistic": float(w), "p_value": float(p), "n": int(len(d)),
            "note": f"median of {second} minus {outcome}"}


def _anova(df, outcome, group):
    from statsmodels.stats.anova import anova_lm
    fit = _smf.ols(f"{outcome} ~ C({group})", df).fit()
    tab = anova_lm(fit, typ=2)
    ss_b, ss_w = tab["sum_sq"].iloc[0], tab["sum_sq"].iloc[1]
    eta = ss_b / (ss_b + ss_w)
    return {"estimate": float(eta), "statistic": float(tab["F"].iloc[0]), "p_value": float(tab["PR(>F)"].iloc[0]),
            "n": int(fit.nobs), "df": float(tab["df"].iloc[0]), "effect_size": float(eta), "effect_size_name": "eta squared",
            "note": "estimate is eta squared (share of variance explained by the groups)", "fit": fit}


def _kruskal(df, outcome, group):
    groups = [g[outcome].values for _, g in df.groupby(group)]
    h, p = _st.kruskal(*groups)
    n = len(df)
    return {"estimate": float(h / (n - 1)), "statistic": float(h), "p_value": float(p), "n": int(n),
            "df": float(len(groups) - 1), "effect_size": float(h / (n - 1)), "effect_size_name": "epsilon squared",
            "note": "estimate is epsilon squared"}


def _chisq(df, outcome, predictor):
    tab = _pd.crosstab(df[predictor], df[outcome])
    chi2, p, dof, _ = _st.chi2_contingency(tab)
    v = _np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    return {"estimate": float(v), "statistic": float(chi2), "p_value": float(p), "n": int(tab.values.sum()), "df": float(dof),
            "effect_size": float(v), "effect_size_name": "Cramer's V", "note": "estimate is Cramer's V", "table": tab}


def _fisher(df, outcome, predictor):
    tab = _pd.crosstab(df[predictor], df[outcome])
    if tab.shape != (2, 2):
        raise ValueError("Fisher's exact test needs a 2 x 2 table")
    odds, p = _st.fisher_exact(tab)
    return {"estimate": float(_np.sqrt(_st.chi2_contingency(tab)[0] / tab.values.sum())), "p_value": float(p),
            "n": int(tab.values.sum()), "effect_size": float(odds), "effect_size_name": "odds ratio"}


def _corr(df, x, y, method="pearson"):
    if method == "pearson":
        r, p = _st.pearsonr(df[x], df[y])
        se_z = 1 / _np.sqrt(len(df) - 3)
    else:
        r, p = _st.spearmanr(df[x], df[y])
        se_z = 1.06 / _np.sqrt(len(df) - 3)
    z = _np.arctanh(r)
    lo, hi = _np.tanh(z - 1.96 * se_z), _np.tanh(z + 1.96 * se_z)
    return {"estimate": float(r), "p_value": float(p), "ci_lower": float(lo), "ci_upper": float(hi), "n": int(len(df)),
            "df": float(len(df) - 2), "effect_size": float(r), "effect_size_name": "r" if method == "pearson" else "rho"}


def _mediation(df, outcome, x, m, controls, n_boot=1000):
    ctrl = "".join(f" + {_term(df, c)}" for c in controls)
    fa = _smf.ols(f"{m} ~ {_term(df, x)}{ctrl}", df).fit()
    fb = _smf.ols(f"{outcome} ~ {m} + {_term(df, x)}{ctrl}", df).fit()
    fc = _smf.ols(f"{outcome} ~ {_term(df, x)}{ctrl}", df).fit()
    ka, kb = _key_param(fa.params, x), m
    a, b, sa, sb = fa.params[ka], fb.params[kb], fa.bse[ka], fb.bse[kb]
    ind = a * b
    rng = _np.random.default_rng(globals().get("SEED", 42))
    boots = []
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        try:
            boots.append(_smf.ols(f"{m} ~ {_term(s, x)}{ctrl}", s).fit().params[ka] *
                         _smf.ols(f"{outcome} ~ {m} + {_term(s, x)}{ctrl}", s).fit().params[kb])
        except Exception:
            continue
    lo, hi = _np.percentile(boots, [2.5, 97.5])
    z = ind / _np.sqrt(b ** 2 * sa ** 2 + a ** 2 * sb ** 2)
    table = _pd.DataFrame({"path": ["a: x -> mediator", "b: mediator -> outcome", "c': direct effect", "c: total effect",
                                    "indirect effect (a*b)"],
                           "estimate": [a, b, fb.params[_key_param(fb.params, x)], fc.params[_key_param(fc.params, x)], ind]}).round(6)
    return {"estimate": float(ind), "std_error": float(_np.std(boots)), "statistic": float(z),
            "p_value": float(2 * _st.norm.sf(abs(z))), "ci_lower": float(lo), "ci_upper": float(hi), "n": int(len(df)),
            "effect_size": float(ind / fc.params[_key_param(fc.params, x)]) if fc.params[_key_param(fc.params, x)] else _np.nan,
            "effect_size_name": "proportion mediated",
            "note": f"indirect effect of {x} through {m}; percentile bootstrap CI ({len(boots)} resamples), Sobel p",
            "table": table}


# ---------- the entry point ----------

def _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov="nonrobust", trim=False):
    cols = [outcome] + predictors + controls + [moderator, mediator, cluster, second]
    df = _clean(data, cols)
    if trim:
        df = _without_outliers(df, [outcome] + predictors[:1])
    x = predictors[0] if predictors else None
    if model in ("ols", "logit", "poisson", "negbin"):
        return _regression_result(model, df, outcome, predictors, controls, moderator, cluster, cov)
    if model == "ordinal":
        return _ordinal_result(df, outcome, predictors, controls, moderator, cluster)
    if model == "mixed":
        return _mixed_result(df, outcome, predictors, controls, moderator, cluster)
    if model == "ttest":
        return _ttest(df, outcome, x)
    if model == "mannwhitney":
        return _mannwhitney(df, outcome, x)
    if model == "paired_ttest":
        return _paired(df, outcome, second)
    if model == "anova":
        return _anova(df, outcome, x)
    if model == "kruskal":
        return _kruskal(df, outcome, x)
    if model == "chisq":
        return _chisq(df, outcome, x)
    if model in ("correlation", "spearman"):
        return _corr(df, x, outcome, "pearson" if model == "correlation" else "spearman")
    if model == "mediation":
        return _mediation(df, outcome, x, mediator, controls)
    raise ValueError(f"Unknown model {model}; LASDA models: {', '.join(LASDA_MODELS)}")


_NONPARAMETRIC = {"ttest": "mannwhitney", "anova": "kruskal", "correlation": "spearman", "paired_ttest": "wilcoxon"}


def lasda_test(hypothesis_id, model, data, outcome, predictors=(), controls=(), moderator=None, mediator=None,
               cluster=None, second=None, robustness=(), figure=True):
    """Run one hypothesis test from the LASDA library, record it, run its robustness checks, save table and figure."""
    predictors, controls = list(predictors or []), list(controls or [])
    label = LASDA_MODELS.get(model, model)
    res = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second)
    what = res.get("term") or (predictors[0] if predictors else second)
    record_result(hypothesis_id, f"{label}" + (f" ({what})" if what else ""), estimate=res.get("estimate"),
                  std_error=res.get("std_error"), statistic=res.get("statistic"), df=res.get("df"),
                  p_value=res.get("p_value"), ci_lower=res.get("ci_lower"), ci_upper=res.get("ci_upper"), n=res.get("n"),
                  effect_size=res.get("effect_size"), effect_size_name=res.get("effect_size_name", ""), note=res.get("note", ""))
    key = str(hypothesis_id).lower()
    if "fit" in res and hasattr(res["fit"], "params") and hasattr(res["fit"], "bse"):
        try:
            save_table(_coef_table(res["fit"]), f"{key}_model")
        except Exception:
            pass
    elif "table" in res:
        save_table(res["table"].reset_index() if not isinstance(res["table"].index, _pd.RangeIndex) else res["table"], f"{key}_model")
    else:
        save_table(_pd.DataFrame([{k: v for k, v in res.items() if not isinstance(v, (_pd.DataFrame,)) and k not in ("fit",)}]),
                   f"{key}_model")

    # Robustness checks of the same quantity (each one is skipped if it does not apply)
    for check in robustness or ():
        try:
            if check == "robust_se" and model in ("ols", "logit", "poisson", "negbin") and not cluster:
                r = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov="HC3")
                name = "Robust (HC3) standard errors"
            elif check == "controls" and controls and model in ("ols", "logit", "poisson", "negbin", "ordinal", "mixed"):
                r = _run(model, data, outcome, predictors, [], moderator, mediator, cluster, second)
                name = "Without control variables"
            elif check == "nonparametric" and (model in _NONPARAMETRIC or (model == "ols" and len(predictors) == 1
                                                                           and not controls and not moderator
                                                                           and _numeric(data[predictors[0]]))):
                alt = _NONPARAMETRIC.get(model, "spearman")
                df = _clean(data, [outcome] + predictors + [second])
                r = (_wilcoxon(df, outcome, second) if alt == "wilcoxon" else
                     _run(alt, data, outcome, predictors, controls, moderator, mediator, cluster, second))
                name = {"mannwhitney": "Mann-Whitney U test", "kruskal": "Kruskal-Wallis test", "spearman": "Spearman correlation",
                        "wilcoxon": "Wilcoxon signed-rank test"}[alt]
            elif check == "outliers" and model not in ("chisq",) and _numeric(data[outcome]) and data[outcome].nunique() > 2:
                r = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, trim=True)
                name = "Without extreme values (|z| > 3)"
            else:
                continue
            record_robustness(hypothesis_id, name, estimate=r.get("estimate"), p_value=r.get("p_value"),
                              std_error=r.get("std_error"), n=r.get("n"), ci_lower=r.get("ci_lower"), ci_upper=r.get("ci_upper"))
        except Exception as e:   # a check that cannot run is reported, never faked
            record_robustness(hypothesis_id, f"{check} (could not run)", note=str(e)[:120])

    if figure:
        try:
            _figure(key, model, _clean(data, [outcome] + predictors[:1] + [second]), outcome, predictors, second)
        except Exception:
            pass
    return res


def _figure(key, model, df, outcome, predictors, second):
    x = predictors[0] if predictors else None
    fig, ax = plt.subplots(figsize=(6, 4))
    if model == "paired_ttest":
        ax.boxplot([df[outcome], df[second]])
        ax.set_xticks([1, 2], [outcome, second])
        ax.set_ylabel("value")
    elif x is not None and _numeric(df[x]) and df[x].nunique() > 2 and _numeric(df[outcome]) and df[outcome].nunique() > 2:
        ax.scatter(df[x], df[outcome], s=12, alpha=0.5, color="#2346c4")
        b, a = _np.polyfit(df[x], df[outcome], 1)
        xs = _np.linspace(df[x].min(), df[x].max(), 50)
        ax.plot(xs, a + b * xs, color="#b42318")
        ax.set_xlabel(x); ax.set_ylabel(outcome)
    elif x is not None and _numeric(df[outcome]) and df[outcome].nunique() > 2:
        groups = sorted(df[x].unique(), key=str)
        ax.boxplot([df.loc[df[x] == g, outcome] for g in groups])
        ax.set_xticks(range(1, len(groups) + 1), [str(g) for g in groups])
        ax.set_xlabel(x); ax.set_ylabel(outcome)
    elif x is not None:
        _pd.crosstab(df[x], df[outcome], normalize="index").plot.bar(stacked=True, ax=ax, colormap="Blues")
        ax.set_ylabel("share"); ax.set_xlabel(x)
    else:
        plt.close(fig)
        return
    ax.set_title(f"{key.upper()}: {outcome}" + (f" by {x}" if x else ""))
    save_figure(fig, f"{key}_plot")
