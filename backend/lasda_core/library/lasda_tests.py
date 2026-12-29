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
    "process": "Mediation and moderation (PROCESS)",
}


# ---------- small helpers ----------

def _numeric(s):
    return _pd.api.types.is_numeric_dtype(s) and not _pd.api.types.is_bool_dtype(s)


def _term(df, v, opts=None):
    if _numeric(df[v]):
        return v
    ref = ((opts or {}).get("reference") or {}).get(v)
    return f"C({v}, Treatment(reference={_level(df[v], ref)!r}))" if ref is not None else f"C({v})"


def _level(s, wanted):
    """The group of s that the researcher named (spelling and case need not match exactly)."""
    groups = [g for g in _pd.unique(s.dropna())]
    for g in groups:
        if str(g) == str(wanted):
            return g
    for g in groups:
        if str(g).strip().lower() == str(wanted).strip().lower():
            return g
    raise ValueError(f"{s.name} has no group \"{wanted}\"; its groups are: {', '.join(map(str, sorted(groups, key=str)[:12]))}")


def _safe(text):
    import re as _re
    return _re.sub(r"\W+", "_", str(text)).strip("_") or "group"


def _versus_rest(data, versus_rest, roles):
    """One group against all the others: a 0/1 column (1 = the group) takes the variable's place in the test.
    Missing values stay missing."""
    if not versus_rest:
        return data, roles
    data = data.copy()
    for var, group in versus_rest.items():
        if var not in data.columns:
            raise KeyError(f"Not in the data: {var}")
        level = _level(data[var], group)
        new = f"{var}_{_safe(level)}"
        data[new] = (data[var] == level).astype(float).where(data[var].notna())
        roles = {k: ([new if x == var else x for x in v] if isinstance(v, list) else (new if v == var else v))
                 for k, v in roles.items()}
    return data, roles


def _only(data, only):
    """Only the groups the hypothesis names ('women and men' when gender also has a third group): the other rows of that
    variable are left out of this test (and only this test)."""
    for var, wanted in (only or {}).items():
        if var not in data.columns:
            raise KeyError(f"Not in the data: {var}")
        levels = [_level(data[var], g) for g in wanted]
        data = data[data[var].isin(levels)].copy()
        if isinstance(data[var].dtype, _pd.CategoricalDtype):
            data[var] = data[var].cat.remove_unused_categories()
    return data


def _sq(v):
    return f"I({v} ** 2)"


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


def _key_terms(names, predictor, moderator=None, prefix=None, curved=False):
    """The parameters that carry the hypothesis: the predictor's coefficient, or one per group of a categorical
    predictor (and the same for an interaction with a moderator). A curved effect: the squared term."""
    names = list(names)
    if moderator:
        hits = [n for n in names if ":" in n and predictor in n and moderator in n]
        if hits:
            return hits
    if curved:
        hits = [n for n in names if n in (_sq(predictor), f"{predictor}_squared")]
        if hits:
            return hits
    starts = (prefix,) if prefix else (f"C({predictor})", f"C({predictor}, ")
    hits = [n for n in names if n == predictor] or [n for n in names if n.startswith(starts)]
    if hits:
        return hits
    raise KeyError(f"No coefficient for {predictor} in the model")


def _key_param(params, predictor, moderator=None):
    return _key_terms(params.index, predictor, moderator)[0]


def _overall(fit, terms, use_f):
    """One test of all the groups of a categorical predictor together (Wald F or chi-square): the hypothesis is
    decided on this, not on one group's coefficient."""
    names = list(fit.params.index)
    R = _np.zeros((len(terms), len(names)))
    for i, term in enumerate(terms):
        R[i, names.index(term)] = 1.0
    w = fit.wald_test(R, use_f=use_f, scalar=True)
    stat, p = float(_np.squeeze(w.statistic)), float(_np.squeeze(w.pvalue))
    df1 = float(getattr(w, "df_num", None) or len(terms))
    df2 = float(getattr(w, "df_denom", None) or _np.nan) if use_f else _np.nan
    return stat, p, df1, df2


def _groups_note(df, predictor, terms, key, stat, p, df1, df2, use_f):
    levels = sorted(_pd.Series(df[predictor]).dropna().astype(str).unique())
    named = [t.split("[T.", 1)[-1].rstrip("]") if "[T." in t else t.split(predictor + "_", 1)[-1] for t in terms]
    ref = next((lv for lv in levels if lv not in named), levels[0] if levels else "?")
    test = f"F({df1:.0f}, {df2:.0f})" if use_f and not _np.isnan(df2) else f"chi-square({df1:.0f})"
    pt = "< 0.001" if p < 0.001 else f"= {p:.3f}"
    return (f"Overall test across the {len(terms) + 1} groups of {predictor}: {test} = {stat:.2f}, p {pt}. "
            f"The estimate shown is the largest difference from the reference group ({ref}): {key}.")


def _with_overall(out, fit, df, predictor, terms, key, use_f):
    """A categorical predictor with several groups: the statistic, p and df come from the overall test."""
    if len(terms) < 2:
        return out
    stat, p, df1, df2 = _overall(fit, terms, use_f)
    out.update(statistic=stat, p_value=p, df=df2 if use_f else df1,
               note=_groups_note(df, predictor, terms, key, stat, p, df1, df2, use_f))
    return out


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

def _regress(kind, df, outcome, predictors, controls, moderator, cluster, cov="nonrobust", opts=None):
    terms = [_term(df, v, opts) for v in predictors + controls]
    terms += [_sq(v) for v in (opts or {}).get("squared", []) if v in predictors + controls and _numeric(df[v])]
    if moderator:
        terms.append(f"{_term(df, predictors[0], opts)}:{_term(df, moderator, opts)}")
        if moderator not in predictors + controls:
            terms.append(_term(df, moderator, opts))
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


def _curved(opts, predictors, moderator=None):
    return bool(predictors) and not moderator and predictors[0] in (opts or {}).get("squared", [])


def _curve_note(fit, x, sq):
    """The linear and squared terms of a curved effect, and where the curve turns."""
    b1, b2 = float(fit.params.get(x, _np.nan)), float(fit.params[sq])
    turn = -b1 / (2 * b2) if b2 else _np.nan
    shape = "levels off / turns down as it grows (inverted U)" if b2 < 0 else "rises faster / turns up as it grows (U shape)"
    return (f"Curved effect of {x}: linear term {b1:.4g}, squared term {b2:.4g} (the hypothesis is decided on the squared "
            f"term); the effect {shape}" + (f", turning at {x} = {turn:.4g}" if _np.isfinite(turn) else "") + ".")


def _regression_result(kind, df, outcome, predictors, controls, moderator, cluster, cov="nonrobust", opts=None):
    if kind == "logit":
        df = df.copy()
        df[outcome], one = _as_binary(df[outcome])
    fit = _regress(kind, df, outcome, predictors, controls, moderator, cluster, cov, opts)
    terms = _key_terms(fit.params.index, predictors[0], moderator, curved=_curved(opts, predictors, moderator))
    key = max(terms, key=lambda k: abs(float(fit.params[k])))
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
    if _curved(opts, predictors, moderator):
        out["note"] = _curve_note(fit, predictors[0], key)
    return _with_overall(out, fit, df, predictors[0], terms, key, use_f=kind == "ols")


def _ordinal_result(df, outcome, predictors, controls, moderator, cluster, cov=None, opts=None):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    X = df[predictors + controls].copy()
    for v, ref in ((opts or {}).get("reference") or {}).items():   # the named group first: it becomes the reference
        if v in X and not _numeric(X[v]):
            level = _level(X[v], ref)
            X[v] = _pd.Categorical(X[v], categories=[level] + sorted([g for g in X[v].dropna().unique() if g != level], key=str))
    X = _pd.get_dummies(X, drop_first=True).astype(float)
    for v in (opts or {}).get("squared", []):
        if v in X:
            X[f"{v}_squared"] = X[v] ** 2
    y = _pd.Categorical(df[outcome], ordered=True)
    fit = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    if _curved(opts, predictors) and f"{predictors[0]}_squared" in X:
        terms = [f"{predictors[0]}_squared"]
    else:
        terms = [c for c in X.columns if c == predictors[0] or (c.startswith(predictors[0] + "_") and not c.endswith("_squared"))]
    key = max(terms, key=lambda k: abs(float(fit.params[k])))
    est, se = float(fit.params[key]), float(fit.bse[key])
    out = {"estimate": est, "std_error": se, "statistic": est / se, "p_value": float(fit.pvalues[key]),
           "ci_lower": est - 1.96 * se, "ci_upper": est + 1.96 * se, "n": int(fit.nobs), "df": _np.nan,
           "effect_size": float(_np.exp(est)), "effect_size_name": "proportional odds ratio", "fit": fit, "term": key}
    return _with_overall(out, fit, df, predictors[0], terms, key, use_f=False)


def _mixed_result(df, outcome, predictors, controls, moderator, cluster, cov=None, opts=None):
    terms = [_term(df, v, opts) for v in predictors + controls]
    terms += [_sq(v) for v in (opts or {}).get("squared", []) if v in predictors + controls and _numeric(df[v])]
    if moderator:
        terms.append(f"{_term(df, predictors[0], opts)}:{_term(df, moderator, opts)}")
    fit = _smf.mixedlm(f"{outcome} ~ " + " + ".join(terms), df, groups=df[cluster]).fit(reml=True)
    keys = _key_terms(fit.params.index, predictors[0], moderator, curved=_curved(opts, predictors, moderator))
    key = max(keys, key=lambda k: abs(float(fit.params[k])))
    lo, hi = [float(x) for x in fit.conf_int().loc[key]]
    out = {"estimate": float(fit.params[key]), "std_error": float(fit.bse[key]), "statistic": float(fit.tvalues[key]),
           "p_value": float(fit.pvalues[key]), "ci_lower": lo, "ci_upper": hi, "n": int(fit.nobs), "df": _np.nan,
           "effect_size": _np.nan, "effect_size_name": f"random intercept for {cluster}", "fit": fit, "term": key}
    return _with_overall(out, fit, df, predictors[0], keys, key, use_f=False)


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


# ---------- PROCESS: mediation, moderation and moderated mediation (Hayes' models) ----------
# One engine for every model: any number of mediators (parallel, serial or both), up to two moderators (W, Z) on any
# path, W and Z interacting or not; X, W, Z and the covariates may be numbers, yes/no or several groups. The outcome
# is continuous (OLS) or yes/no (logistic), mediators are numeric (OLS), as in PROCESS. Indirect effects are products
# of the path coefficients, conditional on W and Z where they moderate a path, with percentile bootstrap CIs.
# Path codes: a = X -> every mediator, a1 = X -> the first, b = every mediator -> Y, bk = the last -> Y, c = X -> Y
# (direct), d = every mediator -> mediator link; or one path by name, e.g. "X->M2", "M1->M2", "satisfaction->loyalty".

# Hayes' numbered models (PROCESS 3 and later): mediators, W paths, Z paths, paths where W and Z interact
PROCESS_MODELS = {
    1: ("none", "c", "", ""), 2: ("none", "c", "c", ""), 3: ("none", "c", "c", "c"),
    4: ("parallel", "", "", ""), 5: ("parallel", "c", "", ""), 6: ("serial", "", "", ""),
    7: ("parallel", "a", "", ""), 8: ("parallel", "a c", "", ""), 9: ("parallel", "a", "a", ""),
    10: ("parallel", "a c", "a c", ""), 11: ("parallel", "a", "a", "a"), 12: ("parallel", "a c", "a c", "a c"),
    13: ("parallel", "a c", "a", "a"), 14: ("parallel", "b", "", ""), 15: ("parallel", "b c", "", ""),
    16: ("parallel", "b", "b", ""), 17: ("parallel", "b c", "b c", ""), 18: ("parallel", "b", "b", "b"),
    19: ("parallel", "b c", "b c", "b c"), 20: ("parallel", "b c", "b", "b"), 21: ("parallel", "a", "b", ""),
    22: ("parallel", "a c", "b", ""), 28: ("parallel", "a", "b c", ""), 29: ("parallel", "a c", "b c", ""),
    58: ("parallel", "a b", "", ""), 59: ("parallel", "a b c", "", ""), 60: ("parallel", "a b", "a", ""),
    61: ("parallel", "a b c", "a", ""), 62: ("parallel", "a b", "a c", ""), 63: ("parallel", "a b c", "a c", ""),
    64: ("parallel", "a b", "b", ""), 65: ("parallel", "a b c", "b", ""), 66: ("parallel", "a b", "b c", ""),
    67: ("parallel", "a b c", "b c", ""), 68: ("parallel", "a b", "a", "a"), 69: ("parallel", "a b c", "a c", "a c"),
    70: ("parallel", "a b", "b", "b"), 71: ("parallel", "a b c", "b c", "b c"), 72: ("parallel", "a b", "a b", "a b"),
    73: ("parallel", "a b c", "a b c", "a b c"), 75: ("parallel", "a b", "a b", ""), 76: ("parallel", "a b c", "a b c", ""),
    80: ("into_last", "", "", ""), 81: ("from_first", "", "", ""), 82: ("two_chains", "", "", ""),
    83: ("serial", "a1", "", ""), 84: ("serial", "a", "", ""), 85: ("serial", "a c", "", ""),
    86: ("serial", "a1 c", "", ""), 87: ("serial", "bk", "", ""), 88: ("serial", "b", "", ""),
    89: ("serial", "b c", "", ""), 90: ("serial", "bk c", "", ""), 91: ("serial", "d", "", ""),
    92: ("serial", "a b c d", "", ""),
}


def _p_links(order, meds):
    """Mediator -> mediator links of an arrangement."""
    k = len(meds)
    if order == "serial":
        return [(meds[i], meds[j]) for i in range(k) for j in range(i + 1, k)]
    if order == "into_last":
        return [(m, meds[-1]) for m in meds[:-1]]
    if order == "from_first":
        return [(meds[0], m) for m in meds[1:]]
    if order == "two_chains" and k == 4:
        return [(meds[0], meds[2]), (meds[1], meds[3])]
    return []


def _p_paths(codes, x, y, meds, links):
    """Path codes (see above) -> a set of (from, to) pairs."""
    names = {"X": x, "Y": y, **{f"M{i + 1}": m for i, m in enumerate(meds)}}
    out = set()
    for code in (codes.replace(",", " ").split() if isinstance(codes, str) else list(codes or [])):
        c = str(code).strip()
        if not c:
            continue
        low = c.lower().replace(" ", "")
        if low in ("a", "x->m"):
            out |= {(x, m) for m in meds}
        elif low == "a1":
            out |= {(x, meds[0])} if meds else set()
        elif low in ("b", "m->y"):
            out |= {(m, y) for m in meds}
        elif low == "bk":
            out |= {(meds[-1], y)} if meds else set()
        elif low in ("c", "x->y"):
            out.add((x, y))
        elif low in ("d", "m->m"):
            out |= set(links)
        elif "->" in c:
            f, t = [names.get(s.strip(), names.get(s.strip().upper(), s.strip())) for s in c.split("->", 1)]
            out.add((f, t))
        else:
            raise ValueError(f"Unknown path \"{c}\": use a, a1, b, bk, c, d or a path such as X->M1")
    return out


def _p_spec(spec, x, y):
    """The full structure of one hypothesis: mediators, links, the paths W and Z moderate, Hayes' model number."""
    spec = dict(spec or {})
    meds = [m for m in spec.get("mediators") or [] if m]
    n = spec.get("model")
    if n:
        n = int(n)
        if n not in PROCESS_MODELS:
            raise ValueError(f"PROCESS model {n} is not one of the models LASDA runs: {', '.join(map(str, PROCESS_MODELS))}")
        order, wp, zp, tp = PROCESS_MODELS[n]
        if order == "none" and meds:
            raise ValueError(f"PROCESS model {n} has no mediator")
        if order != "none" and not meds:
            raise ValueError(f"PROCESS model {n} needs at least one mediator")
        links = _p_links(order, meds)
    else:
        links = [tuple(l) for l in spec.get("links") or []] or _p_links(spec.get("order", "parallel"), meds)
        wp, zp = spec.get("W_paths") or "", spec.get("Z_paths") or ""
        tp = (wp if spec.get("three_way") else "")
        if spec.get("W") and not wp:
            wp = "c" if not meds else "a"
    w, z = spec.get("W"), spec.get("Z")
    if n and wp and not w:
        raise ValueError(f"PROCESS model {n} needs a moderator (W)")
    if n and zp and not z:
        raise ValueError(f"PROCESS model {n} needs a second moderator (Z)")
    if z and not w:
        raise ValueError("a second moderator (Z) needs a first one (W)")
    P = {"W": _p_paths(wp, x, y, meds, links) if w else set(), "Z": _p_paths(zp, x, y, meds, links) if z else set()}
    P["WZ"] = (_p_paths(tp, x, y, meds, links) & P["W"] & P["Z"]) if (w and z) else set()
    for v in ("W", "Z"):
        for f, t in P[v]:
            if f not in [x] + meds or t not in meds + [y] or (f in meds and t in meds and (f, t) not in links) or f == t:
                raise ValueError(f"{spec.get(v)} cannot moderate {f} -> {t}: that path is not in the model")
    return {"meds": meds, "links": links, "W": w, "Z": z, "paths": P, "model": n or _p_number(meds, links, P, x, y)}


def _p_number(meds, links, P, x, y):
    """Hayes' number of a structure, or None (a structure of its own)."""
    for n, (order, wp, zp, tp) in PROCESS_MODELS.items():
        if (order == "none") != (not meds) or (order == "serial" and len(meds) < 2) or (order == "two_chains" and len(meds) != 4) \
                or (order in ("into_last", "from_first") and len(meds) < 3):
            continue
        if order != "none" and set(_p_links(order, meds)) != set(links):
            continue
        W, Z = _p_paths(wp, x, y, meds, links), _p_paths(zp, x, y, meds, links)
        if W == P["W"] and Z == P["Z"] and (_p_paths(tp, x, y, meds, links) & W & Z) == P["WZ"]:
            return n
    return None


def _p_code(df, v, ref=None):
    """Columns for one variable: a number stays as it is; two groups become 0/1; more groups, one 0/1 column per group
    except the reference. Returns (columns {name: values}, probe points [(label, {column: value})], description)."""
    s = df[v]
    if _numeric(s):
        vals = s.astype(float).values
        u = _np.unique(vals)
        if len(u) <= 2:
            pts = [(f"{v} = {g:g}", {v: float(g)}) for g in u]
        else:
            pts = [(f"{v} = {q:.4g} ({p}th percentile)", {v: float(q)}) for p, q in zip((16, 50, 84), _np.percentile(vals, [16, 50, 84]))]
        return {v: vals}, pts, ""
    levels = sorted(s.astype(str).unique(), key=str)
    if ref is not None:
        r = str(_level(s, ref))
        levels = [r] + [g for g in levels if g != r]
    if len(levels) < 2:
        raise ValueError(f"{v} has only one value")
    if len(levels) == 2:
        return ({v: (s.astype(str) == levels[1]).astype(float).values},
                [(f"{v} = {levels[0]}", {v: 0.0}), (f"{v} = {levels[1]}", {v: 1.0})], f"{v}: 1 = {levels[1]}, 0 = {levels[0]}")
    cols = {f"{v}={g}": (s.astype(str) == g).astype(float).values for g in levels[1:]}
    pts = [(f"{v} = {levels[0]}", {c: 0.0 for c in cols})] + [(f"{v} = {g}", {c: float(c == f"{v}={g}") for c in cols}) for g in levels[1:]]
    return cols, pts, f"{v}: each group compared with {levels[0]}"


def _p_logit(y, X, iters=60):
    b = _np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + _np.exp(-_np.clip(X @ b, -30, 30)))
        step = _np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        b += step
        if _np.max(_np.abs(step)) < 1e-9:
            return b
    raise ValueError("the logistic regression did not converge")


def _p_fit(y, X, logit):
    return _p_logit(y, X) if logit else _np.linalg.lstsq(X, y, rcond=None)[0]


def _p_cov(y, X, b, logit, hc3=False):
    if logit:
        p = 1 / (1 + _np.exp(-_np.clip(X @ b, -30, 30)))
        return _np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    XtXi = _np.linalg.inv(X.T @ X)
    e = y - X @ b
    if hc3:
        h = _np.einsum("ij,jk,ik->i", X, XtXi, X)
        return XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    return XtXi * (e @ e) / (len(y) - X.shape[1])


def _process(df, outcome, x, covariates, spec, boot=5000, seed=None, level=None, hc3=False, ref=None):
    """Fit the model, bootstrap it and return every effect (see the comment above)."""
    level = level or 1 - float(globals().get("ALPHA", 0.05))
    S = _p_spec(spec, x, outcome)
    meds, links, P, w, z = S["meds"], S["links"], S["paths"], S["W"], S["Z"]
    cols, notes = {}, []
    xcols, _, d = _p_code(df, x, ref.get(x) if ref else None)
    cols.update(xcols)
    notes += [d] if d else []
    X = list(xcols)
    probes = {"W": [("", {})], "Z": [("", {})]}
    mcols = {}
    for role, v in (("W", w), ("Z", z)):
        if v:
            c, pts, d = _p_code(df, v, ref.get(v) if ref else None)
            chosen = (spec.get("probes") or {}).get(role)
            if chosen and len(c) == 1 and _numeric(df[v]):   # values the researcher chose
                pts = [(f"{v} = {float(q):.4g}", {v: float(q)}) for q in chosen]
            cols.update(c); mcols[role] = list(c); probes[role] = pts
            notes += [d] if d else []
    for m in meds:
        if not _numeric(df[m]):
            c, _, d = _p_code(df, m)
            if len(c) > 1:
                raise ValueError(f"the mediator {m} has several groups; a mediator must be a number or yes/no")
            cols[m] = list(c.values())[0]; notes.append(f"mediator {d}")
        else:
            cols[m] = df[m].astype(float).values
    cov = []
    for v in covariates:
        if v in (x, w, z) or v in meds:
            continue
        c, _, _ = _p_code(df, v)
        cols.update(c); cov += list(c)
    yv = df[outcome]
    logit = not _numeric(yv) or yv.nunique() == 2
    one = ""
    if logit:
        ybin, one = _as_binary(yv)
        cols[outcome] = ybin.values
        notes.append(f"{outcome} is yes/no: logistic regression for it (effects on the log-odds scale; 1 = {one})")
    else:
        cols[outcome] = yv.astype(float).values

    def src_cols(v):
        return X if v == x else [v]

    eqs = {}
    for target in meds + [outcome]:
        inc = [x] + [f for f, t in links if t == target] + (meds if target == outcome else [])
        inc = list(dict.fromkeys(inc))
        terms = [c for v in inc for c in src_cols(v)] + cov
        for src in inc:
            for role in ("W", "Z"):
                if (src, target) in P[role]:
                    terms += mcols[role] + [f"{s}*{m}" for s in src_cols(src) for m in mcols[role]]
            if (src, target) in P["WZ"]:
                terms += [f"{a}*{b}" for a in mcols["W"] for b in mcols["Z"]]
                terms += [f"{s}*{a}*{b}" for s in src_cols(src) for a in mcols["W"] for b in mcols["Z"]]
        eqs[target] = ["const"] + list(dict.fromkeys(terms))
    n = len(df)

    def column(t):
        if t == "const":
            return _np.ones(n)
        out = _np.ones(n)
        for part in t.split("*"):
            out = out * cols[part]
        return out
    design = {t: _np.column_stack([column(c) for c in terms]) for t, terms in eqs.items()}
    yvec = {t: cols[t] for t in eqs}
    fam = {t: (logit and t == outcome) for t in eqs}

    def coefs(idx=None):
        out = {}
        for t in eqs:
            Xd, yy = (design[t], yvec[t]) if idx is None else (design[t][idx], yvec[t][idx])
            out[t] = dict(zip(eqs[t], _p_fit(yy, Xd, fam[t])))
        return out

    def slope(b, src, wv, zv):
        s = b.get(src, 0.0)
        for wc, a in wv.items():
            s += b.get(f"{src}*{wc}", 0.0) * a
        for zc, c in zv.items():
            s += b.get(f"{src}*{zc}", 0.0) * c
            for wc, a in wv.items():
                s += b.get(f"{src}*{wc}*{zc}", 0.0) * a * c
        return s

    chains = []   # every route X -> mediators -> Y
    def walk(route):
        last = route[-1]
        chains.append(route)
        for f, t in links:
            if f == last and t not in route:
                walk(route + [t])
    for m in meds:
        walk([m])
    uses = lambda chain, role: any(l in P[role] for l in zip([x] + chain, chain + [outcome]))   # noqa: E731

    effects = []   # (kind, x column, route, W label, Z label, function of the coefficients)
    for xc in X:
        xl = "" if len(X) == 1 else xc.split("=", 1)[1]
        def ind(chain, wv, zv, xc=xc):
            def f(B):
                links_ = list(zip([x] + chain, chain + [outcome]))
                e = 1.0
                for (fr, to) in links_:
                    e *= slope(B[to], xc if fr == x else fr, wv, zv)
                return e
            return f
        route_name = lambda ch: " -> ".join([x] + ch + [outcome])   # noqa: E731
        for ch in chains:
            dep_w, dep_z = uses(ch, "W"), uses(ch, "Z")
            for wl, wv in (probes["W"] if dep_w else [("", {})]):
                for zl, zv in (probes["Z"] if dep_z else [("", {})]):
                    effects.append(("indirect", xl, route_name(ch), wl, zl, ind(ch, wv, zv)))
            for role, other in (("W", "Z"), ("Z", "W")):   # index of moderated mediation: linear in the moderator
                if not uses(ch, role):
                    continue
                n_links = sum(l in P[role] for l in zip([x] + ch, ch + [outcome]))
                ols = probes[other] if uses(ch, other) else [("", {})]
                for ol, ov in ols:
                    if n_links == 1:
                        for pl, pv in probes[role][1:] if len(mcols[role]) > 1 else [(None, {mcols[role][0]: 1.0})]:
                            base = {c: 0.0 for c in mcols[role]}
                            unit = pv if pl else {mcols[role][0]: 1.0}
                            mk = (lambda v1, v0, o, role=role, ch=ch: (lambda B: (ind(ch, v1, o)(B) - ind(ch, v0, o)(B)) if role == "W"
                                                                      else (ind(ch, o, v1)(B) - ind(ch, o, v0)(B))))
                            label = f"index of moderated mediation ({spec.get(role)})" + (f": {pl.split(' = ', 1)[1]} vs {probes[role][0][0].split(' = ', 1)[1]}" if pl else "")
                            effects.append(("index", xl, route_name(ch), label if role == "W" else ol, label if role == "Z" else ol,
                                            mk(unit, base, ov)))
                    else:   # the moderator is on two links: no single index; highest vs lowest probe
                        hi_, lo_ = probes[role][-1], probes[role][0]
                        f = (lambda B, h=hi_[1], l=lo_[1], o=ov, role=role, ch=ch: (ind(ch, h, o)(B) - ind(ch, l, o)(B)) if role == "W"
                             else (ind(ch, o, h)(B) - ind(ch, o, l)(B)))
                        effects.append(("contrast", xl, route_name(ch), f"{hi_[0]} minus {lo_[0]}" if role == "W" else ol,
                                        f"{hi_[0]} minus {lo_[0]}" if role == "Z" else ol, f))
        if len(chains) > 1:
            dw = any(uses(c, "W") for c in chains)
            dz = any(uses(c, "Z") for c in chains)
            for wl, wv in (probes["W"] if dw else [("", {})]):
                for zl, zv in (probes["Z"] if dz else [("", {})]):
                    fs = [ind(c, wv, zv) for c in chains]
                    effects.append(("total indirect", xl, "all routes", wl, zl, lambda B, fs=fs: sum(f(B) for f in fs)))

    try:
        B0 = coefs()
    except (ValueError, _np.linalg.LinAlgError):
        if logit:
            raise ValueError(_p_separation(design[outcome], eqs[outcome], yvec[outcome], outcome, one)) from None
        raise
    rng = _np.random.default_rng(int(seed if seed is not None else globals().get("SEED", 42)))
    draws, failed = [], 0
    if any(k != "direct" for k, *_ in effects) and boot:
        for _ in range(int(boot)):
            idx = rng.integers(0, n, n)
            try:
                Bb = coefs(idx)
                draws.append([e[5](Bb) for e in effects])
            except (ValueError, _np.linalg.LinAlgError):
                failed += 1
    draws = _np.array(draws) if draws else _np.zeros((0, len(effects)))
    alpha = 1 - level
    rows = []
    for i, (kind, xl, route, wl, zl, f) in enumerate(effects):
        est = float(f(B0))
        d = draws[:, i] if len(draws) else _np.array([])
        lo, hi = (_np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if len(d) else (_np.nan, _np.nan))
        rows.append({"effect": kind, "x": xl, "route": route, "W": wl, "Z": zl, "estimate": est,
                     "boot_se": float(_np.std(d, ddof=1)) if len(d) > 1 else _np.nan, "ci_lower": float(lo), "ci_upper": float(hi),
                     "p_value": _np.nan, "how": "bootstrap"})

    # the outcome equation with standard errors: direct and conditional direct effects, interactions
    tables = []
    covs = {}
    for t in eqs:
        Xd, yy, b = design[t], yvec[t], _np.array([B0[t][c] for c in eqs[t]])
        V = _p_cov(yy, Xd, b, fam[t], hc3)
        covs[t] = V
        se = _np.sqrt(_np.diag(V))
        dfree = n - Xd.shape[1]
        stat = b / se
        p = 2 * (_st.norm.sf(_np.abs(stat)) if fam[t] else _st.t.sf(_np.abs(stat), dfree))
        crit = _st.norm.ppf(1 - alpha / 2) if fam[t] else _st.t.ppf(1 - alpha / 2, dfree)
        tables.append(_pd.DataFrame({"equation": t, "term": [c.replace("*", " x ") for c in eqs[t]], "estimate": b, "std_error": se,
                                     "statistic": stat, "p_value": p, "ci_lower": b - crit * se, "ci_upper": b + crit * se}))
    coef_table = _pd.concat(tables, ignore_index=True)

    def lin(t, grad):
        """Estimate, SE, statistic, p and CI of a linear combination of one equation's coefficients."""
        g = _np.array([grad.get(c, 0.0) for c in eqs[t]])
        b = _np.array([B0[t][c] for c in eqs[t]])
        est, se = float(g @ b), float(_np.sqrt(g @ covs[t] @ g))
        dfree = n - len(eqs[t])
        stat = est / se if se else _np.nan
        p = float(2 * (_st.norm.sf(abs(stat)) if fam[t] else _st.t.sf(abs(stat), dfree)))
        crit = _st.norm.ppf(1 - alpha / 2) if fam[t] else _st.t.ppf(1 - alpha / 2, dfree)
        return est, se, stat, p, est - crit * se, est + crit * se

    def grad_slope(src, wv, zv):
        g = {src: 1.0}
        for wc, a in wv.items():
            g[f"{src}*{wc}"] = a
        for zc, c in zv.items():
            g[f"{src}*{zc}"] = c
            for wc, a in wv.items():
                g[f"{src}*{wc}*{zc}"] = a * c
        return g
    dw, dz = (x, outcome) in P["W"], (x, outcome) in P["Z"]
    for xc in X:
        xl = "" if len(X) == 1 else xc.split("=", 1)[1]
        for wl, wv in (probes["W"] if dw else [("", {})]):
            for zl, zv in (probes["Z"] if dz else [("", {})]):
                est, se, stat, p, lo, hi = lin(outcome, grad_slope(xc, wv, zv))
                rows.append({"effect": "direct" if meds else "conditional effect", "x": xl, "route": f"{x} -> {outcome}",
                             "W": wl, "Z": zl, "estimate": est, "boot_se": se, "ci_lower": lo, "ci_upper": hi, "p_value": p,
                             "how": "regression"})
    effects_table = _pd.DataFrame(rows)

    # what decides the hypothesis
    res = {"n": n, "fit": None, "table": coef_table, "effects": effects_table, "failed": failed, "draws": len(draws),
           "model_number": S["model"], "notes": notes, "spec": S, "X": X, "logit": logit, "eqs": eqs, "B": B0, "covs": covs,
           "design": design, "yvec": yvec, "fam": fam,
           "probes": probes, "mcols": mcols}
    label = f"PROCESS model {S['model']}" if S["model"] else "Mediation and moderation model (own paths)"
    if not meds:   # moderation: the highest-order interaction with X
        top = [t for t in eqs[outcome] if t.count("*") == 2 and t.split("*")[0] in X] or \
              [t for t in eqs[outcome] if t.count("*") == 1 and t.split("*")[0] in X and t.split("*")[1] in mcols.get("W", [])]
        if not top:
            raise ValueError("no interaction with X in the model: name a moderator")
        tab = coef_table[coef_table.equation == outcome].set_index(_pd.Index(eqs[outcome]))
        key = max(top, key=lambda t: abs(tab.loc[t, "estimate"]))
        r = tab.loc[key]
        res.update(estimate=float(r.estimate), std_error=float(r.std_error), statistic=float(r.statistic), p_value=float(r.p_value),
                   ci_lower=float(r.ci_lower), ci_upper=float(r.ci_upper), df=float(n - len(eqs[outcome])) if not logit else _np.nan,
                   term=key.replace("*", " x "), test=f"{label}: interaction {key.replace('*', ' x ')}")
        if len(top) > 1:   # several groups: one test of all the interaction terms together
            g = _np.zeros((len(top), len(eqs[outcome])))
            for i, t in enumerate(top):
                g[i, eqs[outcome].index(t)] = 1
            b = _np.array([B0[outcome][c] for c in eqs[outcome]])
            W_ = float((g @ b) @ _np.linalg.solve(g @ covs[outcome] @ g.T, g @ b))
            k = len(top)
            if logit:
                res.update(statistic=W_, p_value=float(_st.chi2.sf(W_, k)), df=float(k))
                how = f"chi-square({k}) = {W_:.2f}"
            else:
                res.update(statistic=W_ / k, p_value=float(_st.f.sf(W_ / k, k, n - len(eqs[outcome]))))
                how = f"F({k}, {n - len(eqs[outcome])}) = {W_ / k:.2f}"
            notes.append(f"Overall test of the {k} interaction terms: {how}, p {_p_text(res['p_value'])}; the estimate shown is the largest term.")
        jn = _p_jn(res, x, w, outcome) if len(X) == 1 and w and not z and len(mcols["W"]) == 1 and len(probes["W"]) == 3 else ""
        cond = effects_table[effects_table.effect == "conditional effect"]
        notes.append("Effect of " + x + " on " + outcome + ": " + "; ".join(
            f"{_fmt_num(r.estimate)} at {', '.join(v for v in (r.W, r.Z) if v)} (p {_p_text(r.p_value)})" for r in cond.itertuples()) + "." + jn)
        res["note"] = " ".join(notes)
        return res
    cand = effects_table[effects_table.how == "bootstrap"]
    pick = None
    for kind in ("index", "contrast"):
        c = cand[cand.effect == kind]
        if len(c):
            pick = c.loc[c.estimate.abs().idxmax()]
            break
    if pick is None:
        c = cand[cand.effect == "total indirect"]
        c = c if len(c) else cand[cand.effect == "indirect"]
        pick = c.loc[c.estimate.abs().idxmax()]
    what = {"index": "index of moderated mediation", "contrast": "difference in the indirect effect",
            "total indirect": "total indirect effect", "indirect": "indirect effect"}[pick.effect]
    where = ", ".join(v for v in (pick.x and f"{x} = {pick.x}", pick.W, pick.Z) if v and not v.startswith("index of"))
    if pick.effect == "index":
        what = next(v for v in (pick.W, pick.Z) if v.startswith("index of"))
    res.update(estimate=float(pick.estimate), std_error=float(pick.boot_se), statistic=_np.nan, p_value=None,
               ci_lower=float(pick.ci_lower), ci_upper=float(pick.ci_upper), df=_np.nan,
               term=f"{what} ({pick.route}{'; ' + where if where else ''})", test=f"{label}: {what}")
    ind = cand[cand.effect.isin(["indirect", "total indirect"])]
    notes.append(f"Decided on the {int(level * 100)}% percentile bootstrap CI ({len(draws)} resamples"
                 + (f", {failed} failed" if failed else "") + "): it must not include 0. Indirect effects: " + "; ".join(
                     f"{r.route}{' at ' + ', '.join(v for v in (r.W, r.Z) if v) if (r.W or r.Z) else ''} {_fmt_num(r.estimate)} "
                     f"[{_fmt_num(r.ci_lower)}, {_fmt_num(r.ci_upper)}]" for r in ind.head(8).itertuples()) + ".")
    res["note"] = " ".join(notes)
    return res


def _p_separation(X, terms, y, outcome, one):
    """Why a logistic regression has no estimate: a predictor that splits the outcome perfectly (complete separation)."""
    for j, t in enumerate(terms):
        if t == "const":
            continue
        a, b = X[y == 1, j], X[y == 0, j]
        if len(a) and len(b) and (a.min() > b.max() or a.max() < b.min()):
            cut = f"above {b.max():g}" if a.min() > b.max() else f"below {b.min():g}"
            name = t.replace("*", " x ")
            return (f"Cannot be tested: {outcome} is perfectly predicted by {name} (every case with {name} {cut} has "
                    f"{outcome} = {one}, and no other case has). A logistic regression has no estimate then. If {outcome} is "
                    f"computed from {name}, test {name} as the outcome instead.")
    return (f"Cannot be tested: the logistic regression for {outcome} has no estimate (its predictors predict it perfectly "
            "or almost perfectly). Check whether a predictor is computed from the outcome, or combine small groups.")


def _fmt_num(v):
    return "NA" if v is None or not _np.isfinite(v) else f"{v:.4g}"


def _p_text(p):
    return "NA" if p is None or not _np.isfinite(p) else ("< 0.001" if p < 0.001 else f"= {p:.3f}")


def _p_jn(res, x, w, y):
    """Johnson-Neyman: the values of W where the effect of X turns significant (one numeric X and W)."""
    eq, B, V = res["eqs"][y], res["B"][y], res["covs"][y]
    iw = f"{x}*{w}"
    if x not in eq or iw not in eq:
        return ""
    i, j = eq.index(x), eq.index(iw)
    b1, b3 = B[x], B[iw]
    v11, v13, v33 = V[i, i], V[i, j], V[j, j]
    dfree = res["n"] - len(eq)
    alpha = float(globals().get("ALPHA", 0.05))
    crit = _st.norm.ppf(1 - alpha / 2) if res["logit"] else _st.t.ppf(1 - alpha / 2, dfree)
    A, Bq, C = b3 ** 2 - crit ** 2 * v33, 2 * (b1 * b3 - crit ** 2 * v13), b1 ** 2 - crit ** 2 * v11
    disc = Bq ** 2 - 4 * A * C
    if A == 0 or disc < 0:
        return " Johnson-Neyman: no value of " + w + " where the significance changes."
    roots = sorted(((-Bq - _np.sqrt(disc)) / (2 * A), (-Bq + _np.sqrt(disc)) / (2 * A)))
    lo_w, hi_w = [float(v) for v in (res["probes"]["W"][0][1][w], res["probes"]["W"][-1][1][w])]
    return (" Johnson-Neyman: the significance of the effect of " + x + " changes at " + w + " = "
            + " and ".join(f"{r:.4g}" for r in roots) + f" (16th to 84th percentile of {w}: {lo_w:.4g} to {hi_w:.4g}).")


def _process_result(df, outcome, predictors, controls, moderator, opts, cov="nonrobust"):
    p = dict((opts or {}).get("process") or {})
    if moderator and not p.get("W"):
        p["W"] = moderator
    covariates = list(predictors[1:]) + list(controls)
    res = _process(df, outcome, predictors[0], covariates, p, boot=p.get("boot", 5000), hc3=cov == "HC3",
                   ref=(opts or {}).get("reference") or {})
    res["effect_size"], res["effect_size_name"] = _np.nan, ""
    return res


def _process_figure(key, res, df, outcome, x):
    eff = res["effects"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    if not res["spec"]["meds"]:
        cond = eff[eff.effect == "conditional effect"].reset_index(drop=True)
        labels = [", ".join(v for v in (r.W, r.Z) if v) or "all" for r in cond.itertuples()]
        ax.errorbar(cond.estimate, range(len(cond)), xerr=[cond.estimate - cond.ci_lower, cond.ci_upper - cond.estimate],
                    fmt="o", color="#2346c4", capsize=3)
        ax.set_yticks(range(len(cond)), labels)
        ax.set_xlabel(f"effect of {x} on {outcome}")
    else:
        sh = eff[eff.effect.isin(["indirect", "total indirect"])].head(14).reset_index(drop=True)
        labels = [f"{r.route}" + (f" ({', '.join(v for v in (r.x, r.W, r.Z) if v)})" if (r.x or r.W or r.Z) else "") for r in sh.itertuples()]
        ax.errorbar(sh.estimate, range(len(sh)), xerr=[sh.estimate - sh.ci_lower, sh.ci_upper - sh.estimate],
                    fmt="o", color="#2346c4", capsize=3)
        ax.set_yticks(range(len(sh)), [lb[:60] for lb in labels], fontsize=7)
        ax.set_xlabel("indirect effect (bootstrap CI)")
    ax.axvline(0, color="#b42318", lw=1)
    ax.invert_yaxis()
    ax.set_title(f"{key.upper()}: " + (f"PROCESS model {res['model_number']}" if res["model_number"] else "mediation and moderation"))
    save_figure(fig, f"{key}_plot")


# ---------- the entry point ----------

def _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov="nonrobust", trim=False, opts=None):
    cols = [outcome] + predictors + controls + [moderator, mediator, cluster, second]
    proc = dict((opts or {}).get("process") or {})
    if model in ("process", "mediation"):
        if mediator and not proc.get("mediators"):
            proc["mediators"] = [mediator]
        cols += list(proc.get("mediators") or []) + [proc.get("W"), proc.get("Z")]
        opts = {**(opts or {}), "process": proc}
    df = _clean(data, cols)
    if trim:
        df = _without_outliers(df, [outcome] + predictors[:1])
    x = predictors[0] if predictors else None
    if model in ("ols", "logit", "poisson", "negbin"):
        return _regression_result(model, df, outcome, predictors, controls, moderator, cluster, cov, opts)
    if model == "ordinal":
        return _ordinal_result(df, outcome, predictors, controls, moderator, cluster, opts=opts)
    if model == "mixed":
        return _mixed_result(df, outcome, predictors, controls, moderator, cluster, opts=opts)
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
    if model in ("process", "mediation"):
        return _process_result(df, outcome, predictors, controls, moderator, opts, cov)
    raise ValueError(f"Unknown model {model}; LASDA models: {', '.join(LASDA_MODELS)}")


_NONPARAMETRIC = {"ttest": "mannwhitney", "anova": "kruskal", "correlation": "spearman", "paired_ttest": "wilcoxon"}


def lasda_test(hypothesis_id, model, data, outcome, predictors=(), controls=(), moderator=None, mediator=None,
               cluster=None, second=None, robustness=(), figure=True, squared=(), reference=None, versus_rest=None, process=None,
               only=None):
    """Run one hypothesis test from the LASDA library, record it, run its robustness checks, save table and figure.
    squared: variables entered with a squared term too (a curved effect: the hypothesis is decided on the squared term
    of the first predictor). reference: {variable: group} the other groups are compared with. versus_rest:
    {variable: group} compares that group with all the others together (a 0/1 variable takes its place). only:
    {variable: [group, group]} keeps only those groups of the variable for this test (the hypothesis names them).
    process (model "process"): {"mediators": [...], "order": "parallel" | "serial", "W": moderator, "Z": second moderator,
    "W_paths": "a b c d" codes, "Z_paths": ..., "three_way": W and Z interact, "model": Hayes' number, "boot": 5000}."""
    predictors, controls = list(predictors or []), list(controls or [])
    process = dict(process or {})
    data = _only(data, only)
    data, roles = _versus_rest(data, versus_rest, {"predictors": predictors, "controls": controls, "moderator": moderator,
                                                   "outcome": outcome, "squared": list(squared or []),
                                                   "mediators": list(process.get("mediators") or []), "Z": process.get("Z")})
    predictors, controls, moderator, outcome = roles["predictors"], roles["controls"], roles["moderator"], roles["outcome"]
    if process:
        process.update(mediators=roles["mediators"], Z=roles["Z"])
    opts = {"squared": roles["squared"], "reference": dict(reference or {}), "process": process}
    if model == "mediation":
        model = "process"
    label = LASDA_MODELS.get(model, model)
    res = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, opts=opts)
    what = res.get("term") or (predictors[0] if predictors else second)
    if model == "process":
        label, what = res["test"].split(":")[0], res["term"]
    record_result(hypothesis_id, f"{label}" + (f" ({what})" if what else ""), estimate=res.get("estimate"),
                  std_error=res.get("std_error"), statistic=res.get("statistic"), df=res.get("df"),
                  p_value=res.get("p_value"), ci_lower=res.get("ci_lower"), ci_upper=res.get("ci_upper"), n=res.get("n"),
                  effect_size=res.get("effect_size"), effect_size_name=res.get("effect_size_name", ""), note=res.get("note", ""))
    key = str(hypothesis_id).lower()
    if model == "process":   # the other effects as secondary rows, and the table of every effect
        save_table(res["effects"].round(6), f"{key}_effects")
        main = res.get("term", "")
        for r in res["effects"].itertuples():
            name = f"{r.effect}: {r.route}" + (f" ({', '.join(v for v in (r.x, r.W, r.Z) if v)})" if (r.x or r.W or r.Z) else "")
            if main.startswith(r.effect) or r.effect == "index" and "index" in main:
                continue
            record_result(hypothesis_id, name[:150], estimate=r.estimate, std_error=r.boot_se, ci_lower=r.ci_lower,
                          ci_upper=r.ci_upper, p_value=None if _np.isnan(r.p_value) else r.p_value, n=res["n"],
                          note="bootstrap CI" if r.how == "bootstrap" else "")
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
    if model == "process":
        opts = {**opts, "process": {**opts["process"], "boot": min(int(opts["process"].get("boot", 5000)), 1000)}}
    for check in robustness or ():
        try:
            if check == "robust_se" and (model in ("ols", "logit", "poisson", "negbin") or model == "process" and res.get("p_value") is not None) and not cluster:
                r = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, cov="HC3", opts=opts)
                name = "Robust (HC3) standard errors"
            elif check == "controls" and controls and model in ("ols", "logit", "poisson", "negbin", "ordinal", "mixed", "process"):
                r = _run(model, data, outcome, predictors, [], moderator, mediator, cluster, second, opts=opts)
                name = "Without control variables"
            elif check == "nonparametric" and model != "process" and not opts["squared"] and (model in _NONPARAMETRIC or (model == "ols" and len(predictors) == 1
                                                                           and not controls and not moderator
                                                                           and _numeric(data[predictors[0]]))):
                alt = _NONPARAMETRIC.get(model, "spearman")
                df = _clean(data, [outcome] + predictors + [second])
                r = (_wilcoxon(df, outcome, second) if alt == "wilcoxon" else
                     _run(alt, data, outcome, predictors, controls, moderator, mediator, cluster, second, opts=opts))
                name = {"mannwhitney": "Mann-Whitney U test", "kruskal": "Kruskal-Wallis test", "spearman": "Spearman correlation",
                        "wilcoxon": "Wilcoxon signed-rank test"}[alt]
            elif check == "outliers" and model not in ("chisq",) and _numeric(data[outcome]) and data[outcome].nunique() > 2:
                r = _run(model, data, outcome, predictors, controls, moderator, mediator, cluster, second, trim=True, opts=opts)
                name = "Without extreme values (|z| > 3)"
            else:
                continue
            record_robustness(hypothesis_id, name, estimate=r.get("estimate"), p_value=r.get("p_value"),
                              std_error=r.get("std_error"), n=r.get("n"), ci_lower=r.get("ci_lower"), ci_upper=r.get("ci_upper"))
        except Exception as e:   # a check that cannot run is reported, never faked
            record_robustness(hypothesis_id, f"{check} (could not run)", note=str(e)[:120])

    try:   # the model's assumptions, checked every time (quality control, not an option)
        _checks(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res)
    except Exception as e:
        save_table(_pd.DataFrame([{"check": "model checks", "result": "not run", "advice": str(e)[:150]}]), f"{key}_checks")
    if figure and model == "process":
        try:
            _process_figure(key, res, data, outcome, predictors[0])
        except Exception:
            pass
    elif figure:
        try:
            _figure(key, model, _clean(data, [outcome] + predictors[:1] + [second]), outcome, predictors, second,
                    curved=_curved(opts, predictors, moderator))
        except Exception:
            pass
    return res


def _figure(key, model, df, outcome, predictors, second, curved=False):
    x = predictors[0] if predictors else None
    fig, ax = plt.subplots(figsize=(6, 4))
    if model == "paired_ttest":
        ax.boxplot([df[outcome], df[second]])
        ax.set_xticks([1, 2], [outcome, second])
        ax.set_ylabel("value")
    elif x is not None and _numeric(df[x]) and df[x].nunique() > 2 and _numeric(df[outcome]) and df[outcome].nunique() > 2:
        ax.scatter(df[x], df[outcome], s=12, alpha=0.5, color="#2346c4")
        xs = _np.linspace(df[x].min(), df[x].max(), 50)
        ax.plot(xs, _np.polyval(_np.polyfit(df[x], df[outcome], 2 if curved else 1), xs), color="#b42318")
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



# ---------- model checks (assumptions), saved as "<id>_checks" ----------

def _row(check, statistic=None, p=None, ok=True, advice="", aid=""):
    """One check; 'assumption' names the assumption it tests (LASDA's helper words the Assumption checks section)."""
    return {"assumption": aid, "check": check, "statistic": None if statistic is None else round(float(statistic), 4),
            "p_value": None if p is None else float(p), "result": "OK" if ok else "Check", "advice": "" if ok else advice}


def _normality(x, what, aid="normality"):
    x = _pd.Series(x).dropna()
    if len(x) < 8:
        return _row(f"Normality of {what} (too few cases to test)", ok=True, aid=aid)
    stat, p = _st.shapiro(x.sample(5000, random_state=1) if len(x) > 5000 else x)
    large = len(x) >= 100
    return _row(f"Normality of {what} (Shapiro-Wilk)", stat, p, ok=p >= 0.05 or large,
                advice="not normal and the sample is small: rely on the nonparametric robustness check", aid=aid)


def _vif_rows(fit):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    E = _np.asarray(fit.model.exog, dtype=float)
    X = _pd.DataFrame(E, columns=list(fit.model.exog_names)[:E.shape[1]])   # ordinal models also name the thresholds
    cols = [c for c in X.columns if c.lower() not in ("intercept", "const")]
    if len(cols) < 2:
        return []
    if len(cols) == len(X.columns):   # no intercept in the design (ordinal models): VIF needs one
        X.insert(0, "const", 1.0)
    vifs = {c: variance_inflation_factor(X.values, list(X.columns).index(c)) for c in cols}
    worst = max(vifs, key=vifs.get)
    return [_row(f"Multicollinearity (largest VIF: {worst})", vifs[worst], None, ok=vifs[worst] < 5,
                 advice="predictors overlap strongly: coefficients are unstable; consider dropping or combining predictors",
                 aid="multicollinearity")]


def _lm_test(e, X):
    """Breusch-Pagan (Koenker) on residuals e and a design X with a constant column: n R^2 of e^2 on X."""
    X = _np.asarray(X, dtype=float)
    u = e ** 2
    b = _np.linalg.lstsq(X, u, rcond=None)[0]
    r2 = 1 - ((u - X @ b) ** 2).sum() / ((u - u.mean()) ** 2).sum()
    df = max(_np.linalg.matrix_rank(X) - 1, 1)
    return len(u) * r2, float(_st.chi2.sf(len(u) * r2, df))


def _box_tidwell(fit, df, names):
    """Linearity of the log-odds for number predictors: adds x*ln(x) (x shifted to start at 1) and compares the fits."""
    import statsmodels.api as _sm
    X = _np.asarray(fit.model.exog, dtype=float)
    cols = list(fit.model.exog_names)
    extra = []
    for v in names:
        if v in cols:
            x = X[:, cols.index(v)]
            x = x - x.min() + 1 if x.min() <= 0 else x
            extra.append(x * _np.log(x))
    if not extra:
        return None
    big = _sm.Logit(fit.model.endog, _np.column_stack([X] + extra)).fit(disp=0, maxiter=200)
    lr = max(2 * (big.llf - fit.llf), 0.0)
    return lr, float(_st.chi2.sf(lr, len(extra))), len(extra)


def _brant(X, y):
    """Brant's Wald test of proportional odds: one binary logit per cut-point (y > j), slopes compared jointly."""
    import statsmodels.api as _sm
    X = _np.asarray(X, dtype=float)
    y = _np.asarray(y).astype(int)
    levels = _np.unique(y)
    J, (n, K) = len(levels), X.shape
    if J < 3 or K < 1:
        return None
    Xc = _np.column_stack([_np.ones(n), X])
    betas, pis = [], []
    for lv in levels[:-1]:
        b = _sm.Logit((y > lv).astype(float), Xc).fit(disp=0, maxiter=200).params
        betas.append(_np.asarray(b)[1:])
        pis.append(1 / (1 + _np.exp(-(Xc @ _np.asarray(b)))))
    inv = [_np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None])) for p in pis]
    m = J - 1
    V = _np.zeros((m * K, m * K))
    for j in range(m):
        for l in range(j, m):
            w = pis[l] - pis[j] * pis[l]
            C = (inv[j] @ (Xc.T @ (Xc * w[:, None])) @ inv[l])[1:, 1:]
            V[j * K:(j + 1) * K, l * K:(l + 1) * K] = C
            V[l * K:(l + 1) * K, j * K:(j + 1) * K] = C.T
    D = _np.zeros(((m - 1) * K, m * K))
    for i in range(m - 1):
        D[i * K:(i + 1) * K, :K] = _np.eye(K)
        D[i * K:(i + 1) * K, (i + 1) * K:(i + 2) * K] = -_np.eye(K)
    d = D @ _np.concatenate(betas)
    chi = float(d @ _np.linalg.solve(D @ V @ D.T, d))
    dfree = (m - 1) * K
    return chi, float(_st.chi2.sf(chi, dfree)), dfree


def _checks(key, model, data, outcome, predictors, controls, moderator, mediator, cluster, second, res):
    from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
    rows = []
    fit = res.get("fit")
    df = _clean(data, [outcome] + list(predictors) + list(controls) + [moderator, mediator, cluster, second])
    if model == "ols" and fit is not None:
        try:
            r = linear_reset(fit, power=3, use_f=True)
            rows.append(_row("Linearity (RESET)", r.fvalue, r.pvalue, ok=r.pvalue >= 0.05, aid="linearity",
                             advice="the relationship may be curved: consider a squared term or a transformation"))
        except Exception:
            pass
        lm_stat, lm_p, _, _ = het_breuschpagan(fit.resid, fit.model.exog)
        rows.append(_row("Equal variance of residuals (Breusch-Pagan)", lm_stat, lm_p, ok=lm_p >= 0.05, aid="equal_variance",
                         advice="unequal variance: trust the robust (HC3) standard errors in the robustness checks"))
        rows.append(_normality(fit.resid, "residuals"))
        rows += _vif_rows(fit)
        cooks = fit.get_influence().cooks_distance[0]
        n_inf = int((cooks > 4 / len(cooks)).sum())
        rows.append(_row(f"Influential cases (largest Cook's distance; {n_inf} above 4/n)", float(_np.max(cooks)), None,
                         ok=_np.max(cooks) < 1, aid="influence",
                         advice="a few cases drive the result: see the check without extreme values"))
    elif model in ("logit", "poisson", "negbin", "ordinal") and fit is not None:
        if model == "logit":
            nums = [v for v in list(predictors) + list(controls) if v in df and _numeric(df[v]) and df[v].nunique() > 2]
            try:
                bt = _box_tidwell(fit, df, nums)
                if bt:
                    rows.append(_row(f"Linearity of the log-odds (Box-Tidwell, {bt[2]} number predictor(s))", bt[0], bt[1],
                                     ok=bt[1] >= 0.05, aid="logit_linearity",
                                     advice="a number predictor's effect on the log-odds is curved: consider a squared term"))
            except Exception:
                pass
        rows += _vif_rows(fit)
        if model == "poisson":
            ratio = float(fit.pearson_chi2 / fit.df_resid)
            rows.append(_row("Overdispersion (Pearson chi2 / df)", ratio, None, ok=ratio < 1.5, aid="dispersion",
                             advice="variance well above the mean: use negative binomial regression instead"))
        if model == "logit":
            y = _np.asarray(fit.model.endog, dtype=float)
            big = float(_np.max(_np.abs(fit.params)))
            rows.append(_row("Separation (largest coefficient)", big, None, ok=big < 10, aid="separation",
                             advice="a predictor (almost) perfectly predicts the outcome: estimates are unreliable"))
            rare, k = int(min(y.sum(), len(y) - y.sum())), max(len(fit.params) - 1, 1)
            rows.append(_row(f"Cases of the rarer outcome per coefficient ({rare} for {k})", rare / k, None, ok=rare / k >= 10,
                             aid="events", advice="too few cases of the rarer outcome for the number of predictors"))
            pr = fit.predict()
            g = _pd.qcut(pr, 10, duplicates="drop")
            t = _pd.DataFrame({"y": y, "p": pr, "g": g}).groupby("g", observed=True).agg(o=("y", "sum"), e=("p", "sum"), n=("y", "size"))
            hl = float((((t.o - t.e) ** 2) / (t.e * (1 - t.e / t.n))).sum())
            p_hl = float(_st.chi2.sf(hl, max(len(t) - 2, 1)))
            rows.append(_row("Model fit (Hosmer-Lemeshow)", hl, p_hl, ok=p_hl >= 0.05, aid="fit",
                             advice="predicted probabilities do not match the observed rates: check for missing terms"))
        if model == "ordinal":
            try:
                b = _brant(fit.model.exog, fit.model.endog)
                if b:
                    rows.append(_row(f"Proportional odds (Brant test, df = {b[2]})", b[0], b[1], ok=b[1] >= 0.05,
                                     aid="proportional_odds",
                                     advice="a predictor's effect differs between steps of the scale"))
            except Exception:
                pass
    elif model in ("ttest", "mannwhitney", "anova", "kruskal"):
        groups = [g[outcome].values for _, g in df.groupby(predictors[0])]
        if model != "ttest":   # the Welch t-test does not assume equal spread
            lev, p = _st.levene(*groups, center="median")
            rows.append(_row("Equal variance across groups (Levene)", lev, p, ok=p >= 0.05,
                             aid="group_variance" if model == "anova" else "similar_spread",
                             advice="variances differ: the Welch test or the Kruskal-Wallis check is safer"))
        if model in ("ttest", "anova"):
            rows += [_normality(g, f"{outcome} in group {name}", aid="group_normality")
                     for name, g in list(df.groupby(predictors[0])[outcome])[:8]]
        small = min(len(g) for g in groups)
        rows.append(_row(f"Smallest group size: {small}", small, None, ok=small >= 20, aid="group_size",
                         advice="a small group makes the test fragile: interpret with care"))
    elif model == "chisq":
        tab = _pd.crosstab(df[predictors[0]], df[outcome])
        exp = _st.contingency.expected_freq(tab)
        share = float((exp < 5).mean())
        rows.append(_row("Cells with expected counts below 5 (%)", share * 100, None, ok=share <= 0.2, aid="expected_counts",
                         advice="too many small cells: combine categories or use Fisher's exact test"))
    elif model == "correlation":
        x, y = df[predictors[0]].astype(float), df[outcome].astype(float)
        xc = x - x.mean()
        q = _sm_ols(y, _np.column_stack([_np.ones(len(x)), xc, xc ** 2]))
        rows.append(_row("Linearity (squared term in a regression of one on the other)", q.tvalues[2], q.pvalues[2],
                         ok=q.pvalues[2] >= 0.05, aid="linearity",
                         advice="the relationship is curved: the correlation understates or misdescribes it"))
        for v in (predictors[0], outcome):
            sk = float(df[v].skew())
            rows.append(_row(f"Skewness of {v}", sk, None, ok=abs(sk) < 2, aid="no_skew",
                             advice="strongly skewed: the Spearman correlation is safer"))
        cooks = _sm_ols(y, _np.column_stack([_np.ones(len(x)), x])).get_influence().cooks_distance[0]
        rows.append(_row(f"Influential cases (largest Cook's distance; {int((cooks > 4 / len(cooks)).sum())} above 4/n)",
                         float(_np.max(cooks)), None, ok=_np.max(cooks) < 1, aid="influence",
                         advice="a few cases drive the correlation: see the check without extreme values"))
    elif model == "paired_ttest":
        rows.append(_normality(df[second] - df[outcome], "the paired differences", aid="diff_normality"))
    elif model == "mixed" and fit is not None:
        e, f = _np.asarray(fit.resid, dtype=float), _np.asarray(fit.fittedvalues, dtype=float)
        rows.append(_normality(e, "residuals"))
        lm, p = _lm_test(e, _np.column_stack([_np.ones(len(f)), f]))
        rows.append(_row("Equal variance of residuals (Breusch-Pagan on the fitted values)", lm, p, ok=p >= 0.05,
                         aid="equal_variance", advice="unequal variance: interpret the intervals with care"))
        re = [float(_np.asarray(v)[0]) for v in fit.random_effects.values()]
        if len(re) >= 8:
            rows.append(_normality(re, f"the {cluster} group effects", aid="re_normality"))
        icc = float(fit.cov_re.iloc[0, 0] / (fit.cov_re.iloc[0, 0] + fit.scale))
        rows.append(_row(f"Share of variance between {cluster} groups (ICC)", icc, None, ok=True))
    elif model == "process":
        for t, X in (res.get("design") or {}).items():
            if (res.get("fam") or {}).get(t):
                continue   # the yes/no outcome: no errors to check
            yv = _np.asarray(res["yvec"][t], dtype=float)
            e = yv - X @ _np.linalg.lstsq(X, yv, rcond=None)[0]
            lm, p = _lm_test(e, X)
            rows.append(_row(f"Equal variance of errors, {t} regression (Breusch-Pagan)", lm, p, ok=p >= 0.05,
                             aid="eq_equal_variance", advice="unequal variance in this regression: read the HC3 check"))
            rows.append(_normality(e, f"the errors of the {t} regression", aid="eq_normality"))
        b, f = res.get("draws", 0), res.get("failed", 0)
        if b or f:
            rows.append(_row(f"Bootstrap resamples: {b} used, {f} failed", b, None, ok=f <= 0.05 * max(b + f, 1), aid="bootstrap",
                             advice="many resamples failed (small groups or a yes/no outcome that is almost always the same): interpret with care"))
        rows.append(_row(f"Cases used: {res.get('n')}", res.get("n"), None, ok=(res.get("n") or 0) >= 100, aid="sample_size",
                         advice="a small sample makes bootstrap intervals of indirect effects unstable"))
    if not rows:
        rows.append({"assumption": "", "check": "No standard checks for this model", "result": "Not tested", "advice": ""})
    save_table(_pd.DataFrame(rows), f"{key}_checks")


def _sm_ols(y, X):
    import statsmodels.api as _sm
    return _sm.OLS(_np.asarray(y, dtype=float), _np.asarray(X, dtype=float)).fit()


# ---------- descriptive: what happened? ----------

def _is_cat(s):
    return not _numeric(s) or s.nunique() <= 2


def _is_id(data, v):
    """An identifier (student_id, ID, id_customer with a different value in nearly every row): not a variable to summarise."""
    name = str(v).lower()
    named = name == "id" or name.endswith("_id") or name.startswith("id_") or name.endswith(" id")
    s = data[v].dropna()
    return named and len(s) > 0 and s.nunique() >= 0.9 * len(s)


def lasda_describe(item_id, data, variables=(), group_by=None, time_var=None, keep_ids=False):
    """Descriptive statistics for the chosen variables: a 'Table 1' (overall and by group), group means with 95%
    confidence intervals, cross-tabs and a trend over time. Saves tables and figures named <item_id>_*.
    Identifier columns are left out (a mean of IDs means nothing); keep_ids=True keeps them."""
    key = str(item_id).lower()
    variables = [v for v in (variables or data.columns) if v in data.columns and v not in (group_by, time_var)]
    if not keep_ids:
        variables = [v for v in variables if not _is_id(data, v)]
    cols = [None] + (sorted(data[group_by].dropna().unique(), key=str) if group_by else [])
    rows = []
    for v in variables:
        s = data[v]
        if _is_cat(s):
            for lvl in sorted(s.dropna().unique(), key=str):
                row = {"variable": v, "statistic": f"{lvl}: n (%)"}
                for c in cols:
                    sub = s if c is None else s[data[group_by] == c]
                    k, n = int((sub == lvl).sum()), int(sub.notna().sum())
                    row["overall" if c is None else str(c)] = f"{k} ({100 * k / n:.1f}%)" if n else ""
                rows.append(row)
        else:
            row = {"variable": v, "statistic": "mean (SD); median [IQR]"}
            for c in cols:
                sub = (s if c is None else s[data[group_by] == c]).dropna()
                row["overall" if c is None else str(c)] = (f"{sub.mean():.2f} ({sub.std():.2f}); {sub.median():.2f} "
                                                           f"[{sub.quantile(.25):.2f}, {sub.quantile(.75):.2f}]") if len(sub) else ""
            rows.append(row)
    save_table(_pd.DataFrame(rows), f"{key}_table1")
    if group_by:
        out = []
        for v in [v for v in variables if not _is_cat(data[v])]:
            for g, sub in data.groupby(group_by):
                x = sub[v].dropna()
                if len(x) > 1:
                    half = _st.t.ppf(0.975, len(x) - 1) * x.std() / _np.sqrt(len(x))
                    out.append({"variable": v, "group": str(g), "n": len(x), "mean": round(x.mean(), 4),
                                "ci_lower": round(x.mean() - half, 4), "ci_upper": round(x.mean() + half, 4)})
        if out:
            t = _pd.DataFrame(out)
            save_table(t, f"{key}_by_group")
            for v in t.variable.unique()[:3]:
                d = t[t.variable == v]
                fig, ax = plt.subplots(figsize=(6, 3.6))
                ax.bar(d.group, d["mean"], yerr=[d["mean"] - d.ci_lower, d.ci_upper - d["mean"]], color="#2346c4", capsize=4)
                ax.set_title(f"{v} by {group_by} (mean, 95% CI)")
                save_figure(fig, f"{key}_by_group_{v}")
        for v in [v for v in variables if _is_cat(data[v])][:4]:
            ct = (_pd.crosstab(data[group_by], data[v], normalize="index") * 100).round(1)
            save_table(ct.reset_index(), f"{key}_crosstab_{v}")
    if time_var:
        tcol = data[time_var]
        period = (_pd.to_datetime(tcol, errors="coerce").dt.to_period("M").astype(str)
                  if not _numeric(tcol) else tcol)
        nums = [v for v in variables if not _is_cat(data[v])][:4]
        if nums:
            tr = data.assign(_period=period).groupby("_period")[nums].mean().round(4).reset_index().rename(columns={"_period": time_var})
            save_table(tr, f"{key}_trend")
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            for v in nums:
                ax.plot(tr[time_var].astype(str), tr[v], marker="o", label=v)
            ax.legend(); ax.set_title(f"Trend over {time_var}"); ax.tick_params(axis="x", rotation=45)
            save_figure(fig, f"{key}_trend")


# ---------- explore patterns (no hypothesis) ----------

def _bh(p):
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = _np.asarray(p, float)
    order = _np.argsort(p)
    ranked = p[order] * len(p) / (_np.arange(len(p)) + 1)
    adj = _np.minimum.accumulate(ranked[::-1])[::-1]
    out = _np.empty_like(adj)
    out[order] = _np.minimum(adj, 1)
    return out


def _assoc(df, a, b):
    """Strength (0-1, or signed for two numeric variables) and p-value of the association between two variables."""
    na, nb = not _is_cat(df[a]), not _is_cat(df[b])
    d = df[[a, b]].dropna()
    if len(d) < 10:
        return None
    if na and nb:
        r, p = _st.spearmanr(d[a], d[b])
        return "Spearman rho", float(r), float(p)
    if na or nb:
        num, cat = (a, b) if na else (b, a)
        groups = [g[num].values for _, g in d.groupby(cat) if len(g) > 1]
        if len(groups) < 2:
            return None
        h, p = _st.kruskal(*groups)
        return "epsilon squared", float(h / (len(d) - 1)), float(p)
    tab = _pd.crosstab(d[a], d[b])
    if min(tab.shape) < 2:
        return None
    chi2, p, _, _ = _st.chi2_contingency(tab)
    return "Cramer's V", float(_np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))), float(p)


def _kmeans(X, k, rng, iters=100):
    c = [X[rng.integers(len(X))]]
    for _ in range(1, k):   # k-means++ starting centres
        d2 = _np.min(((X[:, None, :] - _np.array(c)[None]) ** 2).sum(-1), axis=1)
        c.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    c = _np.array(c)
    for _ in range(iters):
        lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = _np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if _np.allclose(new, c):
            break
        c = new
    return lab, c


def _silhouette(X, lab):
    D = _np.sqrt(((X[:, None, :] - X[None]) ** 2).sum(-1))
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0)
    return float(_np.mean(s))


def lasda_explore(item_id, kind, data, variables=(), outcome=None):
    """Exploratory pattern-finding without a hypothesis. kind: associations | segments | anomalies | drivers.
    Patterns are found in one random half of the data and re-checked in the other half; p-values are corrected for
    testing many pairs (false discovery rate). Everything here is exploratory: confirm it with new data."""
    key = str(item_id).lower()
    rng = _np.random.default_rng(globals().get("SEED", 42))
    variables = [v for v in (variables or data.columns) if v in data.columns and not str(v).endswith("_outlier")
                 and not ((str(v) == "id" or str(v).endswith("_id")) and data[v].nunique() >= 0.9 * len(data))]
    if kind == "associations":
        half = rng.random(len(data)) < 0.5
        A, B = data[half], data[~half]
        rows = []
        for i, a in enumerate(variables):
            for b in variables[i + 1:]:
                ra, rb = _assoc(A, a, b), _assoc(B, a, b)
                if ra and rb:
                    rows.append({"variable_1": a, "variable_2": b, "measure": ra[0], "strength_discovery": round(ra[1], 4),
                                 "p_discovery": ra[2], "strength_confirmation": round(rb[1], 4), "p_confirmation": rb[2]})
        t = _pd.DataFrame(rows)
        if len(t):
            t["p_discovery_fdr"] = _bh(t.p_discovery)
            t["confirmed"] = (t.p_discovery_fdr < 0.05) & (t.p_confirmation < 0.05) & (_np.sign(t.strength_discovery) == _np.sign(t.strength_confirmation))
            t = t.reindex(t.strength_discovery.abs().sort_values(ascending=False).index)
        save_table(t.head(25), f"{key}_associations")
    elif kind == "segments":
        nums = [v for v in variables if not _is_cat(data[v])]
        d = data[nums].dropna()
        X = ((d - d.mean()) / d.std(ddof=0)).values
        sample = X if len(X) <= 2000 else X[rng.choice(len(X), 2000, replace=False)]
        scores = {}
        for k in range(2, 7):
            lab, _ = _kmeans(sample, k, rng)
            if len(set(lab)) == k:
                scores[k] = _silhouette(sample, lab)
        best = max(scores, key=scores.get)
        lab, centres = _kmeans(X, best, rng)
        prof = d.assign(segment=lab + 1).groupby("segment")[nums].mean().round(3)
        prof.insert(0, "n", _pd.Series(lab + 1).value_counts().sort_index().values)
        save_table(prof.reset_index(), f"{key}_segments")
        save_table(_pd.DataFrame({"k": list(scores), "silhouette": [round(v, 4) for v in scores.values()]}), f"{key}_segment_choice")
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        z = (prof[nums] - d[nums].mean()) / d[nums].std()
        im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(len(nums)), nums, rotation=45, ha="right"); ax.set_yticks(range(best), [f"segment {i + 1}" for i in range(best)])
        ax.set_title(f"{best} segments: how each differs from the average (SD units)"); fig.colorbar(im)
        save_figure(fig, f"{key}_segments")
    elif kind == "anomalies":
        nums = [v for v in variables if not _is_cat(data[v])]
        d = data[nums]
        med, mad = d.median(), (d - d.median()).abs().median() * 1.4826
        z = ((d - med) / mad.replace(0, _np.nan)).abs()
        flag = z > 3.5
        save_table(_pd.DataFrame({"variable": nums, "n_unusual": [int(flag[v].sum()) for v in nums],
                                  "pct_unusual": [round(100 * flag[v].mean(), 2) for v in nums]}), f"{key}_anomalies")
        top = data.assign(_n_unusual=flag.sum(1), _max_robust_z=z.max(1).round(2)).sort_values("_max_robust_z", ascending=False)
        save_table(top[top._n_unusual > 0].head(15), f"{key}_unusual_rows")
    elif kind == "drivers":
        preds = [v for v in variables if v != outcome][:8]
        d = data[[outcome] + preds].dropna()
        X = _pd.get_dummies(d[preds], drop_first=True).astype(float)
        groups = {p: [c for c in X.columns if c == p or c.startswith(p + "_")] for p in preds}
        if not _numeric(d[outcome]) or d[outcome].nunique() == 2:   # a yes/no outcome: its 0/1 version
            y = _as_binary(d[outcome])[0].values
        else:
            y = d[outcome].astype(float).values

        def r2(cols):
            if not cols:
                return 0.0
            M = _np.column_stack([_np.ones(len(X))] + [X[c].values for c in cols])
            beta = _np.linalg.lstsq(M, y, rcond=None)[0]
            return 1 - ((y - M @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        from itertools import combinations
        from math import factorial
        P, share = list(groups), {}
        for p in P:   # Shapley decomposition of R squared: each predictor's average added R squared over all orders
            others, total = [q for q in P if q != p], 0.0
            for k in range(len(others) + 1):
                w = factorial(k) * factorial(len(P) - k - 1) / factorial(len(P))
                for S in combinations(others, k):
                    base = sum((groups[q] for q in S), [])
                    total += w * (r2(base + groups[p]) - r2(base))
            share[p] = total
        full = r2(sum(groups.values(), []))
        t = _pd.DataFrame({"driver": list(share), "share_of_r2": [round(v, 4) for v in share.values()],
                           "percent_of_explained": [round(100 * v / full, 1) if full else None for v in share.values()]})
        t = t.sort_values("share_of_r2", ascending=False)
        save_table(t, f"{key}_drivers")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(t.driver[::-1], t.percent_of_explained[::-1], color="#2346c4")
        ax.set_xlabel("% of explained variance (Shapley)"); ax.set_title(f"What drives {outcome} (R2 = {full:.2f})")
        save_figure(fig, f"{key}_drivers")
    else:
        raise ValueError(f"Unknown exploration {kind}: associations, segments, anomalies or drivers")


# ---------- predictive (held-out test set, baseline, leakage checks) ----------

def _predict_task(y):
    if _numeric(y) and y.nunique() > 2:
        return "regression"
    return "binary" if y.nunique() == 2 else "multiclass"


def _predict_models(task, seed):
    """Candidate models, simplest first (the one-standard-error rule prefers the earlier ones)."""
    from sklearn import dummy, ensemble, linear_model
    from sklearn.model_selection import GridSearchCV
    if task == "regression":
        return [("Baseline (training mean)", dummy.DummyRegressor(strategy="mean")),
                ("Ridge regression", linear_model.RidgeCV(alphas=_np.logspace(-3, 3, 13))),
                ("Lasso regression", linear_model.LassoCV(cv=5, random_state=seed, max_iter=5000)),
                ("Random forest", ensemble.RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1)),
                ("Gradient boosting", ensemble.HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=seed))]
    logit = linear_model.LogisticRegression(max_iter=3000)
    # scikit-learn renamed C (inverse strength) to alpha (strength) in 1.10: tune whichever this version has
    grid = {"alpha": list(_np.logspace(-3, 3, 7))} if "alpha" in logit.get_params() else {"C": list(1 / _np.logspace(-3, 3, 7))}
    return [("Baseline (most common class)", dummy.DummyClassifier(strategy="prior")),
            ("Logistic regression (ridge)", GridSearchCV(logit, grid, cv=5, scoring="neg_log_loss")),
            ("Random forest", ensemble.RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1)),
            ("Gradient boosting", ensemble.HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed))]


def _predict_score(task, y, pred, proba, classes):
    from sklearn import metrics as m
    if task == "regression":
        rmse = float(_np.sqrt(m.mean_squared_error(y, pred)))
        return {"RMSE": rmse, "MAE": float(m.mean_absolute_error(y, pred)), "R2": float(m.r2_score(y, pred))}
    out = {"accuracy": float(m.accuracy_score(y, pred)), "balanced_accuracy": float(m.balanced_accuracy_score(y, pred))}
    if len(set(y)) < 2:
        return out
    if task == "binary":
        p1 = proba[:, 1]
        out.update({"AUC": float(m.roc_auc_score(y == classes[1], p1)), "Brier": float(m.brier_score_loss(y == classes[1], p1))})
    else:
        out["AUC"] = float(m.roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))
    return out


def lasda_predict(item_id, data, outcome, predictors=(), time_var=None, test_share=0.2, folds=5):
    """Predict an outcome from predictors and say honestly how well it works on cases the model has not seen.

    - A test set (test_share of the cases) is set aside before anything is fitted: at random (stratified for a
      categorical outcome) or, with time_var, the latest cases, so the model never sees the future.
    - Candidate models (baseline, regularised linear/logistic, random forest, gradient boosting) are compared by
      k-fold cross-validation on the training set only; imputation, scaling and dummy coding happen inside each
      fold. The simplest model within one standard error of the best is chosen.
    - The chosen model is scored once on the test set next to the baseline that ignores every predictor, with
      bootstrap 95% confidence intervals.
    - Leakage checks: a predictor that alone predicts almost perfectly, ID-like predictors, predictor names that
      contain the outcome name, rows that appear in both training and test sets, a test score far above the
      cross-validated score, and overfitting (training far better than test).
    - Permutation importance on the test set and partial dependence for the top numeric predictors.
    Saves tables <id>_models, <id>_test, <id>_importance, <id>_checks and figures <id>_importance, <id>_dependence,
    <id>_fit. Predictions describe association in this data, not what would happen if a predictor were changed."""
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    key = str(item_id).lower()
    seed = int(globals().get("SEED", 42))
    rng = _np.random.default_rng(seed)
    predictors = [p for p in dict.fromkeys(predictors or [c for c in data.columns if c != outcome])
                  if p in data.columns and p not in (outcome, time_var) and not str(p).endswith("_outlier")]
    if outcome not in data.columns:
        raise KeyError(f"Not in the data: {outcome}")
    if not predictors:
        raise ValueError("No predictors to use.")
    d = data[[outcome] + predictors + ([time_var] if time_var else [])].dropna(subset=[outcome]).copy()
    d = d[[c for c in d.columns if d[c].notna().any()]]
    predictors = [p for p in predictors if p in d.columns]
    if d[outcome].nunique() < 2:
        raise ValueError(f"{outcome} has only one value in the prepared data: there is nothing to predict. "
                         "Check the data preparation (a recode may have gone wrong).")
    task = _predict_task(d[outcome])
    y = d[outcome].astype(float) if task == "regression" else d[outcome].astype(str)
    classes = sorted(y.unique()) if task != "regression" else None
    if task != "regression" and min(y.value_counts()) < 10:
        raise ValueError(f"{outcome}: every category needs at least 10 cases to predict it; merge rare categories.")

    # 1. Set the test cases aside
    if time_var:
        t = _pd.to_datetime(d[time_var], errors="coerce") if not _numeric(d[time_var]) else d[time_var]
        order = _np.argsort(t.values, kind="stable")
        cut = int(round(len(d) * (1 - test_share)))
        tr_idx, te_idx = order[:cut], order[cut:]
        cv = TimeSeriesSplit(n_splits=folds)
        split_text = f"latest {100 * test_share:.0f}% of cases by {time_var} (training on earlier cases only)"
    else:
        idx = rng.permutation(len(d))
        if task != "regression":   # stratified: each class keeps its share in the test set
            te_idx = _np.concatenate([idx[y.values[idx] == c][:max(1, int(round((y.values == c).sum() * test_share)))] for c in classes])
            tr_idx = _np.setdiff1d(idx, te_idx)
        else:
            n_te = int(round(len(d) * test_share))
            te_idx, tr_idx = idx[:n_te], idx[n_te:]
        cv = (StratifiedKFold if task != "regression" else KFold)(n_splits=folds, shuffle=True, random_state=seed)
        split_text = f"random {100 * test_share:.0f}% of cases" + (" (stratified by outcome)" if task != "regression" else "")
    X = d[predictors]
    Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    if time_var:   # cross-validation folds must also respect time order
        Xtr, ytr = Xtr.reset_index(drop=True), ytr.reset_index(drop=True)

    nums = [p for p in predictors if _numeric(X[p])]
    cats = [p for p in predictors if p not in nums]
    prep = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                              ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                    OneHotEncoder(handle_unknown="ignore", min_frequency=5)), cats)],
                             sparse_threshold=0)   # dense: gradient boosting does not take sparse input

    # 2. Compare models by cross-validation on the training cases only
    scoring = {"regression": "neg_root_mean_squared_error", "binary": "roc_auc", "multiclass": "roc_auc_ovr"}[task]
    metric = {"regression": "RMSE", "binary": "AUC", "multiclass": "AUC"}[task]
    sign = -1 if task == "regression" else 1
    rows, fitted = [], {}
    for name, est in _predict_models(task, seed):
        pipe = Pipeline([("prep", clone(prep)), ("model", est)])
        s = sign * cross_val_score(pipe, Xtr, ytr, cv=cv, scoring=scoring)
        rows.append({"model": name, f"cv_{metric}_mean": round(float(s.mean()), 4),
                     f"cv_{metric}_se": round(float(s.std(ddof=1) / _np.sqrt(len(s))), 4), "chosen": False})
        fitted[name] = pipe
    tab = _pd.DataFrame(rows)
    better = (lambda a, b: a < b) if task == "regression" else (lambda a, b: a > b)
    cand = tab.iloc[1:]
    best = cand.loc[cand[f"cv_{metric}_mean"].idxmin() if task == "regression" else cand[f"cv_{metric}_mean"].idxmax()]
    limit = best[f"cv_{metric}_mean"] - sign * best[f"cv_{metric}_se"]
    chosen = next(r["model"] for _, r in cand.iterrows() if not better(limit, r[f"cv_{metric}_mean"]))
    tab.loc[tab.model == chosen, "chosen"] = True
    save_table(tab, f"{key}_models")

    # 3. Score the chosen model and the baseline once on the test cases
    def fit_score(name, Xa, ya, Xb, yb):
        pipe = fitted[name].fit(Xa, ya)
        pred = pipe.predict(Xb)
        proba = pipe.predict_proba(Xb) if task != "regression" else None
        return pipe, pred, proba
    base_name = tab.model.iloc[0]
    model, pred, proba = fit_score(chosen, Xtr, ytr, Xte, yte)
    _, bpred, bproba = fit_score(base_name, Xtr, ytr, Xte, yte)
    yv = yte.values
    sc, bsc = _predict_score(task, yv, pred, proba, classes), _predict_score(task, yv, bpred, bproba, classes)
    trn = _predict_score(task, ytr.values, model.predict(Xtr), model.predict_proba(Xtr) if task != "regression" else None, classes)
    boots = {k: [] for k in sc}
    diff = []
    for _ in range(1000):
        b = rng.integers(0, len(yv), len(yv))
        if task != "regression" and len(set(yv[b])) < len(classes):
            continue
        s1 = _predict_score(task, yv[b], pred[b], None if proba is None else proba[b], classes)
        s0 = _predict_score(task, yv[b], bpred[b], None if bproba is None else bproba[b], classes)
        for k in sc:
            boots[k].append(s1[k])
        diff.append(s1[metric] - s0[metric])
    test_rows = []
    for k in sc:
        lo, hi = _np.percentile(boots[k], [2.5, 97.5])
        test_rows.append({"metric": k, "chosen_model": round(sc[k], 4), "ci_lower": round(float(lo), 4), "ci_upper": round(float(hi), 4),
                          "baseline": round(bsc[k], 4) if k in bsc else None, "training_cases": round(trn[k], 4)})
    lo, hi = _np.percentile(diff, [2.5, 97.5])
    test_rows.append({"metric": f"{metric} gain over baseline", "chosen_model": round(sc[metric] - bsc[metric], 4),
                      "ci_lower": round(float(lo), 4), "ci_upper": round(float(hi), 4), "baseline": None, "training_cases": None})
    test = _pd.DataFrame(test_rows)
    test.insert(0, "model", chosen)
    test["n_train"], test["n_test"], test["test_set"] = len(ytr), len(yte), split_text
    save_table(test, f"{key}_test")

    # 4. Leakage and overfitting checks
    checks = []
    names_hit = [p for p in predictors if str(outcome).lower() in str(p).lower()]
    checks.append(_row("Predictor names that contain the outcome name", len(names_hit), None, not names_hit,
                       f"{', '.join(names_hit)}: make sure these are not the outcome itself or computed from it."))
    def id_like(p):
        s, nm = X[p].dropna(), str(p).lower()
        if nm == "id" or nm.endswith("_id") or nm.startswith("id_"):
            return True
        if s.nunique() < 0.95 * len(s) or not len(s):
            return False
        if not _numeric(s):
            return True
        return s.dtype.kind in "iu" and s.max() - s.min() + 1 == s.nunique()   # a running number
    ids = [p for p in predictors if id_like(p)]
    checks.append(_row("ID-like predictors (a different value for almost every case)", len(ids), None, not ids,
                       f"{', '.join(ids)}: identifiers do not generalise; remove them from the predictors."))
    solo = []
    for p in predictors:
        dd = d[[p]].join(y.rename("_y")).dropna()
        if len(dd) < 20:
            continue
        if task == "regression" and _numeric(dd[p]):
            r = abs(_np.corrcoef(dd[p], dd["_y"])[0, 1])
        else:
            grp = dd.groupby(p if not _numeric(dd[p]) or dd[p].nunique() <= 20 else _pd.qcut(dd[p], 20, duplicates="drop"), observed=True)["_y"]
            r = (grp.agg(lambda s: s.value_counts(normalize=True).iloc[0]).mul(grp.size()).sum() / len(dd)) if task != "regression" else \
                _np.sqrt(max(0.0, 1 - (dd["_y"] - grp.transform("mean")).var() / dd["_y"].var()))
            if task != "regression":   # share of cases a single-variable lookup gets right, above the majority share
                maj = dd["_y"].value_counts(normalize=True).iloc[0]
                r = (r - maj) / (1 - maj) if maj < 1 else 0
        if r > (0.95 if task == "regression" else 0.9):
            solo.append(p)
    checks.append(_row("A single predictor predicts the outcome almost perfectly", len(solo), None, not solo,
                       f"{', '.join(solo)}: this is usually leakage (the predictor is measured after, or is part of, the outcome)."))
    if not time_var:
        key_cols = predictors + [outcome]
        tr_set = set(map(tuple, d.iloc[tr_idx][key_cols].astype(str).values))
        dup = sum(tuple(r) in tr_set for r in d.iloc[te_idx][key_cols].astype(str).values)
        checks.append(_row("Test cases that also appear in the training cases", dup, None, dup <= 0.01 * len(te_idx),
                           "Duplicate rows inflate the test score; remove duplicates in data preparation."))
    cv_best = float(tab.loc[tab.model == chosen, f"cv_{metric}_mean"].iloc[0])
    cv_se = float(tab.loc[tab.model == chosen, f"cv_{metric}_se"].iloc[0])
    tol = 3 * cv_se + 0.02 * abs(cv_best) + 0.02 * abs(bsc[metric])   # noise in the CV score, on the outcome's scale
    surprising = better(sc[metric], cv_best) and abs(sc[metric] - cv_best) > tol
    checks.append(_row(f"Test {metric} far better than cross-validated {metric}", sc[metric] - cv_best, None, not surprising,
                       "A lucky or leaky test set: check how the test cases were chosen and for duplicates."))
    worse = better(cv_best, sc[metric]) and abs(sc[metric] - cv_best) > tol + 0.03 * abs(cv_best)
    checks.append(_row(f"Test {metric} far worse than cross-validated {metric}", sc[metric] - cv_best, None, not worse,
                       "The test cases differ from the training cases" + (" (the pattern changed over time)" if time_var else "")
                       + "; the test score is the honest one."))

    # 5. What the model relies on: permutation importance on the test cases
    pi = permutation_importance(model, Xte, yte, scoring=scoring, n_repeats=10, random_state=seed)
    imp = _pd.DataFrame({"predictor": predictors, "importance": _np.round(pi.importances_mean, 4),
                         "sd": _np.round(pi.importances_std, 4)}).sort_values("importance", ascending=False)
    save_table(imp, f"{key}_importance")
    pos = imp.importance.clip(lower=0)
    near_perfect = sc[metric] >= 0.97 if task != "regression" else sc["R2"] >= 0.95
    dominant = [imp.predictor.iloc[0]] if near_perfect and pos.sum() > 0 and pos.iloc[0] >= 0.8 * pos.sum() else []
    checks.append(_row("A near-perfect test score that rests on one predictor", pos.iloc[0] / pos.sum() if pos.sum() > 0 else 0,
                       None, not dominant, f"{', '.join(dominant)}: real outcomes are rarely this predictable from one "
                       "variable; check that it is measured before the outcome and is not a consequence of it."))
    solo = list(dict.fromkeys(solo + dominant))
    beats = diff and _np.percentile(diff, 2.5 if task != "regression" else 97.5) * sign > 0
    checks.append(_row("The chosen model beats the baseline on the test cases (with no leaking predictor)",
                       sc[metric] - bsc[metric], None, bool(beats) and not solo,
                       f"The score comes from a leaking predictor ({', '.join(solo)}): remove it and run again; this score "
                       "cannot be trusted." if solo else
                       "The predictors add no reliable predictive value over the baseline in this data."))
    save_table(_pd.DataFrame(checks), f"{key}_checks")
    top = imp.head(12)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(top.predictor[::-1], top.importance[::-1], xerr=top.sd[::-1], color="#2346c4")
    ax.set_xlabel(f"drop in test {metric} when the predictor is shuffled" if task != "regression" else "rise in test RMSE when the predictor is shuffled")
    ax.set_title(f"What the {chosen.lower()} relies on")
    save_figure(fig, f"{key}_importance")

    # 6. Partial dependence for the top numeric predictors (average prediction as one predictor varies)
    tops = [p for p in imp.predictor if p in nums][:3]
    if tops:
        fig, axes = plt.subplots(1, len(tops), figsize=(3.2 * len(tops), 3.2), squeeze=False, sharey=True)   # one scale: sizes compare
        sample = Xtr.sample(min(len(Xtr), 500), random_state=seed)
        for ax, p in zip(axes[0], tops):
            grid = _np.unique(_np.quantile(Xtr[p].dropna(), _np.linspace(0.05, 0.95, 15)))
            vals = []
            for g in grid:
                s = sample.copy()
                s[p] = g
                vals.append(model.predict(s).mean() if task == "regression" else model.predict_proba(s)[:, -1].mean())
            ax.plot(grid, vals, color="#2346c4")
            ax.set_xlabel(p)
        axes[0][0].set_ylabel(f"predicted {outcome}" if task == "regression" else f"P({outcome} = {classes[-1]})")
        fig.suptitle("Partial dependence (association in this data, not a causal effect)")
        save_figure(fig, f"{key}_dependence")

    # 7. Fit on the test cases: actual vs predicted, or calibration
    fig, ax = plt.subplots(figsize=(5, 4))
    if task == "regression":
        ax.scatter(yv, pred, s=10, alpha=0.5, color="#2346c4")
        lims = [min(yv.min(), pred.min()), max(yv.max(), pred.max())]
        ax.plot(lims, lims, color="#667085", lw=1)
        ax.set_xlabel(f"actual {outcome}"); ax.set_ylabel("predicted"); ax.set_title("Test cases: actual vs predicted")
    elif task == "binary":
        p1 = proba[:, 1]
        bins = _pd.qcut(p1, 10, duplicates="drop")
        cal = _pd.DataFrame({"p": p1, "y": (yv == classes[1]).astype(float)}).groupby(bins, observed=True).mean()
        ax.plot([0, 1], [0, 1], color="#667085", lw=1)
        ax.plot(cal.p, cal.y, marker="o", color="#2346c4")
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed share"); ax.set_title("Test cases: calibration")
    else:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(yv, pred, labels=classes)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45); ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title("Test cases: confusion matrix")
    save_figure(fig, f"{key}_fit")
    return model


# ---------- forecasting (one series over time) ----------

_FREQ = {"D": ("day", 7), "W": ("week", 52), "M": ("month", 12), "Q": ("quarter", 4), "Y": ("year", 1)}


def _series(data, outcome, time_var, agg, freq):
    """One value per period: the outcome summed (or averaged) per day/week/month/quarter/year, missing periods filled."""
    d = data[[time_var, outcome]].dropna()
    t = d[time_var]
    if _numeric(t) and t.between(1000, 3000).all() and (t == t.round()).all():   # years written as numbers
        t = _pd.to_datetime(t.astype(int).astype(str) + "-01-01")
    else:
        t = _pd.to_datetime(t, errors="coerce")
    d = d.assign(_t=t).dropna(subset=["_t"])
    if not freq:   # the finest period at which (almost) every period has data: daily, weekly, monthly, ...
        for f in "DWMQY":
            per = d._t.dt.to_period(f)
            span = len(_pd.period_range(per.min(), per.max(), freq=f))
            if per.nunique() >= 0.9 * span:
                freq = f
                break
        freq = freq or "Y"
    per = d._t.dt.to_period(freq)
    s = d.groupby(per)[outcome].agg(agg).sort_index()
    full = _pd.period_range(s.index.min(), s.index.max(), freq=freq)
    filled = int(len(full) - len(s))
    s = s.reindex(full).interpolate(limit_direction="both").astype(float)
    return s, freq, filled, int(len(d) > len(s) + filled)


def _fc_methods(m, seasonal):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    def naive(y, h):
        return _np.repeat(y[-1], h), _np.std(_np.diff(y), ddof=1) * _np.sqrt(_np.arange(1, h + 1))

    def snaive(y, h):
        if not seasonal:
            return naive(y, h)
        reps = _np.resize(y[-m:], h)
        e = y[m:] - y[:-m]
        return reps, _np.std(e, ddof=1) * _np.sqrt(_np.floor(_np.arange(h) / m) + 1)

    def ets(y, h):
        fit = ETSModel(_pd.Series(y), error="add", trend="add", damped_trend=True, seasonal="add" if seasonal else None,
                       seasonal_periods=m if seasonal else None).fit(disp=False)
        sf = fit.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=0.05)
        return sf["mean"].values, (sf["pi_upper"].values - sf["mean"].values) / 1.96

    order = {}

    def arima(y, h):
        sorder = (0, 1, 1, m) if seasonal and m <= 12 else (0, 0, 0, 0)   # weekly (52) seasonal ARIMA is too slow
        if "best" not in order:   # the order is chosen once, by AIC on the first series it sees (the training periods)
            aic = {}
            for o in [(p, d, q) for p in (0, 1, 2) for d in (0, 1) for q in (0, 1)]:
                try:
                    aic[o] = SARIMAX(y, order=o, seasonal_order=sorder, trend="c" if o[1] == 0 else "n").fit(disp=False).aic
                except Exception:
                    continue
            order["best"] = min(aic, key=aic.get)
        o = order["best"]
        fc = SARIMAX(y, order=o, seasonal_order=sorder, trend="c" if o[1] == 0 else "n").fit(disp=False).get_forecast(h)
        return _np.asarray(fc.predicted_mean), _np.asarray(fc.se_mean)
    arima.order = order
    out = {"Naive (last value)": naive}
    if seasonal:
        out["Seasonal naive (same period last cycle)"] = snaive
    out.update({"Exponential smoothing (ETS with damped trend)": ets, "ARIMA (order chosen by AIC)": arima})
    return out


def lasda_forecast(item_id, data, outcome, time_var, horizon=None, agg="sum", freq=None, origins=3):
    """Forecast one series and say honestly how good the forecasts are.

    The outcome is summed (agg="sum", e.g. sales) or averaged (agg="mean", e.g. a rate) per period; the period
    (day, week, month, quarter, year) is read from the dates unless freq is given. The last `horizon` periods are held
    out. Naive, seasonal naive, exponential smoothing and ARIMA are compared by rolling-origin evaluation on the
    earlier periods only; the method with the lowest error is scored once on the held-out periods next to the
    seasonal naive baseline (MASE below 1 = better than the baseline), then refitted on all periods to forecast
    `horizon` periods ahead with 80% and 95% prediction intervals. Saves tables <id>_test, <id>_models,
    <id>_forecast, <id>_checks and the figure <id>_forecast."""
    key = str(item_id).lower()
    s, freq, filled, aggregated = _series(data, outcome, time_var, agg, freq)
    unit, m = _FREQ[freq]
    y_all = s.values
    n = len(y_all)
    seasonal = m > 1 and n >= 3 * m
    h = int(horizon or (m if 1 < m <= 12 else 4 if m == 1 else min(m, 13)))
    h = max(1, min(h, n // 4))
    if n < 12:
        raise ValueError(f"{outcome}: {n} {unit}s is too short to forecast honestly (needs at least 12).")
    methods = _fc_methods(m, seasonal)
    train, test = y_all[:-h], y_all[-h:]
    lag = m if seasonal else 1
    scale = _np.mean(_np.abs(train[lag:] - train[:-lag])) or 1.0   # in-sample baseline error: the MASE scale

    # 1. Rolling origin on the training periods: each method forecasts h periods from several earlier starting points
    try:
        methods["ARIMA (order chosen by AIC)"](train, 1)   # fixes the ARIMA order on the training periods only
    except Exception:
        pass
    rows = []
    starts = [len(train) - h * k for k in range(origins, 0, -1) if len(train) - h * k >= max(2 * lag + 2, 8)]
    for name, f in methods.items():
        errs = []
        for st in starts:
            try:
                fc, _ = f(train[:st], h)
                errs.append(_np.mean(_np.abs(train[st:st + h] - fc[:len(train[st:st + h])])))
            except Exception:
                errs.append(_np.nan)
        rows.append({"method": name, "rolling_origin_MAE": round(float(_np.nanmean(errs)), 4) if errs and not _np.all(_np.isnan(errs)) else None,
                     "origins": len(starts), "chosen": False,
                     "detail": f"order {f.order.get('best')}" + (f" with seasonal (0 1 1) every {m}" if seasonal and m <= 12 else "")
                     if hasattr(f, "order") else ""})
    tab = _pd.DataFrame(rows)
    ok = tab.dropna(subset=["rolling_origin_MAE"])
    chosen = ok.loc[ok.rolling_origin_MAE.idxmin(), "method"] if len(ok) else "Naive (last value)"
    tab.loc[tab.method == chosen, "chosen"] = True
    save_table(tab, f"{key}_models")

    # 2. Score the chosen method and the seasonal naive baseline once on the held-out periods
    base_name = "Seasonal naive (same period last cycle)" if seasonal else "Naive (last value)"
    fc, se = methods[chosen](train, h)
    bfc, _ = methods[base_name](train, h)
    def score(f):
        e = test - f
        return {"MAE": float(_np.mean(_np.abs(e))), "RMSE": float(_np.sqrt(_np.mean(e ** 2))), "MASE": float(_np.mean(_np.abs(e)) / scale)}
    sc, bsc = score(fc), score(bfc)
    cover = float(_np.mean(_np.abs(test - fc) <= 1.96 * se)) if _np.all(_np.isfinite(se)) else None
    test_rows = [{"metric": k, "chosen_method": round(sc[k], 4), "baseline": round(bsc[k], 4)} for k in sc]
    test_rows.append({"metric": "95% interval coverage of held-out periods", "chosen_method": None if cover is None else round(cover, 4), "baseline": None})
    tt = _pd.DataFrame(test_rows)
    tt.insert(0, "method", chosen)
    tt["baseline_method"], tt["held_out"] = base_name, f"last {h} {unit}s ({s.index[-h]} to {s.index[-1]})"
    save_table(tt, f"{key}_test")

    # 3. Refit on all periods and forecast ahead
    fut, fse = methods[chosen](y_all, h)
    idx = _pd.period_range(s.index[-1] + 1, periods=h, freq=freq)
    fdf = _pd.DataFrame({unit: idx.astype(str), "forecast": _np.round(fut, 4),
                         "lower_80": _np.round(fut - 1.2816 * fse, 4), "upper_80": _np.round(fut + 1.2816 * fse, 4),
                         "lower_95": _np.round(fut - 1.96 * fse, 4), "upper_95": _np.round(fut + 1.96 * fse, 4)})
    save_table(fdf, f"{key}_forecast")

    # 4. Checks
    checks = [
        _row("Length of the series", n, None, n >= max(24, 2 * m + h) if m > 1 else n >= 15,
             f"Only {n} {unit}s: forecasts and their intervals are unreliable; seasonality needs at least 2-3 full cycles."),
        _row("Missing periods filled by interpolation", filled, None, filled <= 0.05 * n,
             f"{filled} of {n} {unit}s had no data and were interpolated; check whether they are true zeros or gaps."),
        _row("The chosen method beats the baseline on the held-out periods", sc["MAE"] - bsc["MAE"], None,
             sc["MAE"] < bsc["MAE"],
             "No method beat the simple baseline in the rolling-origin comparison, so the baseline forecast is shown: the "
             "series has no pattern beyond its last values." if chosen == base_name else
             "The simple baseline forecasts as well on the held-out periods: treat these forecasts with caution."),
        _row("Held-out periods inside the 95% intervals", cover, None, cover is None or cover >= 0.7,
             "Fewer held-out values fell inside the intervals than expected: the intervals are too narrow."),
    ]
    save_table(_pd.DataFrame(checks), f"{key}_checks")

    # 5. Figure: history, held-out periods with the test forecast, and the forecast ahead with its intervals
    x = _np.arange(n)
    xf = _np.arange(n, n + h)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(x, y_all, color="#344054", lw=1.2, label=f"{outcome} ({agg} per {unit})")
    ax.plot(x[-h:], fc, color="#b54708", lw=1.2, ls="--", label="held-out test forecast")
    ax.fill_between(xf, fut - 1.96 * fse, fut + 1.96 * fse, color="#2346c4", alpha=0.15, label="95% interval")
    ax.fill_between(xf, fut - 1.2816 * fse, fut + 1.2816 * fse, color="#2346c4", alpha=0.25, label="80% interval")
    ax.plot(xf, fut, color="#2346c4", lw=1.6, label=f"forecast ({chosen.split(' (')[0]})")
    ticks = _np.linspace(0, n + h - 1, 6).astype(int)
    labels = list(s.index.astype(str)) + list(idx.astype(str))
    ax.set_xticks(ticks, [labels[i] for i in ticks], rotation=30)
    ax.legend(fontsize=7); ax.set_title(f"{outcome}: forecast for the next {h} {unit}s")
    save_figure(fig, f"{key}_forecast")
    return fdf


# ---------- Prescriptive: what-if scenarios and budget allocation from a fitted model ----------

def _change(spec):
    """'+10%' or '-10%' (relative), '+5' or '-5' (add), '=5' (set)."""
    s = str(spec).strip().replace(" ", "")
    if s.startswith("="):
        return "set", float(s[1:])
    if s.endswith("%"):
        return "pct", float(s[:-1])
    return "add", float(s)


def _apply_changes(d, changes):
    out = d.copy()
    for lever, spec in changes.items():
        op, v = _change(spec)
        x = out[lever].astype(float)
        out[lever] = x * (1 + v / 100) if op == "pct" else x + v if op == "add" else _pd.Series(v, index=x.index, dtype=float)
    return out


def _presc_fit(d, outcome, levers, controls, binary, curved=False):
    terms = [f"I({l} ** 2) + {l}" if curved else l for l in levers] + [_term(d, c) for c in controls]
    f = f"{outcome} ~ " + " + ".join(terms)
    return (_smf.logit(f, d).fit(disp=0) if binary else _smf.ols(f, d).fit())


def _greedy(fit, d, levers, costs, bounds, budget, goal, steps=20):
    """Spend the budget step by step on the lever change that improves the predicted outcome most per unit of cost."""
    sign = 1 if goal == "max" else -1
    alloc = {l: max(0.0, bounds[l][0]) for l in levers}
    spent = sum(costs[l] * alloc[l] for l in levers)
    cur = float(fit.predict(_apply_changes(d, {l: alloc[l] for l in levers})).mean())
    step = {l: (bounds[l][1] - max(0.0, bounds[l][0])) / steps for l in levers}
    for _ in range(steps * len(levers)):
        best, best_ratio, best_val = None, 0.0, None
        for l in levers:
            if step[l] <= 0 or alloc[l] + step[l] > bounds[l][1] + 1e-12 or spent + costs[l] * step[l] > budget + 1e-9:
                continue
            trial = {**alloc, l: alloc[l] + step[l]}
            val = float(fit.predict(_apply_changes(d, trial)).mean())
            gain = sign * (val - cur)
            ratio = gain / (costs[l] * step[l]) if costs[l] > 0 else (_np.inf if gain > 0 else 0)
            if gain > 1e-12 and ratio > best_ratio:
                best, best_ratio, best_val = l, ratio, val
        if best is None:
            break
        alloc[best] += step[best]
        spent += costs[best] * step[best]
        cur = best_val
    return alloc, spent, cur


def lasda_prescribe(item_id, data, outcome, levers, controls=(), scenarios=None, costs=None, bounds=None, budget=None,
                    goal="max", assumption_accepted=False, n_boot=300):
    """What would happen if we changed what we can change? Fits a regression of the outcome on the levers (numbers the
    organisation can change) and the controls (other causes of the outcome), then:
    - scenarios {name: {lever: '+10%' | '-5' | '=3'}}: the average predicted outcome for every case with the levers
      changed, minus the status quo, with bootstrap 95% CIs (refitting the model each time);
    - budget with costs {lever: cost per unit} and bounds {lever: [min change, max change]}: spends the budget step by
      step on the lever change that improves the predicted outcome most per unit of cost (goal 'max' or 'min').
    Checks: the causal assumption the researcher accepted, controls given, each lever's effect clear of zero,
    scenarios within the observed range, the same answer with curved effects, and how often the bootstrap picks the
    same allocation. These are causal statements only if the assumption holds. Saves tables <id>_model,
    <id>_scenarios, <id>_optimum, <id>_checks and figures <id>_scenarios, <id>_optimum."""
    key = str(item_id).lower()
    seed = int(globals().get("SEED", 42))
    alpha = float(globals().get("ALPHA", 0.05))
    rng = _np.random.default_rng(seed)
    levers = [l for l in dict.fromkeys(levers or []) if l]
    controls = [c for c in dict.fromkeys(controls or []) if c and c not in levers and c != outcome]
    if not levers:
        raise ValueError("Name at least one lever: a variable the organisation can change.")
    d = _clean(data, [outcome] + levers + controls)
    not_num = [l for l in levers if not _numeric(d[l])]
    if not_num:
        raise ValueError(f"Levers must be numbers that can be changed (e.g. price, staff hours): {', '.join(not_num)} "
                         "are categories. Use them as controls, or recode them as numbers in the data preparation.")
    binary = d[outcome].nunique() == 2
    if binary:
        d[outcome], _lev = _as_binary(d[outcome])
    elif not _numeric(d[outcome]):
        raise ValueError(f"{outcome} must be a number or a yes/no outcome.")
    if len(d) < 30:
        raise ValueError(f"Only {len(d)} complete cases: too few to fit the model.")
    fit = _presc_fit(d, outcome, levers, controls, binary)
    what = f"P({outcome} = {_lev})" if binary else f"mean {outcome}"
    base = float(fit.predict(d).mean())
    save_table(_coef_table(fit), f"{key}_model")
    lo, hi = d[levers].min(), d[levers].max()

    def outside(changed):
        return float(((changed[levers] < lo - 1e-9) | (changed[levers] > hi + 1e-9)).any(axis=1).mean())

    scenarios = {str(k): {l: v for l, v in (ch or {}).items() if l in levers} for k, ch in (scenarios or {}).items()}
    scenarios = {k: v for k, v in scenarios.items() if v}
    do_opt = budget is not None and costs
    if do_opt:
        costs = {l: float(costs[l]) for l in levers if l in (costs or {})}
        olev = list(costs)
        bounds = {l: [float(x) for x in (bounds or {}).get(l, [0, float(d[l].std())])] for l in olev}
        budget = float(budget)

    # Bootstrap: refit on resampled cases; the same scenarios, and the allocation found on the full data
    sc_vals = {k: float(fit.predict(_apply_changes(d, ch)).mean()) for k, ch in scenarios.items()}
    if do_opt:
        alloc, spent, opt_val = _greedy(fit, d, olev, costs, bounds, budget, goal)
        top = max(alloc, key=lambda l: alloc[l] * max(costs[l], 1e-9)) if any(alloc.values()) else None
    boot = {k: [] for k in scenarios}
    boot_opt, same_top = [], []
    for b in range(int(n_boot)):
        db = d.iloc[rng.integers(0, len(d), len(d))]
        try:
            fb = _presc_fit(db, outcome, levers, controls, binary)
        except Exception:
            continue
        bb = float(fb.predict(d).mean())
        for k, ch in scenarios.items():
            boot[k].append(float(fb.predict(_apply_changes(d, ch)).mean()) - bb)
        if do_opt:
            boot_opt.append(float(fb.predict(_apply_changes(d, alloc)).mean()) - bb)
            if b < 100 and top:
                a_b, _, _ = _greedy(fb, d, olev, costs, bounds, budget, goal, steps=10)
                same_top.append(max(a_b, key=lambda l: a_b[l] * max(costs[l], 1e-9)) == top if any(a_b.values()) else False)
    ci = lambda xs: (float(_np.percentile(xs, 2.5)), float(_np.percentile(xs, 97.5))) if len(xs) >= 20 else (None, None)  # noqa: E731

    checks = [
        _row("Causal assumption accepted by the researcher", None, None, bool(assumption_accepted),
             "Not accepted: read every result here as 'cases with higher X had higher Y', not as what a change would cause."),
        _row("Other causes of the outcome adjusted for (controls)", len(controls), None, bool(controls),
             "No controls: anything that drives both a lever and the outcome is counted as the lever's effect."),
    ]
    for l in levers:
        p = float(fit.pvalues.get(l, _np.nan))
        checks.append(_row(f"Effect of {l} clearly different from zero", float(fit.params.get(l, _np.nan)), p, p < alpha,
                           f"The data cannot tell the effect of {l} from zero: a recommendation that rests on it is uncertain."))
    try:
        curved = _presc_fit(d, outcome, levers, controls, binary, curved=True)
    except Exception:
        curved = None

    rows = []
    for k, ch in scenarios.items():
        changed = _apply_changes(d, ch)
        diff = sc_vals[k] - base
        lo_ci, hi_ci = ci(boot[k])
        out_share = outside(changed)
        c_diff = float(curved.predict(changed).mean() - curved.predict(d).mean()) if curved is not None else None
        rows.append({"scenario": k, "changes": ", ".join(f"{l} {v}" for l, v in ch.items()), "predicted_now": round(base, 4),
                     "predicted_after": round(sc_vals[k], 4), "difference": round(diff, 4),
                     "ci_lower": None if lo_ci is None else round(lo_ci, 4), "ci_upper": None if hi_ci is None else round(hi_ci, 4),
                     "difference_curved_model": None if c_diff is None else round(c_diff, 4),
                     "share_outside_observed_range": round(out_share, 3)})
        checks.append(_row(f"Scenario '{k}' stays within the observed values", out_share, None, out_share <= 0.05,
                           f"{out_share:.0%} of the cases get lever values never seen in the data: the model extrapolates."))
        if c_diff is not None:
            same = (_np.sign(c_diff) == _np.sign(diff)) and abs(c_diff - diff) <= 0.5 * max(abs(diff), 1e-9)
            checks.append(_row(f"Scenario '{k}': same answer with curved effects", c_diff, None, bool(same),
                               "Allowing the lever effects to curve (diminishing returns) changes this answer a lot: "
                               "the straight-line effect is not reliable this far out."))
    if rows:
        sc = _pd.DataFrame(rows)
        sc.insert(2, "outcome", what)
        save_table(sc, f"{key}_scenarios")
        fig, ax = plt.subplots(figsize=(6.5, 0.6 + 0.5 * len(rows)))
        err = [[r["difference"] - (r["ci_lower"] if r["ci_lower"] is not None else r["difference"]) for r in rows],
               [(r["ci_upper"] if r["ci_upper"] is not None else r["difference"]) - r["difference"] for r in rows]]
        ax.barh([r["scenario"] for r in rows], [r["difference"] for r in rows], xerr=err, color="#2346c4", capsize=3)
        ax.axvline(0, color="#667085", lw=0.8)
        ax.set_xlabel(f"Change in {what} vs now (95% CI)"); ax.invert_yaxis()
        ax.set_title("What-if scenarios")
        save_figure(fig, f"{key}_scenarios")

    if do_opt:
        changed = _apply_changes(d, alloc)
        gain = opt_val - base
        lo_ci, hi_ci = ci(boot_opt)
        orows = [{"lever": l, "change": round(alloc[l], 4), "cost": round(costs[l] * alloc[l], 2),
                  "mean_now": round(float(d[l].mean()), 4), "mean_after": round(float(changed[l].mean()), 4),
                  "allowed_change": f"{bounds[l][0]:g} to {bounds[l][1]:g}"} for l in olev]
        orows.append({"lever": "TOTAL", "change": None, "cost": round(spent, 2), "mean_now": round(base, 4),
                      "mean_after": round(opt_val, 4), "allowed_change": f"budget {budget:g}"})
        ot = _pd.DataFrame(orows)
        ot["goal"] = f"{'raise' if goal == 'max' else 'lower'} {what}"
        ot["predicted_change"] = round(gain, 4)
        ot["ci_lower"] = None if lo_ci is None else round(lo_ci, 4)
        ot["ci_upper"] = None if hi_ci is None else round(hi_ci, 4)
        save_table(ot, f"{key}_optimum")
        out_share = outside(changed)
        checks.append(_row("The best allocation stays within the observed values", out_share, None, out_share <= 0.05,
                           f"{out_share:.0%} of the cases get lever values never seen in the data: the allocation relies on extrapolation."))
        if same_top:
            share = float(_np.mean(same_top))
            checks.append(_row("Resampled data pick the same main lever", share, None, share >= 0.7,
                               f"Only {share:.0%} of resamples put most of the budget on {top}: the choice between levers is uncertain."))
        improves = lo_ci is not None and ((lo_ci > 0) if goal == "max" else (hi_ci < 0))
        checks.append(_row("The allocation clearly improves the outcome", gain, None, bool(improves),
                           "The 95% CI of the improvement includes no change: the budget may not move the outcome."))
        fig, ax = plt.subplots(figsize=(6.5, 0.6 + 0.5 * len(olev)))
        ax.barh(olev, [costs[l] * alloc[l] for l in olev], color="#2346c4")
        ax.set_xlabel(f"Budget spent (of {budget:g})"); ax.invert_yaxis()
        ax.set_title(f"Best use of the budget: {what} {gain:+.3g}")
        save_figure(fig, f"{key}_optimum")
    save_table(_pd.DataFrame(checks), f"{key}_checks")
    return fit


# ---------- themes in texts (qualitative coding of open answers, comments, reviews) ----------
# Three ways to code:
#   "llm"        a language model drafts a codebook from a sample of the texts, then codes every text with it: a model on this
#                computer (Ollama), or the cloud model the researcher chose (options={'provider': ...}); the texts are then sent to it
#   "classifier" a RoBERTa model: with your own themes it decides which fit each text; without themes it groups similar texts
#   "topics"     word patterns (TF-IDF and NMF topics), the lightest way
#   "lda"        LDA topic model (latent Dirichlet allocation on word counts)
# The codes are kept in text_coding/<item>.json (no texts in it), so running the script again gives exactly the same codes.

_NO_TEXT = {"", "na", "n/a", "nan", "none", "null", "-", "--", ".", "no comment", "nothing"}
_NLI = "MoritzLaurer/roberta-base-zeroshot-v2.0-c"                  # RoBERTa: does this theme describe the text?
_SENTENCES = "sentence-transformers/all-distilroberta-v1"           # RoBERTa: texts with a similar meaning lie close together
_SENTIMENT = "cardiffnlp/twitter-roberta-base-sentiment-latest"     # RoBERTa: negative, neutral, positive


def _hash(*parts):
    import hashlib
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:24]


_CLOUD_URL = {"openai": "https://api.openai.com/v1/chat/completions", "openrouter": "https://openrouter.ai/api/v1/chat/completions",
              "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"}


def _ask_cloud(model, system, prompt, schema, options):
    """One question to the cloud model the researcher chose. The key comes from the environment variable LASDA_API_KEY and is
    never written down. Replies in the shape of the schema (Claude: guaranteed; others: asked for and checked)."""
    import json
    import os
    import time
    from urllib import error, request
    provider, key = options["provider"], os.environ.get("LASDA_API_KEY")
    if not key:
        raise RuntimeError(f"{model} needs your API key to code texts: set the environment variable LASDA_API_KEY to your {provider} key and run this again.")
    asked = prompt + "\n\nReply with one JSON object and nothing else, in the shape of this JSON schema:\n" + json.dumps(schema)

    def parse(text):
        a, b = text.find("{"), text.rfind("}")
        return json.loads(text[a:b + 1])
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=key, max_retries=6, timeout=600)
        config = {"effort": options["effort"]} if options.get("effort") else {}
        more = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if options.get("effort") else {}
        send = client.beta.messages.create if more else client.messages.create
        base = {"model": model, "max_tokens": 16000, "system": system, **more}
        try:
            r = send(**base, messages=[{"role": "user", "content": prompt}], output_config={**config, "format": {"type": "json_schema", "schema": schema}})
        except anthropic.BadRequestError:   # a model without guaranteed JSON: ask for it in words
            r = send(**base, messages=[{"role": "user", "content": asked}], **({"output_config": config} if config else {}))
        except anthropic.AuthenticationError:
            raise RuntimeError("The Anthropic API key was rejected.")
        if r.stop_reason == "refusal":
            raise RuntimeError(f"{model} declined to code these texts. Use another method or model.")
        try:
            return parse("".join(b.text for b in r.content if b.type == "text"))
        except ValueError:
            return {}
    head = {"Content-Type": "application/json", **({"x-goog-api-key": key} if provider == "gemini" else {"Authorization": f"Bearer {key}"})}
    body = ({"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": asked}]}],
             "generationConfig": {"responseMimeType": "application/json"}} if provider == "gemini" else
            {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": asked}],
             "response_format": {"type": "json_object"}, **({"seed": SEED} if provider == "openai" else {})})
    url = _CLOUD_URL[provider].format(model.removeprefix("models/"))
    for wait in (5, 15, 45, 90, 0):
        try:
            with request.urlopen(request.Request(url, json.dumps(body).encode(), head), timeout=600) as r:
                d = json.load(r)
            text = (d["candidates"][0]["content"]["parts"] if provider == "gemini" else [{"text": d["choices"][0]["message"]["content"]}])
            return parse("".join(p.get("text") or "" for p in text))
        except error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and wait:   # busy: wait and go on
                time.sleep(wait)
                continue
            raise RuntimeError(f"{provider} error {e.code}: {e.read().decode(errors='replace')[:300]}")
        except error.URLError:
            raise RuntimeError(f"Could not reach {provider}. Check the internet connection.")
        except (ValueError, KeyError, IndexError, TypeError):   # no usable answer: the texts of this batch are asked one by one
            return {}
    return {}


def _ask_model(model, system, prompt, schema, options, length=2500):
    """One question to the language model, on this computer (Ollama) or in the cloud; the reply has the shape of the schema."""
    if options.get("provider", "ollama") != "ollama":
        return _ask_cloud(model, system, prompt, schema, options)
    import json
    import os
    from urllib import error, request
    body = {"model": model, "stream": False, "format": schema, "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": SEED, "num_predict": length, **{k: v for k, v in options.items() if k == "num_ctx" and v}}}
    if options.get("think") is not None:
        body["think"] = options["think"]
    url = os.environ.get("LASDA_OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat"
    for again in (True, False):
        try:
            with request.urlopen(request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as r:
                return json.loads(json.load(r)["message"]["content"])
        except error.HTTPError as e:
            raise RuntimeError(f"The local model {model} could not answer: {e.read().decode(errors='replace')[:300]}")
        except error.URLError:
            raise RuntimeError(f"Ollama is not running, so the local model {model} cannot code the texts. Start Ollama and run this again.")
        except (ValueError, KeyError):   # a cut-off reply: one more try with another seed
            body["options"]["seed"] = SEED + 1
            if not again:
                return {}


def _shape(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _draft_codebook(texts, question, model, n_themes, options):
    """Themes with definitions, drafted from up to 100 randomly chosen texts and then merged into one short list."""
    rng = _np.random.default_rng(SEED)
    sample = [texts[i][:500] for i in rng.permutation(len(texts))[:100]]
    one = {"type": "array", "items": _shape(theme={"type": "string"}, definition={"type": "string"})}
    system = "You are an experienced qualitative researcher. You find themes in texts and define them clearly. You never invent content."
    drafts = []
    for i in range(0, len(sample), 25):
        print(f"Reading texts for the codebook: {min(i + 25, len(sample))} of {len(sample)}", flush=True)
        got = _ask_model(model, system, f"Question: {question}\n\nTexts:\n" + "\n".join(f"- {t}" for t in sample[i:i + 25]) +
                         "\n\nList the 3 to 8 themes that these texts are about and that help answer the question. Each theme: a short name (1 to 4 "
                         "words) and a one-sentence definition that says when a text belongs to it.", _shape(themes=one), options)
        drafts += [t for t in got.get("themes", []) if str(t.get("theme", "")).strip()]
    if not drafts:
        raise RuntimeError(f"{model} found no themes. Name the themes yourself in the instruction, or use another method.")
    want = f"exactly {int(n_themes)}" if n_themes else "4 to 8"
    if len(sample) > 25 or n_themes:
        got = _ask_model(model, system, f"Question: {question}\n\nThemes noted in several batches of the same texts:\n" +
                         "\n".join(f"- {t['theme']}: {t['definition']}" for t in drafts) +
                         f"\n\nMerge them into {want} themes that do not overlap: join themes that mean the same, keep clearly different ones "
                         "apart. Each with a short name (1 to 4 words) and a one-sentence definition.", _shape(themes=one), options)
        drafts = [t for t in got.get("themes", []) if str(t.get("theme", "")).strip()] or drafts
    book = {}
    for t in drafts:
        book.setdefault(str(t["theme"]).strip().rstrip(".").lower(), (str(t["theme"]).strip().rstrip("."), str(t["definition"]).strip()))
    return list(book.values())[:int(n_themes) if n_themes else 12]


def _code_with_model(texts, book, question, model, several, options, size=10, note="Coding", keep=None):
    """The numbers of the themes that fit each text, by the language model, `size` texts at a time. keep(i, themes) saves progress."""
    system = ("You are a careful qualitative coder. You code each text with the codebook exactly as defined and only by what the text "
              "says. A text that fits no theme gets an empty list.")
    rule = "every theme that clearly fits (usually one or two)" if several else "the one theme that fits best"
    codes = "\n".join(f"{j + 1}. {n}" + (f": {d}" if d else "") for j, (n, d) in enumerate(book))
    out = [None] * len(texts)

    def ask(ids):   # one entry per text: small models lose themselves in nested lists and write blanks until they are cut off
        shape = _shape(**{f"text_{k + 1}": {"type": "array", "items": {"type": "integer"}} for k in range(len(ids))})
        got = _ask_model(model, system, f"Question: {question}\n\nCodebook:\n{codes}\n\nTexts:\n" +
                         "\n".join(f"[text_{k + 1}] {texts[i][:1000]}" for k, i in enumerate(ids)) +
                         f"\n\nFor each text give {rule}, by theme number.", shape, options, length=200 + 60 * len(ids))
        for k, i in enumerate(ids):
            if isinstance(got.get(f"text_{k + 1}"), list) and out[i] is None:
                nums = sorted({t - 1 for t in got[f"text_{k + 1}"] if isinstance(t, int) and 1 <= t <= len(book)})
                out[i] = nums if several else nums[:1]
                if keep:
                    keep(i, out[i])

    def batch(i):
        ids = list(range(i, min(i + size, len(texts))))
        ask(ids)
        for j in [j for j in ids if out[j] is None]:   # a text the model skipped is asked on its own
            ask([j])
        return ids[-1] + 1
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4 if options.get("provider", "ollama") != "ollama" else 1) as pool:   # a cloud model answers several at a time
        for upto in pool.map(batch, range(0, len(texts), size)):
            print(f"{note}: {upto} of {len(texts)} texts", flush=True)
    return [x if x is not None else [] for x in out]


def _kappa(a, b, k):
    """Agreement of two codings: share of equal theme decisions, and Cohen's kappa averaged over the themes that occur."""
    A, B = (_np.array([[j in x for j in range(k)] for x in c]) for c in (a, b))
    kappas = []
    for j in range(k):
        pa, pb, po = A[:, j].mean(), B[:, j].mean(), (A[:, j] == B[:, j]).mean()
        pe = pa * pb + (1 - pa) * (1 - pb)
        if 0 < pa + pb < 2:
            kappas.append((po - pe) / (1 - pe) if pe < 1 else 1.0)
    return float((A == B).mean()), float(_np.mean(kappas)) if kappas else 1.0


def _roberta(texts, name, head, batch=32, note="Reading"):
    """Run a RoBERTa (or similar) model over texts or text pairs; head: "class" gives scores, "vector" sentence vectors."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(name)
    net = (AutoModelForSequenceClassification if head == "class" else AutoModel).from_pretrained(name)
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            part = texts[i:i + batch]
            pairs = isinstance(part[0], tuple)
            enc = tok(*([list(x) for x in zip(*part)] if pairs else [list(part)]), padding=True, truncation="only_first" if pairs else True,
                      max_length=min(getattr(tok, "model_max_length", 512), 512), return_tensors="pt")
            res = net(**enc)
            if head == "class":
                out.append(res.logits.numpy())
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (res.last_hidden_state * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(v, dim=1).numpy())
            if i // batch % 10 == 0 or i + batch >= len(texts):
                print(f"{note}: {min(i + batch, len(texts))} of {len(texts)}", flush=True)
    return _np.vstack(out), {int(k): str(v) for k, v in net.config.id2label.items()}


def _soft(z, axis=1):
    e = _np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _vectoriser(n):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    return TfidfVectorizer(lowercase=True, stop_words=sorted(ENGLISH_STOP_WORDS), ngram_range=(1, 2), min_df=2 if n < 200 else 3, max_df=0.6,
                           sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")


def _keywords(texts, lab, k):
    """The words that set each group of texts apart (class-based TF-IDF)."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    vec = CountVectorizer(stop_words=sorted(ENGLISH_STOP_WORDS), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    C = vec.fit_transform([" ".join(t for t, x in zip(texts, lab) if x == j) for j in range(k)]).toarray().astype(float)
    score = C / _np.maximum(C.sum(1, keepdims=True), 1) * _np.log(1 + C.sum() / k / _np.maximum(C.sum(0), 1))
    words = vec.get_feature_names_out()
    return [[words[i] for i in _np.argsort(-score[j])[:8] if score[j, i] > 0] for j in range(k)]


def _name(words):
    picked = []
    for w in words:   # "delivery" and "deliveries" say the same
        if not any(w[:5] == p[:5] for p in picked):
            picked.append(w)
    return " / ".join(picked[:3]) or "unnamed"


def _agreement(fit, n, base):
    """How stable groups are: fitted again on random 80% of the texts, how alike is the grouping (adjusted Rand index)."""
    from sklearn.metrics import adjusted_rand_score
    rng = _np.random.default_rng(SEED)
    return float(_np.mean([adjusted_rand_score(base, fit(_np.sort(rng.choice(n, int(0.8 * n), replace=False)))) for _ in range(5)]))


def _group_by_meaning(texts, model, n_themes):
    """Texts grouped by RoBERTa sentence vectors (k-means); the number of groups by the silhouette score."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    X, _ = _roberta(texts, model, "vector", note="Reading the texts")
    n, scores = len(texts), {}
    for k in [int(n_themes)] if n_themes else range(3, min(10, max(4, n // 10)) + 1):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        scores[k] = (silhouette_score(X, lab, metric="cosine", sample_size=min(n, 2000), random_state=SEED) if len(set(lab)) > 1 else -1, lab)
    k = max(scores, key=lambda j: scores[j][0])
    lab = scores[k][1]
    ari = _agreement(lambda ids: KMeans(k, n_init=10, random_state=SEED).fit(X[ids]).predict(X), n, lab)
    return lab, k, [("Separation of the groups (silhouette, -1 to 1)", round(scores[k][0], 3), "ok" if scores[k][0] >= 0.05 else "Check: the groups overlap a lot"),
                    ("Same groups when 20% of the texts are left out (adjusted Rand, 0 to 1)", round(ari, 3), "ok" if ari >= 0.5 else "Check: the groups change with the sample")]


def _topics(texts, n_themes, lda=False):
    """Topics from word patterns (NMF on TF-IDF, or LDA on word counts); the number of topics by coherence: do a topic's words
    occur together."""
    from sklearn.decomposition import NMF, LatentDirichletAllocation
    vec = _vectoriser(len(texts))
    if lda:   # LDA models word counts, not weights
        vec.set_params(use_idf=False, norm=None, sublinear_tf=False)
    X = vec.fit_transform(texts)
    B = (X > 0).astype(float)
    df, n = _np.asarray(B.sum(0)).ravel(), len(texts)

    def coherence(H):
        vals = []
        for h in H:
            top = _np.argsort(-h)[:8]
            co = _np.asarray((B[:, top].T @ B[:, top]).todense())
            for a in range(len(top)):
                for b in range(a):
                    p = max(co[a, b], 0.01) / n
                    vals.append(_np.log(p / (df[top[a]] / n * df[top[b]] / n)) / -_np.log(p))
        return float(_np.mean(vals))

    def fit(k, rows=None):
        if lda:
            m = LatentDirichletAllocation(k, learning_method="batch", max_iter=50, random_state=SEED).fit(X if rows is None else X[rows])
            W = m.transform(X)
            return m, _np.where(W.max(1) > 1.5 / k, W.argmax(1), -1)   # a text no topic stands out in has none
        m = NMF(k, init="nndsvda", random_state=SEED, max_iter=600).fit(X if rows is None else X[rows])
        W = m.transform(X) * _np.linalg.norm(m.components_, axis=1)
        return m, _np.where(W.max(1) > 1e-6, W.argmax(1), -1)
    tried = {}
    for k in [int(n_themes)] if n_themes else range(3, min(10, max(4, n // 15), min(X.shape) - 1) + 1):
        m, lab = fit(k)
        tried[k] = (coherence(m.components_), lab)
    k = max(tried, key=lambda j: tried[j][0])
    lab = tried[k][1]
    ari = _agreement(lambda ids: fit(k, ids)[1], n, lab)
    return lab, k, [("Coherence of the topic words (-1 to 1)", round(tried[k][0], 3), "ok" if tried[k][0] >= 0 else "Check: the words of a topic rarely occur together"),
                    ("Same topics when 20% of the texts are left out (adjusted Rand, 0 to 1)", round(ari, 3), "ok" if ari >= 0.5 else "Check: the topics change with the sample")]


def _by_classifier(texts, themes, model, several, n_themes):
    """RoBERTa. A model that judges statements (NLI) codes with your themes; a trained classifier uses its own labels;
    without themes the texts are grouped by meaning. Returns (codebook, codes, checks, what was done)."""
    from transformers import AutoConfig
    sentiment = {t[0].lower() for t in themes} and {t[0].lower() for t in themes} <= {"positive", "negative", "neutral", "mixed"}
    model = model or (_SENTIMENT if sentiment else _NLI if themes else _SENTENCES)
    cfg = AutoConfig.from_pretrained(model)
    labels = [str(v).lower() for v in (cfg.id2label or {}).values()]
    trained = any("SequenceClassification" in a for a in cfg.architectures or [])
    if trained and any("entail" in x for x in labels):
        if not themes:
            raise RuntimeError(f"{model} codes texts with themes you name. List your themes in the instruction.")
        pairs = [(t, (f"This example is about {n}." if not d else f"This example is about {n}: {d}")) for t in texts for n, d in themes]
        z, names = _roberta(pairs, model, "class", note="Judging text and theme pairs")
        yes = next(i for i, v in names.items() if "entail" in v.lower() and "not" not in v.lower())
        no = next(i for i, v in names.items() if v.lower().startswith(("contra", "not_ent", "not ent")))
        S = _soft(z[:, [no, yes]])[:, 1].reshape(len(texts), len(themes))
        if several:
            codes = [[j for j in range(len(themes)) if r[j] >= 0.5] for r in S]
        else:
            codes = [[int(r.argmax())] if r.max() >= 0.5 else [] for r in S]
        sure = float((_np.abs(S - 0.5) >= 0.3).mean())
        return themes, codes, [("Clear decisions (score below 0.2 or above 0.8)", round(sure, 3), "ok" if sure >= 0.7 else
                                "Check: many decisions are close; read a sample of the coded texts")], f"{model}: each theme judged for each text"
    if trained:
        z, names = _roberta(texts, model, "class", note="Classifying")
        P = _soft(z)
        book = [(names[i].capitalize(), "") for i in range(P.shape[1])]
        sure = float((P.max(1) >= 0.6).mean())
        return book, [[int(j)] for j in P.argmax(1)], [("Texts with a clear label (score of 0.6 or more)", round(sure, 3), "ok" if sure >= 0.7 else
                                                        "Check: many labels are close calls; read a sample")], f"{model}: its own labels"
    lab, k, checks = _group_by_meaning(texts, model, n_themes)
    words = _keywords(texts, lab, k)
    return [(_name(w), "Typical words: " + ", ".join(w)) for w in words], [[int(j)] for j in lab], checks, f"{model}: texts grouped by meaning"


def lasda_text(item_id, data, text, method="topics", question="", themes=(), n_themes=None, group_by=None, several=True, model=None, options=None):
    """Find or apply themes in a column of texts. Saves tables <item>_themes (themes, definitions, how many texts),
    _quotes (typical texts), _checks (how far to trust the coding), _by_<group> (themes per group, with tests), a bar chart,
    and output/<item>_coded_texts.csv: every text with its themes, for you to read and correct."""
    import json
    import threading
    key, options = str(item_id).lower(), options or {}
    raw = data[text].astype("string").str.strip()
    rows = [i for i, v in enumerate(raw) if not _pd.isna(v) and str(v).lower() not in _NO_TEXT]
    texts = [" ".join(str(raw.iloc[i]).split()) for i in rows]
    if len(texts) < 10:
        raise ValueError(f"{text} has only {len(texts)} texts: too few to look for themes.")
    themes = [tuple(x.strip() for x in str(t).split(":", 1)) if ":" in str(t) else (str(t).strip(), "") for t in themes if str(t).strip()]
    folder = OUT.parent / "text_coding"
    folder.mkdir(exist_ok=True)
    store, sign = folder / f"{item_id}.json", _hash(method, question, themes, n_themes, several, model, SEED, *texts)
    saved = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    if saved.get("sign") != sign:
        saved = {"sign": sign, "method": method, "model": model or "", "codebook": None, "codes": {}, "checks": None}

    def keep():
        store.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    uniq = list(dict.fromkeys(texts))        # the same answer is coded once
    if saved["checks"] is None:
        if method == "llm":
            if not saved["codebook"]:
                saved["codebook"] = themes or _draft_codebook(uniq, question, model, n_themes, options)
                keep()
            book = [tuple(t) for t in saved["codebook"]]
            todo = [t for t in uniq if _hash(t) not in saved["codes"]]     # goes on where a stopped run ended
            n = [0]

            lock = threading.Lock()

            def done(i, got):
                with lock:
                    saved["codes"][_hash(todo[i])] = got
                    n[0] += 1
                    if n[0] % 20 == 0:
                        keep()
            _code_with_model(todo, book, question, model, several, options, keep=done)
            for t in todo:
                saved["codes"].setdefault(_hash(t), [])
            rng = _np.random.default_rng(SEED + 1)
            again = [uniq[i] for i in rng.permutation(len(uniq))[:50]]
            second = _code_with_model(again, book, question, model, several, options, size=7, note="Coding a sample again")
            same, kappa = _kappa([saved["codes"][_hash(t)] for t in again], second, len(book))
            saved["checks"] = [[f"Coded again in another order: same decision ({len(again)} texts)", round(same, 3), "ok" if same >= 0.9 else "Check: the model is not consistent"],
                               ["Agreement beyond chance (Cohen's kappa)", round(kappa, 3), "ok" if kappa >= 0.6 else "Check: weak agreement; define the themes more clearly"]]
            saved["how"] = f"{model}, " + ("a language model on this computer" if options.get("provider", "ollama") == "ollama" else f"a cloud model ({options['provider']})")
        else:
            if method == "classifier":
                book, codes, checks, saved["how"] = _by_classifier(uniq, themes, model, several, n_themes)
            else:
                lab, k, checks = _topics(uniq, n_themes, lda=method == "lda")
                found = sorted({int(j) for j in lab if j >= 0})
                lab = _np.array([found.index(j) if j >= 0 else -1 for j in lab])   # topics no text belongs to are left out
                words = _keywords([t for t, j in zip(uniq, lab) if j >= 0], [j for j in lab if j >= 0], len(found))
                book, codes = [(_name(w), "Typical words: " + ", ".join(w)) for w in words], [[int(j)] if j >= 0 else [] for j in lab]
                saved["how"] = "an LDA topic model (latent Dirichlet allocation)" if method == "lda" else "word patterns (TF-IDF and NMF topics)"
            saved.update(codebook=book, codes={_hash(t): c for t, c in zip(uniq, codes)}, checks=checks)
        keep()
    else:
        print(f"Using the codes saved in {store.parent.name}/{store.name} (delete it to code the texts again)", flush=True)
    book, codes = [tuple(t) for t in saved["codebook"]], [saved["codes"][_hash(t)] for t in texts]
    names, n = [b[0] for b in book], len(texts)
    M = _np.array([[j in c for j in range(len(book))] for c in codes])

    order = sorted(range(len(book)), key=lambda j: -M[:, j].sum())
    out = [{"theme": names[j], "definition": book[j][1], "texts": int(M[:, j].sum()), "percent": round(100 * M[:, j].mean(), 1)} for j in order]
    none = int((~M.any(1)).sum())
    if none:
        out.append({"theme": "(no theme)", "definition": "None of the themes fits.", "texts": none, "percent": round(100 * none / n, 1)})
    save_table(_pd.DataFrame(out), f"{key}_themes")
    quotes = []
    for j in order:   # typical texts: the theme alone if possible, of middle length, each once
        mine = sorted({texts[i] for i in range(n) if M[i, j]}, key=lambda t: (len(saved["codes"][_hash(t)]), abs(len(t) - 120), t))
        seen = {}
        for t in mine:   # "arrived 3 days late" and "arrived 5 days late" are the same quote
            seen.setdefault("".join(c for c in t.lower() if c.isalpha()), t)
        quotes += [{"theme": names[j], "quote": t if len(t) <= 240 else t[:237] + "..."} for t in list(seen.values())[:3]]
    save_table(_pd.DataFrame(quotes), f"{key}_quotes")
    checks = [("Texts coded", n, f"{len(raw) - n} empty answers left out" if len(raw) > n else "ok"),
              ("Texts without a theme", f"{100 * none / n:.1f}%", "ok" if none <= 0.25 * n else "Check: the themes miss many texts"),
              *[tuple(c) for c in saved["checks"]],
              ("Read by a person", "to do", f"Read a sample in output/{key}_coded_texts.csv and correct what is wrong")]
    save_table(_pd.DataFrame([{"check": c, "value": str(v), "result": r.split(":")[0] if r.startswith("Check:") else r if r == "ok" else "Note",
                               "advice": r.split(": ", 1)[1] if r.startswith("Check:") else "" if r == "ok" else r} for c, v, r in checks]), f"{key}_checks")
    coded = _pd.DataFrame({"row": [i + 1 for i in rows], text: texts, "themes": ["; ".join(names[j] for j in c) for c in codes]})
    if group_by:
        coded[group_by] = [data[group_by].iloc[i] for i in rows]
    coded.to_csv(OUT / f"{key}_coded_texts.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 0.42 * len(order) + 1.4))
    ax.barh([names[j] for j in order][::-1], [100 * M[:, j].mean() for j in order][::-1], color="#2346c4")
    ax.set_xlabel(f"% of {n} texts"); ax.set_title(f"Themes in {text}")
    save_figure(fig, f"{key}_themes")
    if group_by:
        g = data[group_by].iloc[rows].reset_index(drop=True)
        if _numeric(g) and g.nunique() > 10:
            g = _pd.qcut(g, 3, labels=["low", "middle", "high"], duplicates="drop")
        ok = g.notna().values
        levels = sorted(g[ok].unique(), key=str)
        tab, ps = [], []
        for j in order:
            t = _pd.crosstab(M[ok, j], g[ok].values)
            p = _np.nan
            if t.shape[0] == 2 and t.shape[1] > 1:
                chi, p, _, exp = _st.chi2_contingency(t)
                if t.shape == (2, 2) and exp.min() < 5:
                    p = _st.fisher_exact(t)[1]
            ps.append(p)
            tab.append({"theme": names[j], **{f"{lv} (%)": round(100 * M[ok, j][(g[ok] == lv).values].mean(), 1) for lv in levels}, "p_value": p})
        real = [i for i, p in enumerate(ps) if p == p]
        best = 0.0
        for r, i in enumerate(sorted(real, key=lambda i: ps[i])):   # Holm: as many tests as themes
            best = max(best, min(1.0, ps[i] * (len(real) - r)))
            tab[i]["p_adjusted"] = float(f"{best:.3g}")
        for row in tab:
            row["p_value"] = float(f"{row['p_value']:.3g}") if row["p_value"] == row["p_value"] else None
        save_table(_pd.DataFrame(tab), f"{key}_by_{group_by}")
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(order) + 1.6))
        step = 0.8 / len(levels)
        shades = plt.get_cmap("viridis")(_np.linspace(0.15, 0.8, len(levels)))
        for a, lv in enumerate(levels):
            ax.barh(_np.arange(len(order))[::-1] - a * step + 0.4 - step / 2, [row[f"{lv} (%)"] for row in tab], height=step, label=str(lv), color=shades[a])
        ax.set_yticks(_np.arange(len(order))[::-1], [names[j] for j in order]); ax.set_xlabel("% of texts"); ax.legend(title=group_by)
        ax.set_title(f"Themes in {text} by {group_by}")
        save_figure(fig, f"{key}_by_{group_by}")
    print(f"{item_id}: {len(book)} themes in {n} texts", flush=True)
