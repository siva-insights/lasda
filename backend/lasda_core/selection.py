"""Choosing the statistical model: LASDA's facts about the data + the hypothesis roles the LLM reads -> a fixed rule.

The rule table is the decision tree of an applied statistics textbook. It is the same for every language model, so
the choice is consistent and can be checked; the plan shows the reason. The interpretation model's own suggestion is
kept, and a disagreement is flagged for the researcher, never applied silently.
"""
import re

from . import assumptions, combine, process_models

MODELS = {
    "ols": "OLS regression", "logit": "Logistic regression", "ordinal": "Ordinal logistic regression",
    "poisson": "Poisson regression", "negbin": "Negative binomial regression", "ttest": "Welch t-test",
    "paired_ttest": "Paired t-test", "anova": "One-way ANOVA", "chisq": "Chi-square test of independence",
    "correlation": "Pearson correlation", "spearman": "Spearman correlation", "mannwhitney": "Mann-Whitney U test",
    "kruskal": "Kruskal-Wallis test", "mixed": "Linear mixed model", "mediation": "Mediation analysis",
    "process": "Mediation and moderation (PROCESS)",
    "custom": "Custom analysis (code written by the code model)",
}
# Words that show which family a free-text test name belongs to (to compare with the LLM's own suggestion)
FAMILY_WORDS = {
    "ols": ["regression", "ols", "linear model"], "logit": ["logistic", "logit"], "ordinal": ["ordinal", "ordered"],
    "poisson": ["poisson", "count"], "negbin": ["negative binomial", "count"], "ttest": ["t-test", "t test", "ttest"],
    "paired_ttest": ["paired", "repeated"], "anova": ["anova", "analysis of variance"], "chisq": ["chi"],
    "correlation": ["correlation", "pearson"], "spearman": ["spearman", "rank"], "mannwhitney": ["mann", "wilcoxon"],
    "kruskal": ["kruskal"], "mixed": ["mixed", "multilevel", "hierarchical", "random"], "mediation": ["mediat"],
    "process": ["process", "mediat", "moderat", "interaction", "conditional", "indirect", "regression", "logistic"],
}


COUNT_WORDS = re.compile(r"(^|_)(n|num|number|count|counts|freq|frequency|times|visits|children|kids|events|errors|calls|"
                         r"purchases|orders|clicks|absences|absent|incidents|cases|accidents|deaths|births|arrests|trips|"
                         r"sessions|transactions|complaints|defects|goals|patents|citations|employees|members|siblings)(_|$|s$)", re.I)
MEASURE_WORDS = re.compile(r"(score|grade|mark|points|percent|pct|rate|ratio|age|income|salary|wage|price|cost|revenue|amount|"
                           r"spend|weight|height|year|temp|rating|index|level|minutes|hours|seconds|duration|size|value|gpa|bmi)", re.I)


def count_like(name, c):
    """A whole number is a count (Poisson, negative binomial) only when it looks like one: a count word in the name
    ("visits", "n_children"), or small numbers (mean up to 20) without a measurement word ("score", "age", "income").
    Exam scores, ages and amounts in whole units are measurements: they are analysed as continuous."""
    if COUNT_WORDS.search(name):
        return True
    if MEASURE_WORDS.search(name):
        return False
    return (c.get("mean") or 0) <= 20


def pair(text, default=""):
    """'major=CS' -> ('major', 'CS'); a bare 'CS' belongs to the default variable (the first predictor)."""
    t = str(text or "").strip().strip("'\"")
    if not t or t.lower() in ("none", "empty", "n/a", "-"):
        return None
    var, group = (t.split("=", 1) if "=" in t else (default, t))
    var, group = var.strip(), group.strip().strip("'\"")
    return (var, group) if var and group else None


def groups(text, default=""):
    """'gender=Female,Male' -> ('gender', ['Female', 'Male']): only these groups of the variable are compared (a bare
    'Female,Male' belongs to the default variable, the first predictor). None without two or more groups."""
    p = pair(text, default)
    if not p:
        return None
    levels = [g.strip().strip("'\"") for g in p[1].split(",") if g.strip().strip("'\"")]
    return (p[0], list(dict.fromkeys(levels))) if len(levels) >= 2 else None


def groups_text(text, default=""):
    g = groups(text, default)
    return f"{g[0]}={','.join(g[1])}" if g else ""


def pair_text(text, default=""):
    p = pair(text, default)
    return f"{p[0]}={p[1]}" if p else ""


def options(h):
    """The extra terms of one hypothesis: squared (curved effects), the reference group, one group against the rest."""
    x = (h.get("independent_variables") or [""])[0]
    ref, vs, only = pair(h.get("reference_group"), x), pair(h.get("one_vs_rest"), x), groups(h.get("only_groups"), x)
    return {"squared": [v for v in (h.get("squared") or []) if v], "reference": dict([ref]) if ref else {},
            "versus_rest": dict([vs]) if vs else {}, "only": dict([only]) if only else {}}


def variable_facts(prof):
    """{name: {"type": binary|categorical|ordinal|count|proportion|continuous|id|repeated_id|text|date, ...}}"""
    facts = {}
    for d in prof.get("datasets", []):
        rows = d.get("rows", 0)
        for c in d.get("columns", []):
            name, kind, nu = c["name"], c.get("kind", ""), c.get("n_unique", 0)
            idlike = name == "id" or name.endswith("_id")
            f = {"n_unique": nu, "rows": rows, "label": c.get("label", "")}
            numeric = c.get("mean") is not None
            if nu <= 1:
                t = "constant"               # one value only: nothing to test
            elif name.endswith("_outlier"):
                t = "flag"                   # an outlier flag added by the data preparation, not a study variable
            elif idlike and nu >= 0.9 * rows:
                t = "id"
            elif idlike and 1 < nu < 0.9 * rows:
                t = "repeated_id"            # the same unit appears in several rows: repeated measures or panel
            elif nu == 2 or kind == "binary":
                t = "binary"
            elif kind.startswith("date"):
                t = "date"
            elif not numeric:
                t = "categorical" if nu <= 30 else "text"
            elif c.get("integer") and nu <= 10 and (c["max"] - c["min"]) <= 10:
                t = "ordinal"                # e.g. a 1-5 or 1-7 rating scale
            elif c.get("integer") and c.get("min", 0) >= 0 and count_like(name, c):
                t = "count"
            elif c.get("min") is not None and 0 <= c["min"] and c["max"] <= 1:
                t = "proportion"
            else:
                t = "continuous"
            f["type"] = t
            if t == "count" and c.get("mean"):
                f["overdispersed"] = (c.get("sd") or 0) ** 2 > 1.5 * c["mean"]
            if t == "ordinal":
                f["points"] = nu
            facts[name] = f
    return facts


def choose(h, facts):
    """The recommended LASDA model for one hypothesis, with the reason and alternatives."""
    y = h.get("dependent_variable", "")
    preds = h.get("independent_variables") or []
    ctrls = h.get("controls") or []
    mod, med = h.get("moderator") or None, h.get("mediator") or None
    cluster, second = h.get("cluster_variable") or None, h.get("paired_with") or None
    ty = facts.get(y, {}).get("type")
    x = preds[0] if preds else None
    tx = facts.get(x, {}).get("type") if x else None
    opts = options(h)
    if x and x in opts["versus_rest"]:   # one group against all the others: a yes/no predictor
        tx = "binary"
    if y in opts["versus_rest"] and ty:
        ty = "binary"
    if x and len(opts["only"].get(x, [])) == 2:   # only the two groups the researcher named: a yes/no predictor
        tx = "binary"
    if len(opts["only"].get(y, [])) == 2 and ty:
        ty = "binary"
    curved = bool(x) and x in opts["squared"]
    # a curved effect or a chosen reference group needs a regression (its coefficients), not a plain group test
    two = bool(x) and len(opts["only"].get(x, [])) == 2   # only two named groups: a reference group changes nothing
    simple = len(preds) == 1 and not ctrls and not mod and not curved and not (x in opts["reference"] and not two)
    if not ty:
        return _pick("custom", f"the outcome {y or '(none)'} is not a column of the prepared data")
    for v in [y] + preds:
        if facts.get(v, {}).get("type") in ("constant", "flag"):
            return _pick("custom", f"{v} is {'a constant (one value only)' if facts[v]['type'] == 'constant' else 'an outlier flag, not a study variable'}; "
                                   "choose the real variable in the plan")
    if second:
        return _pick("paired_ttest", f"{y} and {second} are two measures of the same cases", ["wilcoxon (robustness)"])
    opts = options(h)
    y_fits = ty in ("continuous", "proportion", "binary") or (ty == "ordinal" and facts[y].get("points", 0) >= 5)
    if x and (process_models.uses_process(h) or med):    # mediation (a count outcome too: OLS, as in PROCESS)
        return _process_pick(h, facts, ty, y_fits or ty == "count")
    if x and mod and y_fits and not cluster and not opts["squared"]:   # moderation (counts keep Poisson / negative binomial)
        return _process_pick(h, facts, ty, y_fits)
    if med:
        return _pick("custom", f"mediation with a {ty} outcome is not in the LASDA library")
    if not x:
        return _pick("custom", "the hypothesis names no predictor")
    if cluster and ty in ("continuous", "ordinal", "proportion"):
        return _pick("mixed", f"cases are grouped by {cluster}, so observations are not independent",
                     ["ols with cluster-robust standard errors"])
    if ty in ("continuous", "proportion") or (ty == "ordinal" and facts[y].get("points", 0) >= 5):
        scale = "" if ty != "ordinal" else f" (a {facts[y]['points']}-point scale, treated as continuous as is usual)"
        if simple and tx == "binary":
            return _pick("ttest", f"a numeric outcome{scale} compared between the two groups of {x}", ["mannwhitney", "ols"])
        if simple and tx == "categorical":
            return _pick("anova", f"a numeric outcome{scale} compared across the groups of {x}", ["kruskal", "ols"])
        why = f"a numeric outcome{scale} explained by {', '.join(preds)}" + (f" controlling for {', '.join(ctrls)}" if ctrls else "")
        if curved:
            why += f", with a squared term for {x} (a curved effect, decided on the squared term)"
        if x in opts["reference"]:
            why += f", each group of {x} compared with {opts['reference'][x]}"
        if mod:
            why += f", with the effect of {x} allowed to differ by {mod} (interaction)"
        if ty == "ordinal":
            return _pick("ols", why, ["ordinal"])
        return _pick("ols", why, ["correlation" if simple and tx in ("continuous", "count", "ordinal") else "mixed"])
    if ty == "ordinal":
        return _pick("ordinal", f"{y} is an ordered scale with only {facts[y].get('points')} points", ["ols"])
    if ty == "binary":
        if simple and tx in ("binary", "categorical"):
            return _pick("chisq", f"two categorical variables ({x} and {y}): a test of association", ["logit"])
        return _pick("logit", f"{y} has two outcomes" + (f"; controlling for {', '.join(ctrls)}" if ctrls else ""),
                     ["chisq" if simple else "ols"])
    if ty == "count":
        if facts[y].get("overdispersed"):
            return _pick("negbin", f"{y} is a count whose variance is well above its mean (overdispersion)", ["poisson"])
        return _pick("poisson", f"{y} is a count", ["negbin"])
    if ty == "categorical":
        if simple and tx in ("binary", "categorical"):
            return _pick("chisq", f"two categorical variables ({x} and {y}): a test of association")
        return _pick("custom", f"{y} is categorical with several unordered values (multinomial models are not in the library yet)")
    return _pick("custom", f"no rule for a {ty} outcome")


def _process_pick(h, facts, ty, y_fits):
    """Mediation, moderation and moderated mediation: LASDA's PROCESS engine (Hayes' models)."""
    y, x = h.get("dependent_variable", ""), (h.get("independent_variables") or [""])[0]
    if not y_fits:
        return _pick("custom", f"{y} is {ty}; mediation and moderation need a numeric or yes/no outcome")
    if h.get("cluster_variable") and (h.get("mediators") or h.get("mediator")):
        return _pick("custom", f"mediation with cases grouped by {h['cluster_variable']} (multilevel mediation) is not in the library")
    try:
        sp = process_models.spec(h)
    except ValueError as e:
        return _pick("custom", f"the mediation and moderation paths do not fit together: {e}")
    for m in sp["mediators"]:
        if facts.get(m, {}).get("type") not in ("continuous", "ordinal", "count", "proportion", "binary"):
            return _pick("custom", f"the mediator {m} is {facts.get(m, {}).get('type', 'not in the data')}; a mediator must be a number or yes/no")
    if facts.get(x, {}).get("type") in ("text", "date", "id", "repeated_id"):
        return _pick("custom", f"{x} is {facts[x]['type']}, not a predictor")
    why = process_models.describe(h)
    if ty == "binary":
        why += f"; {y} is yes/no, so its equation is a logistic regression"
    elif ty == "count":
        why += f"; {y} is a count, analysed with OLS as PROCESS does"
    why += ("; decided on the bootstrap confidence interval of the indirect effect" if sp["mediators"] else
            f"; decided on the interaction, with the effect of {x} at low, middle and high values of the moderator")
    pick = _pick("process", why, ["ols with an interaction" if not sp["mediators"] else "custom"])
    pick["model_label"] = f"PROCESS model {sp['model']} (Hayes)" if sp["model"] else "Mediation and moderation (own paths)"
    return pick


def _with_options(pick, h):
    """Says in the reason which group is compared with the rest."""
    for v, g in options(h)["versus_rest"].items():
        if pick["model"] != "custom":
            pick["model_reason"] += f"; {v} = {g} is compared with all the other groups of {v} together"
    for v, gs in options(h)["only"].items():
        if pick["model"] != "custom":
            pick["model_reason"] += f"; only the groups {' and '.join(gs)} of {v} are compared (as the hypothesis says)"
    return pick


def _pick(model, reason, alternatives=()):
    return {"model": model, "model_label": MODELS.get(model, model), "model_reason": reason,
            "model_alternatives": [a for a in alternatives]}


def apply(plan, prof, fresh=False):
    """Set each hypothesis's model by the rule; keep the LLM's suggestion and flag a disagreement. Each method's
    assumptions come from LASDA's fixed list (fresh: a new plan, so the model's own list is replaced)."""
    for h in plan.get("hypotheses", []):
        facts = variable_facts(combine.only(prof, h.get("data")))
        if h.get("model_locked"):   # the researcher chose the model by hand
            assumptions.fill(h, fresh)
            continue
        llm_test = h.get("llm_test") or h.get("test", "")
        pick = _with_options(choose(h, facts), h)
        h.update(pick)
        h["llm_test"] = llm_test
        words = FAMILY_WORDS.get(pick["model"], [])
        agrees = not llm_test or any(w in llm_test.lower() for w in words)
        h["model_flag"] = "" if agrees or pick["model"] == "custom" else (
            f"The interpretation model suggested \"{llm_test}\"" + (f" ({h['rationale']})" if h.get("rationale") else "")
            + f"; LASDA's rule chose {pick['model_label']}. Check which fits your design.")
        h["test"] = pick["model_label"] if pick["model"] != "custom" else (llm_test or "custom analysis")
        if pick["model"] == "process":
            h["process_model"] = process_models.spec(h)["model"] or ""
        assumptions.fill(h, fresh)
    return plan
