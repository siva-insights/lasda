"""The assumptions of each analysis method: a fixed list (not written by a model), shown in the plan before the
analysis, and the "Assumption checks" section after it: Pass, Fail, Not testable or Not needed for each, with what
a failure means and how to fix it.

The library (lasda_tests.py / .R) runs the checks and tags each row of "<id>_checks" with the assumption it tests
(column "assumption"); this module holds the wording, so Python and R results read the same.

A hidden switch (the page's ?assumptions=off, for a study of how this information affects learning) turns the list
and the section off; the analysis and its robustness checks are not changed."""

# id: (plain name, testable, what a failure means (or, untestable: why it cannot be checked), how to fix it)
A = {
    "independence": ("Each row is a separate, unrelated case", False,
                     "LASDA cannot see this in the data: it depends on how the data were collected. If several rows come "
                     "from the same person, class or school, the p-values come out too small.",
                     "If rows are grouped, name the group variable (Grouped by) so LASDA uses a mixed model; for two "
                     "measures of the same people, use a paired test."),
    "pairs_independent": ("Each pair is separate from the other pairs", False,
                          "LASDA cannot see this in the data: it depends on how the data were collected.",
                          "If pairs are grouped (for example by class), use a mixed model with that group."),
    "groups_independent": ("The groups are separate from each other", False,
                           "LASDA cannot see this in the data. Rows inside a group may be related: the mixed model "
                           "allows for that, but the groups themselves must not overlap.",
                           "If a case belongs to two groups, the design needs a different (crossed) model."),
    "counted_once": ("Each case is counted once", False,
                     "LASDA cannot see this in the data: each person (or thing) must appear in one cell only.",
                     "If people are counted more than once (for example before and after), use McNemar's test or a "
                     "mixed model instead."),
    "linearity": ("The relationship is a straight line", True,
                  "The effect is not the same across the range of values (it may level off or curve), so one slope "
                  "does not describe it well.",
                  "Add a curved effect (a squared term) for the predictor in the plan, or transform it (for example "
                  "the log)."),
    "equal_variance": ("The errors have equal spread", True,
                       "The spread of the errors changes with the values, so the usual p-values and intervals can be "
                       "wrong (often too small).",
                       "Read the robustness check 'Allowing for uneven spread' (robust standard errors, on by default): it does not "
                       "need equal spread."),
    "normality": ("The errors are roughly normal", True,
                  "In a small sample, p-values and intervals can be off when the errors are far from normal.",
                  "Read the robustness check 'A test that does not assume a normal distribution' (on by default), or "
                  "collect more data. "
                  "With 100 or more cases this rarely matters."),
    "multicollinearity": ("The predictors do not overlap too much", True,
                          "Two or more predictors carry nearly the same information, so their separate effects are "
                          "unstable and hard to tell apart.",
                          "Drop or combine predictors that measure the same thing."),
    "influence": ("No single case drives the result", True,
                  "One or a few rows change the result a lot: a mistake in the data, or an unusual case.",
                  "Look at those rows; compare with the robustness check 'Without extreme values'."),
    "logit_linearity": ("Each number predictor has a straight-line link with the log-odds", True,
                        "The effect on the odds changes across the range of the predictor, so one odds ratio does not "
                        "describe it well.",
                        "Add a curved effect (a squared term) for the predictor, or group it into a few categories."),
    "separation": ("No predictor perfectly predicts the outcome", True,
                   "Some group is (almost) always yes or always no, so the estimates become huge and unreliable.",
                   "Combine small groups, drop the predictor that predicts perfectly, or use a penalised (Firth) model."),
    "events": ("Enough cases of each outcome", True,
               "Too few cases of the rarer outcome for the number of things estimated (at least 10 per coefficient is "
               "the usual guide), so estimates can be biased and unstable.",
               "Use fewer predictors, combine groups, or collect more data."),
    "fit": ("The predicted chances match what happened", True,
            "The model's predicted chances differ from the observed rates, so something may be missing (a curved "
            "effect, an interaction or a predictor).",
            "Check for a curved effect or a missing predictor."),
    "dispersion": ("The variance of the counts is about equal to their mean", True,
                   "The counts vary more than a Poisson model allows, so the p-values come out too small.",
                   "Use negative binomial regression (choose it as the test in the plan)."),
    "proportional_odds": ("Each predictor has the same effect at every step of the scale", True,
                          "A predictor matters more at some steps of the scale than at others (for example between "
                          "'low' and 'medium' but not between 'medium' and 'high'), so one odds ratio is a summary that "
                          "hides this.",
                          "Report it as an average effect, or compare separate yes/no models for each step (for "
                          "example 'high or not')."),
    "group_normality": ("The outcome is roughly normal in each group", True,
                        "In a small group, p-values and intervals can be off when the values are far from normal.",
                        "Read the robustness check 'A test that does not assume a normal distribution'. With 100 or more cases "
                        "per group this rarely matters."),
    "group_variance": ("The groups have equal spread", True,
                       "The groups differ in spread, so the usual ANOVA p-value can be wrong.",
                       "Read the robustness check 'A test that does not assume a normal distribution' (Kruskal-Wallis): it "
                       "does not need equal spread."),
    "similar_spread": ("The groups have a similar spread (to read the result as a difference in medians)", True,
                       "The groups differ in spread or shape, so the test compares whole distributions, not medians.",
                       "Report it as 'values tend to be higher in one group', not as a difference in medians."),
    "group_size": ("Each group has at least 20 cases", True,
                   "A small group makes the test fragile: one or two cases can change the result.",
                   "Combine small groups if that makes sense, or collect more data; read the result with care."),
    "expected_counts": ("Expected counts of 5 or more in (almost) every cell", True,
                        "Too many cells have small expected counts, so the chi-square p-value is not reliable.",
                        "Combine small categories, or use Fisher's exact test."),
    "diff_normality": ("The differences within pairs are roughly normal", True,
                       "In a small sample, p-values and intervals can be off when the differences are far from normal.",
                       "Read the robustness check 'A test that does not assume a normal distribution' (Wilcoxon). With 100 or "
                       "more pairs this "
                       "rarely matters."),
    "no_skew": ("Neither variable is strongly skewed", True,
                "A long tail of extreme values pulls the Pearson correlation, so it may not describe most of the data.",
                "Read the robustness check 'A test that does not assume a normal distribution' (Spearman)."),
    "monotonic": ("As one variable goes up, the other tends to go only up or only down", False,
                  "LASDA does not test this with a number: look at the chart. A U-shape gives a correlation near zero "
                  "even when the link is strong.",
                  "If the chart shows a U-shape, use a regression with a curved effect instead."),
    "re_normality": ("The group effects are roughly normal", True,
                     "A few groups are very different from the rest, so the estimates can be pulled by them.",
                     "Look at the unusual groups; with few groups, read the result with care."),
    "eq_equal_variance": ("The errors of each regression have equal spread", True,
                          "In at least one of the regressions (for a mediator or the outcome), the spread of the errors "
                          "changes with the values, so its intervals can be wrong.",
                          "Read the robustness check 'Allowing for uneven spread' (robust standard errors, on by default)."),
    "eq_normality": ("The errors of each regression are roughly normal", True,
                     "In a small sample, the regression for a mediator or the outcome has errors far from normal. The "
                     "bootstrap intervals of indirect effects do not need this; the other p-values do.",
                     "Rely on the bootstrap intervals, or collect more data."),
    "bootstrap": ("The bootstrap resamples work", True,
                  "Many resamples could not be fitted (small groups, or a yes/no outcome that is almost always the "
                  "same), so the intervals are less reliable.",
                  "Combine small groups or collect more data; read the intervals with care."),
    "sample_size": ("At least 100 cases for stable bootstrap intervals", True,
                    "With few cases, the bootstrap intervals of indirect effects are unstable.",
                    "Collect more data, and read the intervals with care."),
}

# The assumptions of each method, in the order a textbook gives them
METHODS = {
    "ols": ["independence", "linearity", "equal_variance", "normality", "multicollinearity", "influence"],
    "logit": ["independence", "logit_linearity", "multicollinearity", "separation", "events", "fit"],
    "poisson": ["independence", "dispersion", "multicollinearity"],
    "negbin": ["independence", "multicollinearity"],
    "ordinal": ["independence", "proportional_odds", "multicollinearity"],
    "ttest": ["independence", "group_normality", "group_size"],
    "paired_ttest": ["pairs_independent", "diff_normality"],
    "anova": ["independence", "group_normality", "group_variance", "group_size"],
    "mannwhitney": ["independence", "similar_spread", "group_size"],
    "kruskal": ["independence", "similar_spread", "group_size"],
    "chisq": ["counted_once", "expected_counts"],
    "correlation": ["independence", "linearity", "no_skew", "influence"],
    "spearman": ["independence", "monotonic"],
    "mixed": ["groups_independent", "normality", "equal_variance", "re_normality"],
    "process": ["independence", "eq_equal_variance", "eq_normality", "bootstrap", "sample_size"],
}
METHODS["mediation"] = METHODS["process"]

# Where an assumption has nothing to check (one predictor cannot overlap with another)
NOT_NEEDED = {"multicollinearity": "Only one predictor: there is nothing for it to overlap with.",
              "logit_linearity": "No number predictors: only groups, which need no straight line.",
              "eq_equal_variance": "Only the yes/no outcome is modelled, which has no spread to check.",
              "eq_normality": "Only the yes/no outcome is modelled, which has no errors to check.",
              "bootstrap": "No bootstrap was needed for this model."}


def listing(model):
    """The plan's list, in plain words ('' for a method LASDA has no fixed list for)."""
    names = [A[a][0] for a in METHODS.get(model, [])]
    return "; ".join(n[0].lower() + n[1:] if i else n for i, n in enumerate(names))


AUTO = {listing(m) for m in METHODS}


def fill(h, fresh=False):
    """Put the method's list in the plan's 'Assumption checks' field: always for a new plan; after the researcher's
    edits only when the field is empty or still holds a list LASDA wrote (their own text is final)."""
    text = (h.get("assumption_checks") or "").strip()
    mine = listing(h.get("model", ""))
    if mine and (fresh or not text or text in AUTO):
        h["assumption_checks"] = mine
    elif not mine and text in AUTO:   # changed to a custom analysis: LASDA's list no longer applies
        h["assumption_checks"] = ""
    return h


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _detail(r):
    """The check as run: its name and numbers."""
    stat, p = _num(r.get("statistic")), _num(r.get("p_value"))
    bits = [str(r.get("check", ""))]
    if stat is not None and stat == stat:
        bits.append(f"value {stat:.3g}")
    if p is not None and p == p:
        bits.append("p < 0.001" if p < 0.001 else f"p = {p:.3f}")
    return ", ".join(bits[:1]) + (f" ({', '.join(bits[1:])})" if len(bits) > 1 else "")


def section(model, table):
    """Rows for the 'Assumption checks' section from the '<id>_checks' table (header + rows, as LASDA reads tables)."""
    if model not in METHODS:
        return []
    rows = [dict(zip(table["rows"][0], r)) for r in table["rows"][1:]] if table and table.get("rows") else []
    ran = bool(rows) and not any(str(r.get("result", "")).lower() == "not run" for r in rows)   # the checks ran
    out = []
    for a in METHODS[model]:
        name, testable, meaning, fix = A[a]
        mine = [r for r in rows if r.get("assumption") == a]
        if not testable:
            out.append({"assumption": name, "result": "Not testable", "detail": "", "meaning": meaning, "fix": fix})
        elif not mine:
            if ran and a in NOT_NEEDED:
                out.append({"assumption": name, "result": "Not needed", "detail": NOT_NEEDED[a], "meaning": "", "fix": ""})
            else:
                out.append({"assumption": name, "result": "Not checked", "detail": "LASDA could not run this check.",
                            "meaning": "", "fix": ""})
        else:
            bad = [r for r in mine if r.get("result") == "Check"]
            shown = bad or mine
            detail = "; ".join(_detail(r) for r in shown[:3]) + ("; ..." if len(shown) > 3 else "")
            if not bad and a in ("normality", "group_normality", "diff_normality", "eq_normality") and \
                    any((_num(r.get("p_value")) or 1) < 0.05 for r in mine):
                detail += ". Not normal, but with 100 or more cases this does not affect the result"
            out.append({"assumption": name, "result": "Fail" if bad else "Pass", "detail": detail,
                        "meaning": meaning if bad else "", "fix": fix if bad else ""})
    return out
