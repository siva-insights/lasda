"""Prompts for the model calls in a LASDA run: plan, code, repair, plan check, narrative.

The researcher sees and can edit the "analysis prompt" (DEFAULT_TEMPLATE): their hypotheses, instructions and
robustness checks are filled into it, and it goes into the plan prompt and every code prompt. The parts that keep the
outputs readable by LASDA (data loading, record_result and friends) are added by LASDA outside the template.
"""
import json
import re

from .codegen import LANG_LABEL

# ---------- The researcher's analysis prompt (editable on the page) ----------

DEFAULT_TEMPLATE = """You are analysing data for a researcher.

Hypotheses to test:
{{HYPOTHESES}}

The researcher's general instructions:
{{GENERAL_INSTRUCTIONS}}

How to analyse:
- Choose tests that fit the measurement level of the variables and the study design.
- Check the assumptions of each test and report what you find.
- Report effect sizes with confidence intervals, not only p-values.
- Use a significance level of {{ALPHA}}.

Robustness checks for every hypothesis:
{{ROBUSTNESS_CHECKS}}

Code ({{LANGUAGE}}):
- Begin every section with one comment line "Summary: <one plain sentence on what this code does>".
- Keep the code plain and commented so a researcher can follow and rerun it."""

# key: (label on the page, what the code model is asked to do)
ROBUSTNESS = {
    "controls": ("With and without control variables",
                 "Re-estimate the main test without the control variables (if the plan has controls) and with any obvious extra control."),
    "robust_se": ("Robust (HC3) standard errors",
                  "Re-estimate the main model with heteroskedasticity-robust (HC3) standard errors."),
    "nonparametric": ("Nonparametric alternative",
                      "Run a nonparametric alternative of the main test (Mann-Whitney U for two groups, Kruskal-Wallis for several, Spearman for associations)."),
    "outliers": ("Without extreme values",
                 "Re-run the main test without observations whose outcome or main predictor has |z| > 3."),
    "multiple_testing": ("Holm correction across hypotheses",
                         "LASDA applies the Holm correction across the hypotheses itself; no code needed."),
}
DEFAULT_ROBUSTNESS = ["controls", "robust_se", "nonparametric", "outliers", "multiple_testing"]


def robustness_text(keys):
    lines = [f"- {ROBUSTNESS[k][0]}: {ROBUSTNESS[k][1]}" for k in keys if k in ROBUSTNESS]
    return "\n".join(lines) or "- (none requested)"


def fill_template(template, hypotheses, instructions, robustness, alpha, language):
    """The analysis prompt with the researcher's inputs filled in (quoted in the report as approved)."""
    hyp = hypotheses.strip() or ("(No hypotheses given: propose 2 to 4 useful, testable research questions from the data, "
                                 "ids Q1, Q2, ...)")
    values = {"HYPOTHESES": hyp, "GENERAL_INSTRUCTIONS": instructions.strip() or "(none)",
              "ROBUSTNESS_CHECKS": robustness_text(robustness), "ALPHA": str(alpha), "LANGUAGE": LANG_LABEL[language]}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), m.group(0)), template or DEFAULT_TEMPLATE)


PLAN_SYSTEM = """You are a careful applied statistician helping a researcher analyse their own data.
You design analysis plans that a statistics reviewer would accept: the test fits the measurement level of the
variables and the design, assumptions are checked, and nothing is claimed beyond what the test shows.
Only use variable names that appear in the data description. Reply with one JSON object and nothing else."""

PLAN_SCHEMA = """{
  "title": "short report title",
  "data_preparation": "numbered steps: which dataset(s) to use, merges, filters, recodes, missing-data handling",
  "descriptives": "which variables to summarise and how",
  "hypotheses": [
    {
      "id": "H1",
      "statement": "the hypothesis in plain words",
      "dependent_variable": "exact variable name",
      "independent_variables": ["exact variable names"],
      "controls": ["exact variable names, or empty"],
      "test": "the statistical test or model, e.g. OLS regression, logistic regression, Welch t-test, chi-square test",
      "expected_direction": "positive | negative | difference | none",
      "key_quantity": "which number decides the hypothesis, e.g. the coefficient on x",
      "assumption_checks": "checks to run",
      "rationale": "one sentence on why this test fits"
    }
  ],
  "figures": ["one short description per figure"]
}"""


def plan_prompt(data_text, analysis_prompt, language, alpha):
    return f"""Design an analysis plan.

## Data (variable names are final; use them exactly)
{data_text}

## The researcher's analysis prompt
{analysis_prompt}

## Settings
- Analysis language: {LANG_LABEL[language]}
- Significance level: {alpha}

Keep the researcher's hypothesis numbering (ids H1, H2, ...). Use expected_direction "positive" or "negative" when the
hypothesis predicts the sign of the key quantity, "difference" when it predicts a difference or association without a
sign, and "none" for exploratory questions. Reply with JSON in exactly this shape:
{PLAN_SCHEMA}"""


LANG_RULES = {
    "python": """- Allowed libraries: pandas, numpy, scipy, statsmodels (statsmodels.formula.api as smf is best for models),
  matplotlib, plus the Python standard library. Nothing else; do not install anything.
- The header already imported numpy as np, pandas as pd, matplotlib.pyplot as plt.
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)   # pass plain numbers
- save_table(dataframe, "name")   and   save_figure(fig, "name")   (fig from plt.subplots())
- Descriptives table: save_table(describe_vars(dataset, ["var1", "var2"]), "descriptives")
- Robustness check: record_robustness("H1", "Robust (HC3) standard errors", estimate=..., p_value=..., std_error=..., n=...)
- Example: m = smf.ols("y ~ x + z", data=df).fit(); ci = m.conf_int().loc["x"]
  record_result("H1", "OLS regression", estimate=m.params["x"], std_error=m.bse["x"], statistic=m.tvalues["x"],
  df=m.df_resid, p_value=m.pvalues["x"], ci_lower=ci[0], ci_upper=ci[1], n=int(m.nobs))""",
    "r": """- Use base R and the stats, graphics and grDevices packages only (readxl and haven are installed but data is
  already loaded). Do not install or load other packages; do not use ggplot2 or dplyr.
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)
- save_table(data_frame, "name")   and   save_figure("name", function() { plot(...) })
- Descriptives table: save_table(describe_vars(dataset, c("var1", "var2")), "descriptives")
- Robustness check: record_robustness("H1", "Robust (HC3) standard errors", estimate = ..., p_value = ..., std_error = ..., n = ...)
- Example: m <- lm(y ~ x + z, data = df); s <- summary(m)$coefficients; ci <- confint(m)["x", ]
  record_result("H1", "OLS regression", estimate = s["x", 1], std_error = s["x", 2], statistic = s["x", 3],
  df = m$df.residual, p_value = s["x", 4], ci_lower = ci[1], ci_upper = ci[2], n = nobs(m))""",
    "stata": """- Use official Stata commands only (Stata 16+); no ssc/net installs, no shell commands.
- The first dataset is in memory; others are in frames named after the dataset (frame <name>: ...).
- Record results with the lasda_result command defined in the header, using r()/e() results, e.g.
  regress y x z
  lasda_result, id(H1) test("OLS regression") estimate(_b[x]) se(_se[x]) stat(_b[x]/_se[x]) df(e(df_r)) ///
      p(2*ttail(e(df_r), abs(_b[x]/_se[x]))) cilo(_b[x]-invttail(e(df_r),0.025)*_se[x]) cihi(_b[x]+invttail(e(df_r),0.025)*_se[x]) n(e(N))
- Robustness check: lasda_result, id(H1) test("Robustness: Robust (HC3) standard errors") estimate(..) p(..) se(..) n(..)
- Save tables with preserve / build a small dataset / export delimited using "output/tables/name.csv", replace / restore
- Save figures with graph export "output/figures/name.png", replace width(1600)""",
}

CODE_SYSTEM = """You are an expert statistical programmer. You write correct, plain, well-commented analysis code that
runs on the first try. You never invent variables, never load data again (the header already did), never use the
internet, never delete or move files, and never install packages. Reply with the code in one fenced code block."""


REPAIR_SYSTEM = CODE_SYSTEM
SUMMARY_MARK = {"python": "#", "r": "#", "stata": "*"}


# ---------- Plan check: does the code do what the approved plan says? (writing model) ----------

CHECK_SYSTEM = """You are a statistics reviewer. You compare analysis code with the analysis plan it should carry out.
Reply with one JSON object and nothing else."""


def plan_check_prompt(language, hypothesis, code):
    return f"""Does this {LANG_LABEL[language]} code test the hypothesis as planned?

## Planned
{json.dumps(hypothesis, indent=2)}

## Code
```
{code}
```

Check only these: the outcome and predictors are the planned variables, the test or model is the planned one (or an
equivalent), and the first record_result call reports the planned key quantity. Do not judge style.
Reply with JSON: {{"matches": true or false, "issue": "one sentence describing the mismatch, or empty"}}"""


def section_task(section, alpha, robustness=()):
    h = section.get("hyp")
    if section.get("robust_only"):
        return (f"The main test of {h['id']} ({h['statement']}; {h['test']}) is already done in the previous section, "
                f"and its variables and model objects are available. Now run ONLY its robustness checks."
                + _robustness_task(h, robustness))
    if not h:
        return ("Carry out the plan's data preparation (create every analysis dataset and variable the hypothesis "
                "tests will need) and the descriptive statistics. Save the table \"descriptives\" with the describe_vars "
                "helper (one row per variable used in the plan). Do NOT test any hypothesis yet.")
    return (f"Test hypothesis {h['id']} only: {h['statement']}\n"
            f"Planned test: {h['test']}; outcome {h['dependent_variable']}; predictors "
            f"{', '.join(h['independent_variables']) or 'none'}; controls {', '.join(h['controls']) or 'none'}; "
            f"key quantity: {h['key_quantity'] or 'the main estimate'}; assumption checks: {h['assumption_checks'] or 'none'}.\n"
            f"Call record_result for \"{h['id']}\" FIRST with the main test (numbers, not text), then optional extra rows "
            f"for assumption checks. The estimate must be the key quantity itself: a regression coefficient, a "
            f"difference in means (state which group minus which in note), a correlation r, an odds ratio; never one "
            f"group's mean. std_error is the standard error of that estimate (not a standard deviation) and ci_lower / "
            f"ci_upper are its confidence interval from the test, not a hand-made approximation. Save a table named \"{h['id'].lower()}_model\" and the figure(s) the plan lists for "
            f"{h['id']}, named like \"{h['id'].lower()}_plot\". Significance level ALPHA = {alpha}."
            + (_robustness_task(h, robustness) if robustness else
               " Do NOT run robustness checks in this section: the next step writes them separately."))


def _robustness_task(h, robustness):
    checks = [k for k in robustness if k in ROBUSTNESS and k != "multiple_testing"]
    if not checks:
        return ""
    lines = "\n".join(f"  - {ROBUSTNESS[k][0]}: {ROBUSTNESS[k][1]}" for k in checks)
    return (f"\nAfter the main test, run these robustness checks of the same key quantity and record each one with "
            f"record_robustness(\"{h['id']}\", \"<check name>\", estimate=..., p_value=..., std_error=..., n=...). "
            f"Skip a check that does not apply to this test (say why in a comment):\n{lines}")


def focused_plan(plan, section):
    """Only the part of the plan a section needs, so small models do not wander into other sections."""
    base = {"data_preparation": plan.get("data_preparation", ""), "descriptives": plan.get("descriptives", "")}
    h = section.get("hyp")
    if not h:
        used = sorted({v for x in plan.get("hypotheses", []) for v in
                       [x["dependent_variable"], *x["independent_variables"], *x["controls"]] if v})
        return {**base, "variables_used_later": used}
    figs = [f for f in plan.get("figures", []) if h["id"].lower() in f.lower()] or plan.get("figures", [])
    return {"data_preparation": base["data_preparation"], "hypothesis": h, "figures": figs}


def section_prompt(language, header_text, prior_code, plan, section, alpha, analysis_prompt="", robustness=()):
    prior = prior_code.strip() or "(nothing yet)"
    return f"""You are writing one section of a {LANG_LABEL[language]} analysis script, step by step.

## Script header LASDA wrote (runs first; do not repeat it)
```
{header_text}
```

## Sections already written and working (they run before yours; do not repeat them)
```
{prior}
```

## The approved plan (the part this section needs)
{json.dumps(focused_plan(plan, section), indent=2)}

## The researcher's analysis prompt
{analysis_prompt or "(default)"}

## Your task: {section['title']}
{section_task(section, alpha, robustness)}

## Rules
{LANG_RULES[language]}
- The FIRST line of your code must be a comment: {SUMMARY_MARK[language]} Summary: <one plain sentence on what this section does>
- Datasets and variables created in the header and the earlier sections are available; use their exact names.
- Do not use try/except (Python) or tryCatch/try (R) in a main section: let errors stop the script so LASDA can see
  and fix them. (In a robustness-checks section you may wrap each separate check so one failing check skips only itself.)
- Drop missing values only for the variables a model uses, and record the n actually used.
- Keep it short and plain. Print one or two progress lines.

Reply with only the code for this section in one fenced code block."""


def section_repair_prompt(language, header_text, prior_code, plan, section, body, problem, log_tail, alpha, robustness=()):
    return f"""This section of a {LANG_LABEL[language]} analysis script failed. Fix it.

## Script header (runs first; do not repeat it)
```
{header_text}
```

## Earlier sections (working; do not repeat them)
```
{prior_code.strip() or "(nothing yet)"}
```

## The task of this section: {section['title']}
{section_task(section, alpha, robustness)}

## The failing section code
```
{body}
```

## What went wrong
{problem}

## End of the run log
```
{log_tail}
```

Find the cause and fix it. If the error is in figure code and you cannot fix it, remove that figure: the test
and its record_result matter more than a chart. Common causes: a misspelled variable (check the header), passing text where record_result
needs a number, a method called without parentheses (use .mean() not .mean), wrong indentation, or a variable from a
section that does not exist. Keep the first-line "Summary:" comment. Reply with the complete corrected code for this
section only, in one fenced code block.

## Rules
{LANG_RULES[language]}"""


NARRATIVE_SYSTEM = """You write the text of an academic data-analysis report from computed results.
Every statistic you mention must be copied exactly from the results given to you; never compute, round differently,
or invent numbers. Be precise and modest: describe associations as associations unless the design supports a causal
reading. Reply with one JSON object and nothing else."""


def narrative_prompt(plan, results_text, tables_text, data_summary, instructions, alpha):  # results_text includes robustness
    return f"""Write the report text for this analysis.

## Approved plan
{json.dumps(plan, indent=2)}

## Data summary
{data_summary}

## Hypothesis results (computed by the analysis code; decision rule: p < {alpha} in the expected direction)
{results_text}

## Saved tables (first rows)
{tables_text}

## The researcher's instructions (audience, tone, emphasis)
{instructions.strip() or "(none)"}

Reply with JSON of exactly this shape (plain text values, no markdown):
{{
  "executive_summary": "one paragraph: what was tested and what was found",
  "data_description": "one paragraph on the data and preparation",
  "methods": "one paragraph on the methods and why they fit",
  "hypotheses": {{"H1": "one paragraph interpreting the result for H1, citing the estimate, p-value and CI exactly as given, and saying whether the robustness checks agree"}},
  "discussion": "one or two paragraphs",
  "limitations": "one paragraph"
}}
The keys inside "hypotheses" must be the hypothesis ids from the plan."""
