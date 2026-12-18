"""Prompts for the four model calls in a LASDA run: plan, code, repair, narrative."""
import json

from .codegen import LANG_LABEL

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


def plan_prompt(data_text, hypotheses, instructions, language, alpha):
    if hypotheses.strip():
        hyp = ("The researcher's hypotheses (keep their numbering; ids H1, H2, ...):\n" + hypotheses.strip())
    else:
        hyp = ("The researcher gave no hypotheses. Propose 2 to 4 useful, testable research questions from the data "
               "and treat each as a hypothesis with ids Q1, Q2, ... and expected_direction \"none\" unless the "
               "direction is obvious.")
    return f"""Design an analysis plan.

## Data (variable names are final; use them exactly)
{data_text}

## Hypotheses
{hyp}

## The researcher's general instructions
{instructions.strip() or "(none)"}

## Settings
- Analysis language: {LANG_LABEL[language]}
- Significance level: {alpha}

Use expected_direction "positive" or "negative" when the hypothesis predicts the sign of the key quantity,
"difference" when it predicts a difference or association without a sign, and "none" for exploratory questions.
Reply with JSON in exactly this shape:
{PLAN_SCHEMA}"""


LANG_RULES = {
    "python": """- Allowed libraries: pandas, numpy, scipy, statsmodels (statsmodels.formula.api as smf is best for models),
  matplotlib, scikit-learn, plus the Python standard library. Nothing else; do not install anything.
- The header already imported numpy as np, pandas as pd, matplotlib.pyplot as plt.
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)   # pass plain numbers
- save_table(dataframe, "name")   and   save_figure(fig, "name")   (fig from plt.subplots())
- Descriptives table: save_table(describe_vars(dataset, ["var1", "var2"]), "descriptives")
- Example: m = smf.ols("y ~ x + z", data=df).fit(); ci = m.conf_int().loc["x"]
  record_result("H1", "OLS regression", estimate=m.params["x"], std_error=m.bse["x"], statistic=m.tvalues["x"],
  df=m.df_resid, p_value=m.pvalues["x"], ci_lower=ci[0], ci_upper=ci[1], n=int(m.nobs))""",
    "r": """- Use base R and the stats, graphics and grDevices packages only (readxl and haven are installed but data is
  already loaded). Do not install or load other packages; do not use ggplot2 or dplyr.
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)
- save_table(data_frame, "name")   and   save_figure("name", function() { plot(...) })
- Descriptives table: save_table(describe_vars(dataset, c("var1", "var2")), "descriptives")
- Example: m <- lm(y ~ x + z, data = df); s <- summary(m)$coefficients; ci <- confint(m)["x", ]
  record_result("H1", "OLS regression", estimate = s["x", 1], std_error = s["x", 2], statistic = s["x", 3],
  df = m$df.residual, p_value = s["x", 4], ci_lower = ci[1], ci_upper = ci[2], n = nobs(m))""",
    "stata": """- Use official Stata commands only (Stata 16+); no ssc/net installs, no shell commands.
- The first dataset is in memory; others are in frames named after the dataset (frame <name>: ...).
- Record results with the lasda_result command defined in the header, using r()/e() results, e.g.
  regress y x z
  lasda_result, id(H1) test("OLS regression") estimate(_b[x]) se(_se[x]) stat(_b[x]/_se[x]) df(e(df_r)) ///
      p(2*ttail(e(df_r), abs(_b[x]/_se[x]))) cilo(_b[x]-invttail(e(df_r),0.025)*_se[x]) cihi(_b[x]+invttail(e(df_r),0.025)*_se[x]) n(e(N))
- Save tables with preserve / build a small dataset / export delimited using "output/tables/name.csv", replace / restore
- Save figures with graph export "output/figures/name.png", replace width(1600)""",
}

CODE_SYSTEM = """You are an expert statistical programmer. You write correct, plain, well-commented analysis code that
runs on the first try. You never invent variables, never load data again (the header already did), never use the
internet, never delete or move files, and never install packages. Reply with the code in one fenced code block."""


REPAIR_SYSTEM = CODE_SYSTEM


def section_task(section, alpha):
    h = section.get("hyp")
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
            f"{h['id']}, named like \"{h['id'].lower()}_plot\". Significance level ALPHA = {alpha}.")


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


def section_prompt(language, header_text, prior_code, plan, section, alpha):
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

## Your task: {section['title']}
{section_task(section, alpha)}

## Rules
{LANG_RULES[language]}
- Datasets and variables created in the header and the earlier sections are available; use their exact names.
- Do not use try/except (Python) or tryCatch/try (R): let errors stop the script so LASDA can see and fix them.
- Drop missing values only for the variables a model uses, and record the n actually used.
- Keep it short and plain. Print one or two progress lines.

Reply with only the code for this section in one fenced code block."""


def section_repair_prompt(language, header_text, prior_code, plan, section, body, problem, log_tail, alpha):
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
{section_task(section, alpha)}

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
section that does not exist. Reply with the complete corrected code for this section only, in one fenced code block.

## Rules
{LANG_RULES[language]}"""


NARRATIVE_SYSTEM = """You write the text of an academic data-analysis report from computed results.
Every statistic you mention must be copied exactly from the results given to you; never compute, round differently,
or invent numbers. Be precise and modest: describe associations as associations unless the design supports a causal
reading. Reply with one JSON object and nothing else."""


def narrative_prompt(plan, results_text, tables_text, data_summary, instructions, alpha):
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
  "hypotheses": {{"H1": "one paragraph interpreting the result for H1, citing the estimate, p-value and CI exactly as given"}},
  "discussion": "one or two paragraphs",
  "limitations": "one paragraph"
}}
The keys inside "hypotheses" must be the hypothesis ids from the plan."""
