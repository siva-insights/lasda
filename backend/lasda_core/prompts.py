"""Prompts for the model calls in a LASDA run: plan, code, repair, plan check, narrative.

The researcher sees and can edit the "analysis prompt" (DEFAULT_TEMPLATE): their hypotheses, instructions and
robustness checks are filled into it, and it goes into the plan prompt and every code prompt. The parts that keep the
outputs readable by LASDA (data loading, record_result and friends) are added by LASDA outside the template.
"""
import json
import re

from . import combine, texts
from .codegen import LANG_LABEL

# ---------- The researcher's analysis prompt (editable on the page) ----------

DEFAULT_TEMPLATE = """You are analysing data for a researcher.

Hypotheses to test:
{{HYPOTHESES}}

The researcher's instructions for the analysis:
{{GENERAL_INSTRUCTIONS}}

How to analyse:
- Choose tests that fit the measurement level of the variables and the study design.
- Check the assumptions of each test and report what you find.
- Report effect sizes with confidence intervals, not only p-values.
- Use the prepared dataset analysis_data; the data preparation and exploratory analysis are already done.
- Use a significance level of {{ALPHA}}.

Robustness checks for every hypothesis:
{{ROBUSTNESS_CHECKS}}

Charts the researcher wants (each becomes a chart in the analysis):
{{CHARTS}}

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
# The same checks in plain words, for the page (the model gets the technical text above)
ROBUSTNESS_PLAIN = {
    "controls": ("With and without the other variables",
                 "Does the result hold when the variables you adjust for (controls) are left out or one more is added?"),
    "robust_se": ("Allowing for uneven spread (robust standard errors)",
                  "Recomputes the uncertainty in a way that does not assume the data spread out evenly."),
    "nonparametric": ("A test that does not assume a normal distribution",
                      "Repeats the test with a rank-based method (e.g. Mann-Whitney), which is safer for skewed data."),
    "outliers": ("Without extreme values",
                 "Repeats the test without cases more than 3 standard deviations from the average."),
    "multiple_testing": ("Correcting for testing several hypotheses (Holm)",
                         "The more hypotheses you test, the more likely one looks significant by chance; this adjusts for that."),
}


def robustness_text(keys):
    lines = [f"- {ROBUSTNESS[k][0]}: {ROBUSTNESS[k][1]}" for k in keys if k in ROBUSTNESS]
    return "\n".join(lines) or "- (none requested)"


def fill_template(template, hypotheses, instructions, robustness, alpha, language, charts=""):
    """The analysis prompt with the researcher's inputs filled in (quoted in the report as approved)."""
    hyp = hypotheses.strip() or ("(No hypotheses given: propose 2 to 4 useful, testable research questions from the data, "
                                 "ids Q1, Q2, ...)")
    values = {"HYPOTHESES": hyp, "GENERAL_INSTRUCTIONS": instructions.strip() or "(none)",
              "ROBUSTNESS_CHECKS": robustness_text(robustness), "ALPHA": str(alpha), "LANGUAGE": LANG_LABEL[language],
              "CHARTS": "\n".join(f"- {x}" for x in chart_lines(charts)) or "(none)"}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), m.group(0)), template or DEFAULT_TEMPLATE)


def approved_prompt(instruction, alpha, language):
    """What the code model works from once the researcher approved the refined instruction (5.5): their checked text
    plus LASDA's fixed rules. Short on purpose: it goes with every code section."""
    return f"""You are analysing data for a researcher. The instruction below was refined from their words, checked
against the data and approved by them; follow it.

## The approved instruction
{instruction.strip()}

## How to analyse
- Check the assumptions of each test and report what you find.
- Report effect sizes with confidence intervals, not only p-values.
- Use the dataset your task names (analysis_data unless it names another); the data preparation is already done.
- Use a significance level of {alpha}.

## Code ({LANG_LABEL[language]})
- Begin every section with one comment line "Summary: <one plain sentence on what this code does>".
- Keep the code plain and commented so a researcher can follow and rerun it."""


def approved_instruction_of(prompt_text):
    """The approved refined instruction inside a saved analysis prompt (empty for prompts from before 5.5 existed)."""
    head, tail = "## The approved instruction\n", "\n\n## How to analyse"
    if head not in (prompt_text or ""):
        return ""
    return prompt_text.split(head, 1)[1].split(tail, 1)[0].strip()


def chart_lines(text):
    """The charts the researcher asked for, one per line (bullets and numbering removed)."""
    return [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)]|C\d+:)\s*", "", x).strip() for x in str(text or "").splitlines() if x.strip()]


PLAN_SYSTEM = """You are a careful applied statistician helping a researcher analyse their own data.
You design analysis plans that a statistics reviewer would accept: the test fits the measurement level of the
variables and the design, assumptions are checked, and nothing is claimed beyond what the test shows.
Only use variable names that appear in the data description. Reply with one JSON object and nothing else."""

PLAN_SCHEMA = """{
  "title": "short report title",
  "data_preparation": "only analysis-specific steps (e.g. a subset for one hypothesis); the data is already prepared as analysis_data",
  "descriptives": "which variables to summarise and how",
  "hypotheses": [
    {
      "id": "H1",
      "statement": "the hypothesis in plain words",
      "dependent_variable": "exact variable name",
      "independent_variables": ["exact variable names"],
      "controls": ["exact variable names, or empty"],
      "moderator": "exact variable name if the effect is said to differ by it (e.g. 'stronger for women'), else empty",
      "mediators": ["exact variable names the effect is said to work through (e.g. 'through trust'), in causal order, else empty"],
      "mediator_order": "with 2+ mediators: serial if one leads to the next ('through trust and then loyalty'), else parallel",
      "moderator2": "a second moderator if the effect is said to differ by two things, else empty",
      "moderator_paths": "which paths the moderator changes: a (x to mediator), b (mediator to outcome), c (x to outcome, the direct effect), d (mediator to mediator); several allowed, e.g. 'a b'; with no mediator: c",
      "moderator2_paths": "the same for the second moderator, else empty",
      "moderators_interact": "true if the effect of the first moderator itself depends on the second (a three-way interaction), else false",
      "process_model": "Hayes' PROCESS model number ONLY if the researcher names one (e.g. 'PROCESS model 7'), else empty",
      "cluster_variable": "exact variable name if cases are grouped (e.g. students in schools, repeated rows per person), else empty",
      "paired_with": "exact variable name of a second measure of the same cases (e.g. score_post for score_pre), else empty",
      "squared": ["exact names of numeric predictors whose effect is said to be curved (diminishing, levelling off, U-shaped, inverted U, too much or too little): adds a squared term; else empty"],
      "reference_group": "variable=group the other groups are compared with, if the researcher names one (e.g. major=Arts for 'compared with Arts'), else empty",
      "one_vs_rest": "variable=group when ONE group is compared with all the others together (e.g. major=CS for 'CS vs other majors'), else empty",
      "only_groups": "variable=group,group when the hypothesis compares only some groups of a variable (e.g. gender=Female,Male for 'women and men differ' when gender has more groups), else empty",
      "test": "the statistical test or model, e.g. OLS regression, logistic regression, Welch t-test, chi-square test",
      "expected_direction": "positive | negative | difference | none (a curved effect: the sign of the squared term, negative for diminishing or inverted U)",
      "key_quantity": "which number decides the hypothesis, e.g. the coefficient on x",
      "assumption_checks": "checks to run",
      "rationale": "one sentence on why this test fits"
    }
  ],
  "descriptive": [
    {"id": "D1", "question": "what to describe, in plain words", "variables": ["exact variable names"],
     "group_by": "exact variable name or empty", "time_var": "exact variable name or empty",
     "suggested": false, "why": "one sentence"}
  ],
  "explore": [
    {"id": "E1", "question": "the pattern to look for, in plain words", "kind": "associations | segments | anomalies | drivers",
     "variables": ["exact variable names"], "outcome": "exact variable name (for drivers) or empty",
     "suggested": false, "why": "one sentence"}
  ],
  "predictive": [
    {"id": "P1", "question": "what to predict for new cases, in plain words", "outcome": "exact variable name to predict",
     "predictors": ["exact variable names known BEFORE the outcome happens (never the outcome or parts of it)"],
     "time_var": "exact date/time variable if cases are ordered in time (the test cases are then the latest), else empty",
     "kind": "predict (an outcome for new cases from predictors) | forecast (one outcome over time from its own past)",
     "horizon": "forecast only: how many periods ahead, or empty", "agg": "forecast only: sum | mean per period",
     "suggested": false, "why": "one sentence"}
  ],
  "prescriptive": [
    {"id": "R1", "question": "what decision to inform, in plain words", "outcome": "exact variable name to improve",
     "levers": ["exact NUMERIC variable names the organisation can change (price, staff hours, ad spend)"],
     "controls": ["exact variable names of other causes of the outcome that also relate to the levers"],
     "goal": "max | min (raise or lower the outcome)",
     "scenarios": ["one what-if per item, e.g. 'Cut price 10%: price -10%' or 'More staff: staff_hours +2'"],
     "suggested": false, "why": "one sentence"}
  ],
  "charts": [
    {"id": "C1", "question": "one chart the researcher asked for, in plain words with exact variable names and the chart type",
     "variables": ["exact variable names"], "suggested": false, "why": "one sentence"}
  ],
  "figures": ["one short description per figure"],
  "instruction_notes": ["each other request of the researcher (not an analysis or a chart, e.g. how to group or recode a
    variable for the analysis), rewritten as one short clear sentence with exact variable names; empty if none"],
  "corrections": [
    {"asked": "what the researcher asked, briefly", "done": "what the plan does instead",
     "why": "one short reason, e.g. 'churned is yes/no, so ANOVA does not fit'"}
  ]
}"""

CHARTS_AT = '  "charts": [\n'   # the text list goes before it when the data has free text

CHECK_REQUESTS = """## Check the researcher's requests
- Read them generously: fix spelling and loose wording, and match their words to the exact variable names above.
- If a request cannot be done as asked with these data (a test that does not fit the variable types, e.g. ANOVA or
  a t-test on a yes/no outcome; a variable that does not exist; a chart of variables that are not there), plan the
  analysis that answers the same question correctly, and add one item to "corrections" saying what was asked, what the
  plan does instead and why. Only real changes of WHAT is done count (another test, another variable, a request
  dropped or added); spelling fixes and rewording are not corrections. No change needed: "corrections" is [].
- Charts the researcher asks for go into "charts" with "suggested": false; charts of your own are "suggested": true.
- Other requests of the researcher that are not already an analysis or a chart (e.g. "use age groups instead of
  age") go into "instruction_notes", one short instruction each. Never put explanations, comments on the plan or
  repeats of the corrections there; with no such requests it is []."""

INSIGHTS = {
    "descriptive": "Descriptive (what happened?): summaries, group comparisons, trends -> the \"descriptive\" list",
    "diagnostic": "Diagnostic (why did it happen?): the researcher's hypotheses tested formally -> the \"hypotheses\" list",
    "explore": ("Explore patterns (no hypothesis): segments, strongest associations, unusual cases, top drivers of an "
                "outcome -> the \"explore\" list"),
    "predictive": ("Predictive (what is likely to happen?): how well an outcome can be predicted for new cases, or a "
                   "forecast of an outcome over time, tested on held-out data against a baseline -> the \"predictive\" list"),
    "prescriptive": ("Prescriptive (what should we do?): what-if scenarios for numeric levers the organisation can change, "
                     "estimated with a model that adjusts for other causes of the outcome -> the \"prescriptive\" list"),
}


def plan_prompt(data_text, analysis_prompt, language, alpha, insights=("descriptive", "diagnostic"), authoritative=False, several=False, with_text=False):
    chosen = "\n".join(f"- {INSIGHTS[k]}" for k in insights if k in INSIGHTS) or (
        "- (none chosen) Plan only what the researcher's hypotheses and instructions ask for, with \"suggested\": false; "
        "everything else is at most a suggestion.")
    scope = ("""The researcher's instruction below is final (they reviewed and edited it): plan exactly the analyses and
charts it lists, with the same ids, nothing more and no suggestions ("suggested": false everywhere).""" if authoritative else
             """Fill the lists for these kinds with "suggested": false. You may also propose up to 2 extra items of any kind that
would clearly help (including kinds not asked for), marked "suggested": true with a "why"; the researcher decides
whether to include them. Leave lists for kinds that were not asked for empty unless you suggest something.
A hypothesis the researcher wrote is always tested ("suggested": false), whatever kinds they chose.""")
    return f"""Design an analysis plan.

## The kinds of insight the researcher asked for
{chosen}

{scope}

## {"The data files (each is a separate dataset; variable names are final)" if several else "The prepared dataset analysis_data (cleaned and combined in the data preparation step; variable names are final)"}
{data_text}
{combine.PROMPT if several else ""}

## The researcher's analysis prompt
{analysis_prompt}

## Settings
- Analysis language: {LANG_LABEL[language]}
- Significance level: {alpha}

{CHECK_REQUESTS}
{texts.RULE if with_text else ""}
Keep the researcher's hypothesis numbering (ids H1, H2, ...); ids D1, D2, ... for descriptive, E1, E2, ... for
explore, P1, P2, ... for predictive and R1, R2, ... for prescriptive items. Predictors of a predictive item must be known before the outcome (no
variable measured after it or computed from it). Use expected_direction "positive" or "negative" when the
hypothesis predicts the sign of the key quantity, "difference" when it predicts a difference or association without a
sign, and "none" for exploratory questions. Reply with JSON in exactly this shape:
{PLAN_SCHEMA.replace(CHARTS_AT, texts.SCHEMA + CHARTS_AT) if with_text else PLAN_SCHEMA}"""


LANG_RULES = {
    "python": """- pandas, numpy, scipy, statsmodels (statsmodels.formula.api as smf is best for models) and matplotlib are there.
  If the task needs another package, import it: LASDA downloads the relevant package before the code runs (no pip install line).
- The header already imported numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf and
  matplotlib.pyplot as plt.
- A yes/no outcome stored as text ("yes"/"no", "True"/"False") must be turned into 0/1 before a logistic model,
  e.g. data["y01"] = (data["churned"] == "yes").astype(int); say which value is 1.
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)   # pass plain numbers
- save_table(dataframe, "name")   and   save_figure(fig, "name")   (fig from plt.subplots())
- Descriptives table: save_table(describe_vars(dataset, ["var1", "var2"]), "descriptives")
- Prepared dataset: analysis_data = save_analysis_data(analysis_data)   # writes output/analysis_data.csv
- Recode category values with lasda_recode(data["gender"], {"F": "Female", "M": "Male"}) (never .map() with a dict: it blanks
  every value the dict leaves out); capitals and spaces do not matter, and values not in the dict are kept and listed.
- Robustness check: record_robustness("H1", "Robust (HC3) standard errors", estimate=..., p_value=..., std_error=..., n=...)
- Example: m = smf.ols("y ~ x + z", data=df).fit(); ci = m.conf_int().loc["x"]
  record_result("H1", "OLS regression", estimate=m.params["x"], std_error=m.bse["x"], statistic=m.tvalues["x"],
  df=m.df_resid, p_value=m.pvalues["x"], ci_lower=ci[0], ci_upper=ci[1], n=int(m.nobs))""",
    "r": """- Base R and the stats, graphics and grDevices packages are there (the data is already loaded). If the task needs another
  package, load it with library(): LASDA downloads the relevant package before the code runs (no install.packages line).
- record_result(hypothesis_id, test, estimate=, std_error=, statistic=, df=, p_value=, ci_lower=, ci_upper=, n=,
  effect_size=, effect_size_name=, note=)
- save_table(data_frame, "name")   and   save_figure("name", function() { plot(...) })
- Descriptives table: save_table(describe_vars(dataset, c("var1", "var2")), "descriptives")
- Prepared dataset: analysis_data <- save_analysis_data(analysis_data)   # writes output/analysis_data.csv
- Recode category values with lasda_recode(data$gender, c(F = "Female", M = "Male")) (never a lookup like map[x]: it makes every
  value the map leaves out NA); capitals and spaces do not matter, and values not in the map are kept and listed.
- Robustness check: record_robustness("H1", "Robust (HC3) standard errors", estimate = ..., p_value = ..., std_error = ..., n = ...)
- Example: m <- lm(y ~ x + z, data = df); s <- summary(m)$coefficients; ci <- confint(m)["x", ]
  record_result("H1", "OLS regression", estimate = s["x", 1], std_error = s["x", 2], statistic = s["x", 3],
  df = m$df.residual, p_value = s["x", 4], ci_lower = ci[1], ci_upper = ci[2], n = nobs(m))""",
    "stata": """- Use official Stata commands where you can (Stata 16+). If the task needs a community command, install it first with
  "ssc install <name>, replace". No net installs, no shell commands.
- The first dataset is in memory; others are in frames named after the dataset (frame <name>: ...).
- Record results with the lasda_result command defined in the header, using r()/e() results, e.g.
  regress y x z
  lasda_result, id(H1) test("OLS regression") estimate(_b[x]) se(_se[x]) stat(_b[x]/_se[x]) df(e(df_r)) ///
      p(2*ttail(e(df_r), abs(_b[x]/_se[x]))) cilo(_b[x]-invttail(e(df_r),0.025)*_se[x]) cihi(_b[x]+invttail(e(df_r),0.025)*_se[x]) n(e(N))
- Robustness check: lasda_result, id(H1) test("Robustness: Robust (HC3) standard errors") estimate(..) p(..) se(..) n(..)
- Save tables with preserve / build a small dataset / export delimited using "output/tables/name.csv", replace / restore
- Save figures with graph export "output/figures/name.png", replace width(1600)""",
    "spss": """- IBM SPSS Statistics syntax only; every command ends with a period. No HOST, ERASE, SCRIPT or BEGIN PROGRAM.
- Each data file is an open dataset named after it (DATASET ACTIVATE <name>. before working on it).
- Merge with MATCH FILES (sort both datasets by the key first: SORT CASES BY key.), stack with ADD FILES, aggregate
  with AGGREGATE; recode with RECODE / COMPUTE / IF (RECODE ... INTO a new variable: end the value list with (ELSE=COPY), or
  every value not listed becomes missing); filter with SELECT IF; EXECUTE. after transformations.
- The final dataset must be the active dataset named analysis_data (DATASET NAME analysis_data.); LASDA adds the
  lines that save it as output/analysis_data.csv.""",
}

CODE_SYSTEM = """You are an expert statistical programmer. You write correct, plain, well-commented analysis code that
runs on the first try. You never invent variables, never load data again (the header already did), never send data to the
internet and never delete or move files. If a step needs an extra package, import it: LASDA downloads relevant packages. Reply with the code in one fenced code block."""


REPAIR_SYSTEM = CODE_SYSTEM
SUMMARY_MARK = {"python": "#", "r": "#", "stata": "*", "spss": "*"}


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


ITEM_WHAT = {"descriptive": "descriptive analysis", "explore": "exploratory analysis (no hypothesis)", "predictive": "predictive analysis",
             "prescriptive": "what-if (prescriptive) analysis", "text": "text analysis"}
ITEM_HOW = {
    "descriptive": "Report n, mean and SD (or counts and %) of each variable, by group or over time if the plan says so.\n",
    "explore": "Find the patterns the plan asks for; check each in a second random half of the data and say which hold up.\n",
    "predictive": "Hold out the latest or a random 20% of the cases as a test set; compare the model with a baseline that ignores the "
                  "predictors, on the test set only; use no predictor that is measured after the outcome.\n",
    "prescriptive": "Fit a regression of the outcome on the levers and the controls; predict each what-if scenario for every case and "
                    "average, with 95% bootstrap intervals; say these are effects only if the causal assumption holds.\n",
    "text": "Code the texts as the plan says, keep empty texts out, and save each text with its themes in OUT / \"<id>_coded_texts.csv\".\n",
}


def option_words(h):
    """The extra terms of a hypothesis in plain words (for the code model and the code summary)."""
    from .selection import options
    o, out = options(h), []
    from . import process_models
    if process_models.uses_process(h) or h.get("model") == "process":
        try:
            out.append(process_models.describe(h) + " (indirect effects: products of the path coefficients, percentile "
                       "bootstrap CI with 5000 resamples and SEED; moderation: the interaction and the effect at the 16th, "
                       "50th and 84th percentiles of the moderator)")
        except ValueError:
            pass
    if o["squared"]:
        out.append(f"with a squared term for {', '.join(o['squared'])} (a curved effect; the key quantity is the squared term "
                   f"of {o['squared'][0]})")
    out += [f"each group of {v} compared with {g} (the reference group)" for v, g in o["reference"].items()]
    out += [f"{v} = {g} compared with all the other groups of {v} together (a 0/1 variable, 1 = {g})" for v, g in o["versus_rest"].items()]
    out += [f"only the rows where {v} is {' or '.join(gs)} (the other groups of {v} are left out of this test)" for v, gs in o["only"].items()]
    return out


LARGE_PREP = """
LARGE DATA: {tables} {are} too large to load into memory, so the header made {them} DuckDB tables (con is the DuckDB
connection), not pandas DataFrames. Every row must be used. Write the preparation in DuckDB SQL:
- Build the cleaned data as a relation, step by step if you like:
  con.execute(\"\"\"CREATE VIEW step1 AS SELECT ... FROM {first} WHERE ...\"\"\")
  analysis_data = con.sql(\"\"\"SELECT ... FROM step1\"\"\")
- Recode labels into labels with CASE WHEN col = 'F' THEN 'Female' WHEN col = 'M' THEN 'Male' ELSE col END, so values you
  do not name are kept. Turn text into numbers by naming every answer: CASE WHEN renewed = 'Yes' THEN 1 WHEN renewed = 'No'
  THEN 0 END AS renewed01 (no ELSE: any other value becomes NULL, and LASDA's checks after the run say how many).
  Make a missing-value code missing with NULLIF(age, -99).
- Use SQL only: DuckDB relations have no pandas methods (.map, .apply, .astype, .loc).
- Count rows with con.sql("SELECT count(*) FROM step1").fetchall()[0][0] (fetchall()[0][0]: a DuckDB relation has no
  fetchone); print the counts before and after each step.
- Columns already have their types (dates are DATE, numbers are numbers): do not parse or cast them again unless the plan says so.
- Smaller tables are pandas DataFrames registered in con under their names: join them in SQL.
- Never call .df(), .fetchall() or pandas on a large table or on analysis_data: that would load it all into memory.
- End with analysis_data = save_analysis_data(analysis_data) (it writes the file piece by piece), and save prep_log as a
  small pandas DataFrame with save_table(prep_log, "prep_log")."""


def large_prep_rules(tables):
    many = len(tables) > 1
    return LARGE_PREP.format(tables=", ".join(tables), are="are" if many else "is", them="them" if many else "it",
                             first=tables[0])


def section_task(section, alpha, robustness=()):
    if section.get("kind") in ("prepare", "eda", "eda_extra"):
        task = prep_task(section["kind"], section.get("prep_text", ""))
        return task + (large_prep_rules(section["large"]) if section.get("large") and section["kind"] == "prepare" else "")
    if section.get("chart"):
        c = section["chart"]
        return (f"Draw the chart the researcher asked for, from {c.get('data') or 'analysis_data'}: {c.get('question', '')}\n"
                f"Save it with save_figure, named \"{c['id'].lower()}_chart\" (in Stata: graph export \"output/figures/"
                f"{c['id'].lower()}_chart.png\", replace width(1600)). Give it a clear title and label both axes; use only "
                "variables that exist; aggregate first when there are many rows. Draw only this chart: no tests, no "
                "record_result.")
    if section.get("item"):   # the LASDA library is switched off: the code model writes this analysis too
        x, kind = section["item"], section.get("kind_name", "")
        fields = {k: v for k, v in x.items() if k not in ("id", "suggested", "enabled", "why", "waiting") and v not in ("", None, [], {})}
        return (f"Carry out this {ITEM_WHAT.get(kind, kind)} on {x.get('data') or 'analysis_data'}: {x.get('question', '')}\n"
                f"Details from the approved plan: {json.dumps(fields, ensure_ascii=False)}\n{ITEM_HOW.get(kind, '')}"
                f"Save every table with save_table and every figure with save_figure, with names that start with \"{x['id'].lower()}_\" "
                f"(e.g. \"{x['id'].lower()}_table\"). Use SEED wherever there is randomness. No hypothesis tests, no record_result.")
    if section.get("text"):
        x, key = section["text"], section["text"]["id"].lower()
        return (f"Carry out this text analysis on the column {x['variables'][0]} of {x.get('data') or 'analysis_data'}: {x['question']}"
                + (f" Themes to use: {'; '.join(x['themes'])}." if x.get("themes") else "") + (f" Compare by {x['group_by']}." if x.get("group_by") else "")
                + "\nUse the technique the researcher names in their instruction. Leave out empty texts first. Import the packages it needs. "
                "Models may be downloaded, but the texts must stay on this computer: no online services. Use SEED wherever there is "
                f"randomness.\nSave, in this shape: save_table with \"{key}_themes\": one row per theme, columns theme (a short name, e.g. its "
                f"top 3 words), definition (its top words or a sentence), texts (how many texts have it), percent. save_table with "
                f"\"{key}_quotes\": columns theme, quote, with up to 3 real texts per theme. One figure \"{key}_themes\": a plain matplotlib "
                f"bar chart of the percent of texts per theme (not the package's own plots). And every text with its theme: "
                f"pd.DataFrame(...).to_csv(OUT / \"{key}_coded_texts.csv\", index=False) with columns row, the text, themes. "
                "No hypothesis tests, no record_result.")
    h = section.get("hyp")
    if section.get("robust_only"):
        return (f"The main test of {h['id']} ({h['statement']}; {h['test']}) is already done in the previous section, "
                f"and its variables and model objects are available. Now run ONLY its robustness checks."
                + _robustness_task(h, robustness))
    if not h:
        return ("Carry out the plan's data preparation (create every analysis dataset and variable the hypothesis "
                "tests will need) and the descriptive statistics. Save the table \"descriptives\" with the describe_vars "
                "helper (one row per variable used in the plan). Do NOT test any hypothesis yet.")
    return (f"Test hypothesis {h['id']} only, on the prepared dataset {h.get('data') or 'analysis_data'}: {h['statement']}\n"
            f"Planned test: {h['test']}; outcome {h['dependent_variable']}; predictors "
            f"{', '.join(h['independent_variables']) or 'none'}; controls {', '.join(h['controls']) or 'none'}; "
            f"key quantity: {h['key_quantity'] or 'the main estimate'}; assumption checks: {h['assumption_checks'] or 'none'}"
            + "".join(f"; {w}" for w in option_words(h)) + ".\n"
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
    if section.get("kind") in ("prepare", "eda", "eda_extra"):
        return {"approved_data_preparation": section.get("prep_text", "")}
    if section.get("chart"):
        return {"chart": section["chart"].get("question", ""), "variables_mentioned": section["chart"].get("variables", [])}
    if section.get("item"):
        return {"analysis": section["item"]}
    if section.get("text"):
        return {k: section["text"].get(k) for k in ("id", "question", "variables", "themes", "n_themes", "group_by")}
    base = {"data_preparation": plan.get("data_preparation", ""), "descriptives": plan.get("descriptives", "")}
    h = section.get("hyp")
    if not h:
        used = sorted({v for x in plan.get("hypotheses", []) for v in
                       [x["dependent_variable"], *x["independent_variables"], *x["controls"]] if v})
        return {**base, "variables_used_later": used}
    figs = [f for f in plan.get("figures", []) if h["id"].lower() in f.lower()] or plan.get("figures", [])
    return {"data_preparation": base["data_preparation"], "hypothesis": h, "figures": figs}


def lang_rules(language, section):
    """The coding rules for one part. Preprocessing is told nothing about recording test results: LASDA rejects that
    there, so mentioning it only cost an attempt."""
    rules = LANG_RULES[language]
    if section.get("kind") not in ("prepare", "eda", "eda_extra"):
        return rules
    items = re.split(r"\n(?=- )", rules)
    return "\n".join(x for x in items if not re.search(r"record_result|record_robustness|lasda_result", x))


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
{lang_rules(language, section)}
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
{lang_rules(language, section)}"""


def statement_repair_prompt(language, datasets, before, statement, error, hint="", task="", again=False):
    """Fix one error: only the statement that failed goes to the model, with the real error and the real column names."""
    data = "\n".join(f"- {d}: {', '.join(cols)}" for d, cols in datasets) or "(see the code before it)"
    return f"""One statement of a {LANG_LABEL[language]} script stopped with an error. Everything before it ran. Fix only this statement.

## The data files and their exact column names (earlier lines may have added columns)
{data}
{(chr(10) + "## What this part of the script is for" + chr(10) + task + chr(10)) if task else ""}
## The lines just before it (they work; do not repeat them)
```
{before.strip() or "(nothing)"}
```

## The statement that failed
```
{statement}
```

## The error
{error}
{hint}

Reply with only the corrected statement (or the few statements that replace it) in one fenced code block: not the lines
before it, no explanation, no try/except or tryCatch. Use only column names that exist. If it calls a LASDA function
(lasda_..., record_..., save_...), keep that call and correct its arguments.{" Your last answer gave the same error again: solve it another way." if again else ""}"""


def script_repair_prompt(language, code, problem, purpose):
    """'Fix it with the model': the whole script (possibly edited by the researcher) and why it failed."""
    return f"""This {LANG_LABEL[language]} script failed. Fix it. {purpose}

## The script (the researcher may have edited it; keep their changes unless they cause the error)
```
{code}
```

## What went wrong
{problem}

Find the cause and fix it with the smallest change. Keep LASDA's header (data loading and helpers) unchanged.
Reply with the COMPLETE corrected script in one fenced code block.

## Rules
{LANG_RULES[language]}"""


def template_section_prompt(section, results_text, tables_text, figures, data_summary, instructions):
    """One section of a report that follows the researcher's template."""
    figs = "\n".join(f"- {name}: {what}" for name, what in figures) or "(none)"
    return f"""Write one section of a research report that follows the researcher's template.

## The section heading (from the template)
{section['heading']}

## The template's text under this heading (an example of what belongs here)
{section.get('guidance') or "(no example text: write what a reader expects under this heading)"}

## The analysis results (computed by LASDA; cite numbers exactly as given)
{results_text}

## Result tables (first rows)
{tables_text}

## Figures you may place in this section
{figs}

## The data
{data_summary}

## The researcher's instructions
{instructions.strip() or "(none)"}

Write "text": this section about THIS analysis, following the template's kind of content and sentence structure
(paragraphs separated by a blank line; plain text, no markdown, no heading). Use only numbers from the results above.
If the template's example asks for something this analysis does not have, say so in one sentence. Put in "figures"
and "tables" the exact names of the figures and tables that belong in this section (or none). Reply with one JSON object."""


def schema(**fields):
    """A JSON schema for an object of the given fields: "text", "texts" (list of strings) or "bool"."""
    types = {"text": {"type": "string"}, "texts": {"type": "array", "items": {"type": "string"}}, "bool": {"type": "boolean"}}
    return {"type": "object", "properties": {k: types[v] for k, v in fields.items()}, "required": list(fields)}


EDA_SCHEMA = schema(observations="texts", concerns="texts")
CHECK_SCHEMA = schema(matches="bool", issue="text")
REVIEW_SCHEMA = {"type": "object", "required": ["concerns"], "properties": {"concerns": {"type": "array", "items": {
    "type": "object", "required": ["hypothesis", "issue"],
    "properties": {"hypothesis": {"type": "string"}, "issue": {"type": "string"}}}}}}
OVERVIEW_SCHEMA = schema(executive_summary="text", data_description="text", methods="text")
HYPOTHESIS_TEXT_SCHEMA = schema(interpretation="text")
CLOSING_SCHEMA = schema(discussion="text", limitations="text")


def narrative_part_prompt(part, plan, results_text, tables_text, data_summary, instructions, alpha, hypothesis=None):
    """One short part of the report text (the parts are written separately, so a slip affects one paragraph)."""
    asks = {
        "overview": ('Write three short paragraphs: "executive_summary" (what was tested and found), "data_description" '
                     '(the data and how it was prepared) and "methods" (the methods and why they fit).'),
        "hypothesis": (f'Write "interpretation": one paragraph interpreting the result for {hypothesis}, citing the estimate, '
                       "p-value and confidence interval exactly as given, saying what the effect size means in practice, "
                       "and whether the robustness checks agree."),
        "closing": ('Write "discussion" (one or two paragraphs on what the results mean together, without overclaiming) and '
                    '"limitations" (one paragraph).'),
    }[part]
    return f"""## Approved plan
{json.dumps(plan if part != "hypothesis" else [h for h in plan["hypotheses"] if h["id"] == hypothesis], indent=1)}

## Results (computed by the analysis code; decision rule: p < {alpha} in the expected direction)
{results_text}
""" + (f"""
## Saved tables (first rows)
{tables_text}

## Data summary
{data_summary}
""" if part != "hypothesis" else "") + f"""
## The researcher's instructions (audience, tone, emphasis)
{instructions.strip() or "(none)"}

{asks} Plain text, no markdown. Reply with one JSON object with exactly those keys."""


def item_text_prompt(item, list_key, tables_text, instructions):
    kind = {"explore": "exploratory", "predictive": "forecast" if item.get("kind") == "forecast" else "predictive",
            "prescriptive": "prescriptive", "text": "text"}.get(list_key, "descriptive")
    extra = {
        "exploratory": " These are exploratory findings: say which patterns held up in the confirmation half of the data "
                       "(column 'confirmed'), and that they suggest hypotheses to test on new data rather than prove anything.",
        "predictive": " Report the chosen model's score on the held-out test cases with its 95% CI and the baseline's score "
                      "(table _test), whether it beats the baseline, which predictors matter most (table _importance), and "
                      "every check marked 'Check' (table _checks). Say that importance and partial dependence describe "
                      "associations the model uses, not effects of changing a predictor.",
        "forecast": " Report which method was chosen (table _models), its error on the held-out recent periods next to "
                    "the seasonal naive baseline (table _test; MASE below 1 means better than the baseline), the forecasts "
                    "with their 80% and 95% intervals (table _forecast), and every check marked 'Check'. Say that forecasts "
                    "assume the past pattern continues.",
        "prescriptive": " Report each what-if scenario's predicted change with its 95% CI (table _scenarios) and, if there "
                        "is one, the best use of the budget and its predicted improvement (table _optimum), then every check "
                        "marked 'Check' (table _checks), especially extrapolation and weak lever effects. Say plainly that "
                        "these are what would happen only if the causal assumption holds"
                        + ("" if item.get("assumption_accepted") else "; the researcher did NOT accept it, so describe them "
                           "as associations, not effects") + ".",
        "text": " These are themes in texts: say how the texts were coded, which themes are most common (table _themes, percent of "
                "texts), how they differ between groups if there is a _by_ table (use p_adjusted), quote one or two typical texts "
                "word for word if there is a _quotes table, and every check marked 'Check' (table _checks). Say that a person should "
                "read a sample of the coded texts before relying on the themes.",
        "descriptive": ""}[kind]
    return f"""Interpret this {kind} analysis for the report.

## The question
{item.get('question', '')}

## The tables LASDA computed (first rows)
{tables_text or "(no tables)"}

## The researcher's instructions
{instructions.strip() or "(none)"}

Write "interpretation": one paragraph on what the tables show, citing numbers exactly as given.{extra}
Plain text, no markdown. Reply with one JSON object with the key "interpretation"."""


NARRATIVE_SYSTEM = """You write the text of an academic data-analysis report from computed results.
Every statistic you mention must be copied exactly from the results given to you; never compute, round differently,
or invent numbers. Be precise and modest: describe associations as associations unless the design supports a causal
reading. Reply with one JSON object and nothing else."""





# ---------- Step 4: prepare the data (plan, preparation code, exploratory data analysis, notes) ----------

# key: (label on the page, what the preparation does)
CLEANING = {
    "types": ("Fix variable types", "Convert numbers stored as text, parse dates, and code categories consistently."),
    "duplicates": ("Remove exact duplicate rows", "Drop rows that are exact duplicates and report how many."),
    "missing": ("Report missing values", "Report missing values per variable; do not impute unless the instructions ask for it."),
    "outliers": ("Flag extreme values", "Flag values with |z| > 3 in a column named <variable>_outlier; do not drop them."),
    "labels": ("Tidy category labels", "Trim spaces and unify the spelling and case of category labels."),
}
DEFAULT_CLEANING = ["types", "duplicates", "missing", "outliers", "labels"]
CLEANING_PLAIN = {
    "types": ("Fix number and date formats", "numbers stored as text become numbers, dates become dates, categories are coded the same way"),
    "duplicates": ("Remove duplicate rows", "rows that are exactly the same; LASDA reports how many"),
    "missing": ("Report missing values", "how many are missing in each variable; nothing is filled in unless you ask"),
    "outliers": ("Mark unusual values", "values far from the average get a marker column; nothing is deleted"),
    "labels": ("Tidy category names", "\"Male\", \"male \" and \"MALE\" become one category"),
}

PREP_PLAN_SYSTEM = """You are a careful data manager preparing research data for analysis. You combine data files
correctly (merge on a shared key, or stack files with the same columns), and you clean data without changing what it
means. Only use variable names that appear in the data description. Reply with one JSON object and nothing else."""

PREP_PLAN_SCHEMA = """{
  "combine": "how the files become one dataset: which file is the base, merges (file, key, type) or stacking; or 'one file, nothing to combine'",
  "steps": ["one cleaning or preparation step per item, in order, naming the exact variables"],
  "new_variables": ["variable name: how it is computed (e.g. scale means, recodes), or empty"],
  "exclusions": ["rows to exclude and why, or empty"],
  "corrections": [
    {"asked": "what the researcher asked, briefly", "done": "what the plan does instead", "why": "one short reason"}
  ]
}"""


def prep_plan_prompt(data_text, hypotheses, prep_instructions, cleaning):
    clean = "\n".join(f"- {CLEANING[k][0]}: {CLEANING[k][1]}" for k in cleaning if k in CLEANING) or "- (none)"
    return f"""Plan how to prepare these data files as ONE analysis dataset for the hypotheses below.

## Data files (variable names are final; use them exactly)
{data_text}

## Hypotheses
{hypotheses.strip() or "(none given: exploratory analysis)"}

## Data preparation instructions from the researcher
{prep_instructions.strip() or "(none)"}

## Standard cleaning to include
{clean}

Follow the researcher's instructions (they may ask to reshape the data, e.g. long to wide). Keep every variable the
hypotheses need. Read the instructions generously: fix spelling and match their words to the exact variable names. If
an instruction cannot be done as asked with these files (a variable or merge key that does not exist, a merge that
would duplicate rows, a recode that does not fit the values), plan the correct version and add one item to
"corrections" saying what was asked, what the plan does instead and why. Only real changes of what is done count;
spelling fixes and rewording are not corrections, and with none "corrections" is []. Write each step as one short,
clear sentence, and each action once: row removals only in "exclusions", new variables only in "new_variables". Reply with JSON in exactly this shape:
{PREP_PLAN_SCHEMA}"""


def prep_plan_text(prep):
    """The approved preparation plan as plain text for code prompts and the report."""
    parts = [f"Combine: {prep.get('combine', '')}"]
    for title, key in (("Steps", "steps"), ("New variables", "new_variables"), ("Exclusions", "exclusions"),
                       ("Checks for the exploratory analysis", "checks")):
        items = [str(x) for x in (prep.get(key) or []) if str(x).strip()]
        if items:
            parts.append(title + ":\n" + "\n".join(f"- {x}" for x in items))
    return "\n".join(parts)


def prep_task(kind, prep_text):
    if kind == "eda_extra":
        return ("The standard exploratory analysis (descriptives, missing values, category balance, extreme values, "
                "correlations, histograms and bar charts) is already done by lasda_eda(). Add ONLY the extra checks this "
                "study needs from the 'Checks for the exploratory analysis' below: e.g. a scatter plot of each main "
                "predictor against its outcome, or the outcome by group. Name tables and figures eda_<something>, at most "
                "4 figures. Do not test hypotheses and do NOT call record_result: tables and figures only.\n\n" + prep_text)
    if kind == "prepare":
        return ("Carry out this data preparation plan and build ONE cleaned dataset named analysis_data "
                "(in Stata: the dataset in memory; in SPSS: the active dataset, DATASET NAME analysis_data.). Keep variable "
                "names in snake_case (lowercase letters, digits and _). Do not analyse the data: only combine, clean and "
                "reshape it. Print the number of rows before and after each step. At the end save it with "
                "save_analysis_data(...) (Stata: export delimited using \"output/analysis_data.csv\", replace; SPSS: LASDA "
                "saves it). In Python, R and Stata also save a table named \"prep_log\" with one row per step: step, "
                "rows_before, rows_after, note.\n\n" + prep_text)
    return ("Run an exploratory data analysis of analysis_data before any formal model: summary statistics, missing "
            "values, distributions, category balance, anomalies, possible bias and obvious patterns. Do not test hypotheses.\n"
            "- save_table(describe_vars(analysis_data, [all analysis variables]), \"descriptives\")\n"
            "- save a table \"eda_missing\" (variable, n_missing, pct_missing)\n"
            "- for categorical variables a table \"eda_categories\" (variable, level, n, pct)\n"
            "- a table \"eda_correlations\" of the numeric analysis variables\n"
            "- a table \"eda_outliers\" (variable, n_beyond_3sd, min, max)\n"
            "- figures: one histogram per key numeric variable (\"eda_hist_<variable>\"), bar charts of key categories "
            "(\"eda_bar_<variable>\"), and scatter plots of the main predictor-outcome pairs (\"eda_scatter_<x>_<y>\")\n"
            "Keep the number of figures below 12. Do NOT call record_result: tables and figures only.\n\n" + prep_text)


EDA_SYSTEM = """You are an experienced applied statistician reviewing an exploratory data analysis before modelling.
Report what the numbers show; never invent numbers. Reply with one JSON object and nothing else."""


def eda_notes_prompt(hypotheses, prep_text, prep_log, tables_text, prep_instructions=""):
    return f"""Review this exploratory data analysis before the hypotheses are modelled.

## Hypotheses
{hypotheses.strip() or "(exploratory)"}

## The researcher's data preparation instructions
{prep_instructions.strip() or "(none)"}

## Data preparation (approved)
{prep_text}

## Preparation log
{prep_log}

## Exploratory tables (first rows)
{tables_text}

Reply with JSON:
{{"observations": ["3 to 6 short findings about distributions, missing data, balance and patterns, citing numbers exactly as given"],
  "concerns": ["issues the researcher should consider before modelling (skew, outliers, imbalance, possible bias, too few cases), and anything in the prepared data that does not follow the researcher's preparation instructions (for example category labels or exclusions), or empty"]}}"""


# ---------- Step 6: results review (interpretation model; flags only, never changes code) ----------

REVIEW_SYSTEM = """You are a statistics reviewer. You check analysis results for errors and implausible values. You
never change the code; you only flag concerns for the researcher. Reply with one JSON object and nothing else."""


def results_review_prompt(results_text, code_summaries, eda_concerns):
    return f"""Review these analysis results before they are reported.

## What the code does
{code_summaries}

## Results (computed by the code)
{results_text}

## Concerns raised during the exploratory analysis
{eda_concerns or "(none)"}

Flag only real problems: a test that does not fit the design, estimates or sample sizes that look implausible, a
confidence interval or p-value that does not fit its estimate, robustness checks that disagree, or an EDA concern that
the analysis ignored. Do not repeat general remarks about the data unless they change a result. Reply with JSON:
{{"concerns": [{{"hypothesis": "<the hypothesis id, e.g. H2, or the word general>", "issue": "one sentence"}}]}}
(an empty list if nothing is wrong)."""
