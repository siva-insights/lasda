# LASDA work tracker

Read this first when work resumes ("continue"). Update it after every block of work and commit it with the code.

Last updated: 2026-12-18 (Steps 1-3 layout, data preview/download, report instructions in Step 6)

## Where things stand

LASDA is live at https://siva-insights.github.io/lasda/ with the LASDA Helper app (Mac + Windows) built by CI as
GitHub releases `build-<n>` (the helper updates itself from them). Six steps:

1. **LLM Setup**: code model + interpretation model (local Ollama or cloud key; in cloud mode also a local
   *planning model*), language (Python / R / SPSS / Stata), Validate setup (checks shown as one row of chips; a failed
   check spans the row with its fix). No Continue buttons: validating unlocks Step 2, loading data unlocks Step 3. Helper connected: downloads and opening tip hide,
   an "Open LASDA Helper" button brings the helper window forward.
2. **Data & hypotheses**: name, folder, files, insights (one per line: Explore patterns, Descriptive, Diagnostic,
   Predictive; Prescriptive coming), hypotheses or questions.
3. **Prepare the data**: cleaning/reshaping instructions, standard cleaning (one line each) -> prep plan -> prep code
   -> EDA -> data checks (incl. "variable collapsed to one value") -> Part 1 of the Word report -> Preview data for
   analysis (first 20 rows) / Download data (CSV) / Open the preparation code (`prepare_data.<ext>`, standalone: it
   rebuilds analysis_data.csv from the raw files) -> approve. Code is written twice by design: preparation here,
   analysis in Step 5 (appended to the same analysis.<ext>).
4. **Analysis plan**: robustness checks, analysis prompt, the local model drafts the plan; "Planned analyses" checklist
   (D/H/E/P items; untick, add, Edit opens the detail cards), Update Analysis Plan, Approve Analysis Plan.
5. **Generate code**: the code model (local or cloud) writes the code; LASDA test-runs it; library calls for
   D/E/P items and rule-chosen hypothesis models.
6. **Run & report**: Report instructions (audience, tone, length; sent to the interpretation model when the report
   is written, override the saved brief), clean run, robustness, checks, interpretation, Part 2 of the Word report,
   replication zip; also "Interpret results I ran myself".

## Done in the last block (Steps 1-3 layout)

- Validate setup checks as chips in the Step 1 footer; Continue to Step 2/3 buttons removed.
- Explore patterns first in the insights list; Standard cleaning as one line per item.
- Step 3 result: Preview data for analysis (eye icon), Download data (CSV, down arrow), `prepare_data.<ext>` kept as
  the standalone preparation script (README lists it). Browser-tested with gemma4:e2b (900 rows, 14 variables).
- General instructions moved to Step 6 as "Report instructions" (`/analysis/report` takes `instructions`).

## Block before (six steps, SPSS, R predictive, forecasting, helper look)

- Steps split: 4 Analysis plan / 5 Generate code / 6 Run & report; nav has 6 steps, Community at the top right, no
  helper pill (state kept in a hidden element). Plan editing after approval un-approves it.
- SPSS language: runs in LASDA's Python library + `analysis.sps` written by rules from the plan (`lasda_core/spss.py`;
  UNIANOVA, LOGISTIC REGRESSION, PLUM, GENLIN, T-TEST, CROSSTABS, CORRELATIONS, NPTESTS, MIXED, PROCESS note).
  Not run by LASDA (no SPSS here); README and report say so.
- `lasda_predict` in R (glmnet + ranger, installed on first use) with the same tables and checks as Python.
- `lasda_forecast` (Python statsmodels ETS/ARIMA; R base HoltWinters/arima): predictive items have kind
  predict | forecast, horizon (empty = auto), sum/mean per period. Tests in both languages.
- Helper: plain component names; "LLM Models" (install box first, recommended code + interpretation models, Manage
  models).
- Browser test findings fixed: a small model recoded churned yes/no to all 0 -> Step 3 now flags variables that
  collapse to one value; predictive refuses a one-value outcome with a clear message; plan text from objects.

## Earlier block (predictive, helper components, upload buttons)

- **Predictive (Python)**: `lasda_predict(id, data, outcome, predictors, time_var=None)` in the library. Test set held
  out first (random, stratified, or the latest cases by time_var); baseline + ridge/lasso (or ridge logistic) + random
  forest + gradient boosting compared by k-fold CV on training cases only (preprocessing inside the folds), simplest
  model within 1 SE chosen; scored once on test cases vs baseline with bootstrap CIs; leakage checks (outcome-like
  names, ID-like predictors, single predictor near-perfect, train/test duplicates, test far better/worse than CV,
  beats baseline); permutation importance; partial dependence (shared axis); calibration / actual-vs-predicted /
  confusion matrix. scikit-learn installed on demand (`ensure_predict_support`, ~36 MB). Tests:
  `tests/test_library_predict.py` (signal found, noise does not beat baseline, planted leak + ID caught, time split).
- Plumbing: plan list `predictive` (P1..), Step 2 card enabled, Step 4 "Predictive" list with outcome / predictors /
  time order, `_ensure_insights` default from the first hypothesis outcome, failed `<id>_checks` flagged in Step 5,
  report chapter "Predictive models: what is likely to happen", Analysis Info save/load, R/Stata skipped with a note.
- Helper Components: Install (opens download page) / Ready / Update for Ollama, LASDA's Python, R, Stata, SPSS
  (`lasda_core/components.py`; newest Ollama from GitHub releases, newest R from CRAN, every 6 h). Helper starts
  Ollama at launch and when it gets installed while open. Ollama download removed from the page. "Open offline copy"
  removed; "Open LASDA" opens the helper's copy when offline. Page served by the helper talks to that helper on any port
  (`<meta name="lasda-helper">`).
- Load Analysis Config / Interpret results I ran myself: upload arrow + "?" bubble saying what files they accept.
- Browser tests (churn data with a planted leak `refund_issued`, gemma4:e2b): the small model put the leak (and once
  a prep-made `churned_flag`) in the predictors; LASDA now catches it three ways (single-predictor lookup >= 90%,
  near-perfect score resting on one predictor, outcome-like names warned at plan approval) and Step 5 flags it; a
  leaked score never counts as "beats the baseline". Also fixed: kinds not asked for are only suggestions; copied
  schema placeholders replaced by real questions; `drivers` takes a yes/no outcome (Python + R).

## Next tasks (in order)

1. [x] CI build for commit 04613a9 succeeded: release build-9 has both apps.
1b. [x] CI build for the insights commit (ac53726) succeeded: release build-10.
1c. [ ] CI build for the predictive + components commit; then check the helper window on the built app.
1d. [x] Predictive in R and forecasting (both languages) done.
1e. [ ] Prescriptive (what-if scenarios from a fitted model, budget optimisation) gated by an approved causal assumption.
1f. [ ] SPSS: test analysis.sps on a machine with SPSS; consider running it via SPSS's command line when found.
2. [ ] **Benchmark** (agreed with Siva): CLI script that generates ~20 simulated datasets with known effects and
       hypotheses (regression, groups, interactions, logistic, counts, clustered, mediation, two-file merges), runs
       Steps 3-5 with a given model pair, and reports per pair: model chosen correctly, estimate sign/significance
       right, data prep correct, time per step. Output a table for the paper.
3. [ ] Check the Word report produced with library results end to end (Part 1 + Part 2 layout, tables, figures).
4. [ ] Test the interpretation model with a thinking model (qwen3:8b) + JSON schemas in Ollama (thinking output must
       not break the schema; consider `think: false` for short JSON calls, `think: true` for plan/review).
5. [ ] Library extensions: multinomial logit, Fisher exact as a main test, repeated-measures ANOVA, panel fixed
       effects, survey weights, categorical moderators (test), logistic mixed model.
6. [ ] Stata: library not available; the model-written path is untested (no Stata here). Needs a machine with Stata.

## Proposed: analytics beyond hypothesis tests (waiting for Siva's go-ahead and three answers)

Same principle as the test library: tested functions, rules choose the method, the LLM reads the goal and roles,
the researcher approves; every module validated on simulated data with known answers before release.

- Phase 1 (DONE in this block, plus Explore patterns): **model diagnostics for every library model** (residual normality, Breusch-Pagan,
  VIF, Cook's distance, RESET, overdispersion, Hosmer-Lemeshow, proportional odds) with plain verdicts and suggested
  alternatives; **descriptive module** (Table 1 overall and by group, grouped summaries with CIs, cross-tabs, trends,
  segment profiles, survey weights).
- Phase 2: **predictive** DONE for Python (see above). Still to do: `lasda_predict` in R; **forecasting**
  (ARIMA/ETS vs seasonal naive, rolling-origin evaluation) as a second predictive kind.
- Phase 3: **diagnostic drivers** (relative importance / Shapley R2, subgroup heterogeneity, Oaxaca-Blinder).
- Phase 4: **prescriptive** (what-if scenarios from a fitted model with intervals; constrained optimization of a
  budget over response curves; targeting only with experimental data) gated by an explicit causal assumption the
  researcher approves.
- Siva chose: insight cards in Step 2, LLM suggests and the researcher approves the set (built). Next: Predictive
  (Python first unless Siva says otherwise), then Prescriptive. The eight types in builtin.com's list map onto the
  cards: exploratory -> Explore; inferential and causal -> Diagnostic (causal only with an approved assumption, as in
  Prescriptive); mechanistic -> not offered (lab/engineering precision models).

## Waiting on Siva (not code)

- [x] SPSS: Siva asked for SPSS as a language; built as option (2): Python runs it, LASDA adds analysis.sps.
- [ ] GoatCounter: sign up at goatcounter.com with site code `lasda` (visitor counts; script already on the page).
- [ ] Community "Join the conversation": turn on Discussions, create category "Join the conversation", install the
      giscus app, send the `data-category-id` from giscus.app -> put it in `GISCUS.categoryId` in index.html.
- [ ] Open the Windows helper on a real Windows PC (WebView2 window or the Tk fallback).
- [ ] Intel Mac build wanted? (current Mac build is Apple silicon only.)
- [ ] Optional: Apple Developer + Windows code signing to remove the security warnings.

## Ideas offered, not yet requested

Sample-data "Try it" button; remember a validated setup; recent analyses list; per-step time estimates.

## Decisions made (do not re-open without Siva)

- Separate repo `siva-insights/lasda`, public, MIT, no PILOT tag, footer without affiliation, cite as SEDG does.
- Local first; cloud mode with the user's API key (Claude default `claude-opus-5-5`); key never saved.
- Two models: code model + interpretation model (maths/statistics; never edits approved code, only flags).
- Model choice is hybrid: rules decide, LLM reads roles, disagreements flagged, researcher can override.
- Every number in the report comes from code output; prose numbers that do not match are highlighted.
- Researcher's hypotheses/instructions are quoted verbatim in the report with approval times.
- Output names: `LASDA_<Name>_Analysis_<date>_<time>.docx` (+ `_Analysis_Info_`, `_Code_`, `_Replication_`).
- No Supabase. Visitors via GoatCounter; helper downloads via GitHub release counts (`download-stats.yml`, `stats` branch).
- A length cap is not the answer to slow or looping models (Siva): fix causes (library, loop detection, small parts).
- The analysis plan is always drafted by a local model (Siva); code and interpretation by local or cloud models.
- SPSS = Python library + rule-written analysis.sps (no model-written SPSS code).

## How to test locally

- Backend: `cd backend && .venv/bin/python -m pyflakes app.py lasda_core/*.py tests && .venv/bin/python -m pytest -q tests`
- Run the helper without a window: `cd backend && LASDA_HOME=<scratch dir> .venv/bin/python app.py --no-gui`
  then open http://localhost:8765/ (Chrome). Browser tests used Playwright with `channel="chrome"`.
- Test data used so far (in the session scratchpad, may be gone): a one-file customer survey and a two-file messy
  version (survey with messy gender labels and duplicates + purchases keyed by respondent_id). Recreate with the
  generator snippets in the conversation or write `backend/tests/` fixtures for them (part of the benchmark task).
- Local model available here: `gemma4:e2b` (small, ~5B; good for stress tests, not for quality judgements).
