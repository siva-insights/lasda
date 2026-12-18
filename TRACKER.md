# LASDA work tracker

Read this first when work resumes ("continue"). Update it after every block of work and commit it with the code.

Last updated: 2026-12-18 (insights block, pushed to https://github.com/siva-insights/lasda)

## Where things stand

LASDA is live at https://siva-insights.github.io/lasda/ with the LASDA Helper app (Mac + Windows) built by CI as
GitHub releases `build-<n>` (the helper updates itself from them). Five steps:

1. **LLM Setup**: code model + interpretation model (local Ollama or cloud key), language (Python / R / Stata), validate.
2. **Data & hypotheses**: analysis name, folder, files (all ticked), preview, hypotheses, general instructions.
3. **Prepare the data**: interpretation model drafts a preparation plan -> code model builds `analysis_data` ->
   LASDA's own standard EDA (`lasda_eda`) + model-written extra checks -> LASDA data checks -> model EDA notes ->
   Part 1 of the Word report -> researcher approves.
4. **Generate code for analysis**: robustness checks + editable analysis prompt -> interpretation model drafts the plan
   (with roles) -> **rule table picks the model** (`backend/lasda_core/selection.py`) -> LASDA writes library calls
   (`lasda_test(...)`) itself; code model only for `custom` models or as a fallback -> code zip.
5. **Run analysis & report**: clean run of the whole script -> robustness comparison + Holm -> fixed result checks
   + model results review (flags only) -> report text in parts -> Part 2 appended to the same Word report.
   Also "Interpret results I ran myself".

## Done in the last block (insights, analysis list, descriptive / explore / model checks)

- Step 2 insight cards: Descriptive, Diagnostic, Explore patterns (Predictive, Prescriptive shown as "coming next").
  The hypotheses box takes hypotheses or plain questions.
- Step 4 analysis list: the interpretation model proposes descriptive items (D1..), hypothesis tests (H1..) and
  explorations (E1..); items beyond what was asked are "Suggested" and unticked; asked-for kinds are never left empty
  (LASDA adds a default). Every item has Include; the researcher approves the set. Only included items run.
- Library (Python + R, tested on simulated data with known patterns): `lasda_describe` (Table 1, group means with
  CIs, cross-tabs, trend), `lasda_explore` (associations with FDR + split-half confirmation, k-means segments chosen by
  silhouette, robust-z anomalies, Shapley R2 drivers), and automatic model checks `<id>_checks` in every `lasda_test`
  (Breusch-Pagan, normality, RESET, Cook's D, VIF, overdispersion, Hosmer-Lemeshow, separation, Levene, small cells,
  skew). Failed checks become flagged concerns in Step 5.
- Report: chapters "Descriptive findings", "Hypothesis tests", "Exploratory patterns" (labelled exploratory).
- Fixes found by browser tests: prep/EDA code may not call record_result; preparation may not silently drop columns;
  outlier flags hidden from the plan and refused by the rules; constant variables refused; reports work without
  hypothesis results; numbers inside text table cells count for the number check.

## Next tasks (in order)

1. [x] CI build for commit 04613a9 succeeded: release build-9 has both apps.
1b. [x] CI build for the insights commit (ac53726) succeeded: release build-10.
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
- Phase 2: **predictive** (lasso/ridge, random forest, gradient boosting; train/test + k-fold CV with fixed seeds,
  baseline, AUC/accuracy/calibration/RMSE, leakage checks, permutation importance, partial dependence) and
  **forecasting** (ARIMA/ETS vs seasonal naive). Needs a `record_metric` result type and a report section.
- Phase 3: **diagnostic drivers** (relative importance / Shapley R2, subgroup heterogeneity, Oaxaca-Blinder).
- Phase 4: **prescriptive** (what-if scenarios from a fitted model with intervals; constrained optimization of a
  budget over response curves; targeting only with experimental data) gated by an explicit causal assumption the
  researcher approves.
- Siva chose: insight cards in Step 2, LLM suggests and the researcher approves the set (built). Next: Predictive
  (Python first unless Siva says otherwise), then Prescriptive. The eight types in builtin.com's list map onto the
  cards: exploratory -> Explore; inferential and causal -> Diagnostic (causal only with an approved assumption, as in
  Prescriptive); mechanistic -> not offered (lab/engineering precision models).

## Waiting on Siva (not code)

- [ ] SPSS as an analysis language: choose (1) experimental build, (2) SPSS syntax translation file, (3) wait for an
      SPSS machine. LASDA already reads `.sav` files.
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

## How to test locally

- Backend: `cd backend && .venv/bin/python -m pyflakes app.py lasda_core/*.py tests && .venv/bin/python -m pytest -q tests`
- Run the helper without a window: `cd backend && LASDA_HOME=<scratch dir> .venv/bin/python app.py --no-gui`
  then open http://localhost:8765/ (Chrome). Browser tests used Playwright with `channel="chrome"`.
- Test data used so far (in the session scratchpad, may be gone): a one-file customer survey and a two-file messy
  version (survey with messy gender labels and duplicates + purchases keyed by respondent_id). Recreate with the
  generator snippets in the conversation or write `backend/tests/` fixtures for them (part of the benchmark task).
- Local model available here: `gemma4:e2b` (small, ~5B; good for stress tests, not for quality judgements).
