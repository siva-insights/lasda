# LASDA work tracker

Read this first when work resumes ("continue"). Update it after every block of work and commit it with the code.

Last updated: 2026-12-18 (commit 04613a9 + tracker updates, pushed to https://github.com/siva-insights/lasda)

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

## Done in the last block (commit 04613a9)

- LASDA test library, Python and R (`backend/lasda_core/library/lasda_tests.py|.R`): 15 models + robustness checks.
  Tested on simulated data with planted effects (`backend/tests/test_library.py`); Python and R estimates identical.
- Hybrid model choice: data facts (types, repeated ids, overdispersion) + LLM roles + rule table + flagged disagreement
  + researcher override in the plan cards.
- Loop detection on streamed local replies (retry once with another seed); report text in short schema-constrained
  parts in parallel; JSON schemas for EDA notes, plan check, results review; 6000-token cap kept only as a safety net.
- Step 1 warns about local models under ~7B; slow steps show a hint.
- Full browser test on two messy files: Step 4 now 4 s (was 200+ s with failures); Step 5 71 s.

## Next tasks (in order)

1. [x] CI build for commit 04613a9 succeeded: release build-9 has both apps.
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

- Phase 1 (recommended first): **model diagnostics for every library model** (residual normality, Breusch-Pagan,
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
- Questions for Siva: (a) is this order right? (b) Python first for predictive, or R parity from the start?
  (c) should Step 2 accept goals other than hypotheses (describe, drivers, predict, forecast, what-if)?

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
