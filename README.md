# LASDA: Local LLM Assisted Systematic Data Analysis

LASDA turns a folder of data and a list of hypotheses into a Word report and a replication package in Python, R
or Stata. It uses local LLMs through Ollama, so the data never leaves your computer. Cloud models (Claude, OpenAI,
Gemini, OpenRouter) can be used with your own API key.

**Live page:** https://siva-insights.github.io/lasda/ (the page also opens at http://localhost:8765 when the helper runs)

## The LASDA Helper app

The helper is a small app with its own window (same design and logo as the page). It shows that it is open and
running, what it is doing, its components (Ollama, which it starts by itself; LASDA's own Python, which it installs
by itself once, about 290 MB; R; Stata) and your local models: a recommended **code model** and **writing model** for
this computer's memory, with install and delete. It checks GitHub for new builds and, unless switched off, updates
itself when no analysis is running (as the OLSEDG Helper does); the page shows the update status at the top right.

## How it works

1. **LLM Setup.** Install the LASDA Helper and choose local or cloud models: a code model (writes and fixes the
   code) and a writing model (drafts the plan, checks the code against it, and interprets the results). Pick the
   analysis language (Python, R or Stata), then click Validate.
2. **Data & hypotheses.** Name the analysis, point LASDA at a folder and write the hypotheses. LASDA lists the files
   it can read (CSV, TSV, Excel, Stata .dta, SPSS .sav, Parquet), all ticked, and previews every variable. The model
   sees only this description and, if you allow it, five example rows; never the data files.
3. **Instructions & plan.** Add general instructions and choose the robustness checks (with and without controls,
   robust HC3 standard errors, a nonparametric alternative, without extreme values, Holm correction). Your inputs are
   filled into the **analysis prompt**, which you can read and edit (placeholders such as `{{HYPOTHESES}}`, like
   stimuli in SEDG). The writing model drafts a plan; you edit and approve it.
4. **Generate code.** The code model writes the analysis one section at a time (data preparation, then each
   hypothesis in parallel, then its robustness checks) and test-runs every section until it works. Each section
   starts with a one-sentence summary of what it does, and the writing model checks it against the approved plan.
   **Download code** gives a zip with a README to run it yourself.
5. **Run analysis & report.** LASDA runs the finished code from a clean start, compares each robustness check with
   the main test (and applies the Holm correction), and the writing model interprets the results in
   `LASDA_<name>_Analysis_<date>.docx` with a replication package. **Interpret results I ran myself** writes the
   same report from a folder where you ran the code yourself.

### Saving and reusing an analysis

Give each analysis a name in Step 2. Outputs are named after it, e.g. `LASDA_ABC_Analysis_2026-12-18_0930.docx`,
`LASDA_ABC_Analysis_Info_2026-12-18_0930.docx` and `LASDA_ABC_Replication_2026-12-18_0930.zip`.
**Download Analysis Info** (Step 3, and saved with every run) writes every input to a Word file: the LLM setup
(never the API key), data folder and files, settings, the hypotheses and instructions verbatim, and the approved
plan. **Load Analysis Config** (Step 2) restores all of it, also after you edit the file in Word.

### Safeguards

- LASDA writes the data-loading code and the result helpers (`record_result`, `save_table`, `save_figure`,
  `describe_vars`) itself, so these parts are correct by construction.
- Every number in the report's tables comes from files the script wrote. Numbers the model writes in the prose are
  checked against the computed results, and any that do not match are highlighted in yellow.
- Code that calls the shell, deletes files, uses the network or installs packages is sent back to the model before
  it runs. So is code that swallows errors.
- If one hypothesis cannot be coded, the report marks it as not analysed; the rest of the run still finishes.
- The code is written by a language model and checked only by running it. Review it before relying on the results.

## Community and usage

- The **Community** section (Raise an issue, Join the conversation, Research using LASDA) works as in SEDG.
  Conversations use GitHub Discussions through [giscus](https://giscus.app); the topic list is exported hourly by
  `.github/workflows/sync-discussion-topics.yml` to the `community-data` branch.
- **Visitors** (unique visitors per day, countries) are counted by [GoatCounter](https://www.goatcounter.com) without
  cookies; the dashboard is at https://lasda.goatcounter.com.
- **Helper downloads** are counted by GitHub. `.github/workflows/download-stats.yml` writes the totals to the run
  summary and appends a daily row to `downloads.csv` on the `stats` branch.

## Run from source

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python app.py            # opens the helper window and http://localhost:8765
python app.py --no-gui   # server only
python -m pytest -q tests
```

Set `LASDA_HOME` to keep the managed Python and logs somewhere other than `~/.lasda`.

## Build the helper apps

`backend/build_mac.sh` and `backend/build_windows.bat` build the helper with PyInstaller. On every push to `main`
that touches the helper or the page, `.github/workflows/build.yml` runs the tests, builds both apps and publishes
them as a new GitHub release (`build-<number>`). The page links to `releases/latest/download/...`, which always
serves the newest build, and adds up GitHub's download counts across all builds.

**macOS note:** the prebuilt app is unsigned. If macOS blocks it, run
`xattr -dr com.apple.quarantine "LASDA Helper.app"`.

## Layout

| Path | What it is |
|---|---|
| `index.html` | The page (Steps 1 to 4) |
| `backend/app.py` | The helper's HTTP API, folder picker and control window |
| `backend/lasda_core/env_manager.py` | uv, the managed Python, R and Stata detection |
| `backend/lasda_core/llm.py` | Ollama and the cloud providers |
| `backend/lasda_core/profiler.py` | Folder scan and data profile |
| `backend/lasda_core/codegen.py` | Per-language headers, helpers, running scripts |
| `backend/lasda_core/prompts.py` | Plan, section, repair and narrative prompts |
| `backend/lasda_core/engine.py` | The plan and run pipeline |
| `backend/lasda_core/report.py` | The Word report and the number check |

## Status

Version 0.1.0. Python and R are tested end to end. Stata support (batch do-files, frames for multiple datasets)
is new and needs testing on a machine with Stata 16 or newer.

## Cite

Mariappan, S. S. (2026). LASDA: Local LLM assisted systematic data analysis (Version 0.1.0) [Computer software].
https://github.com/siva-insights/lasda

BibTeX and other formats: use **Cite this repository** on the GitHub page (from [CITATION.cff](CITATION.cff)) or
**Cite this tool** on the LASDA page.

## License

MIT. See [LICENSE](LICENSE).

## Authors

- Siva Shanmugam Mariappan ([ORCID 0000-0001-8200-3579](https://orcid.org/0000-0001-8200-3579)), The University of Texas at San Antonio
