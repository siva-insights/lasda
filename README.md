# LASDA: Local LLM Assisted Systematic Data Analysis

LASDA turns a folder of data and a list of hypotheses into a Word report and a replication package in Python, R
or Stata. It uses local LLMs through Ollama, so the data never leaves your computer. Cloud models (Claude, OpenAI,
Gemini, OpenRouter) can be used with your own API key.

**Live page:** https://siva-insights.github.io/lasda/ (the page also opens at http://localhost:8765 when the helper runs)

## How it works

1. **Setup.** Install the LASDA Helper and choose a local or cloud model. Pick the analysis language (Python, R or
   Stata), then click Validate. LASDA installs its own Python environment through [uv](https://docs.astral.sh/uv/).
2. **Data.** Point LASDA at a folder. It reads CSV, TSV, Excel, Stata (.dta), SPSS (.sav) and Parquet files.
   LASDA cleans the column names and shows a preview of every variable. The model sees only this description and,
   if you allow it, five example rows. It never sees the data files.
3. **Instructions and plan.** Write your hypotheses and general instructions (audience, methods, exclusions). The
   model drafts an analysis plan: tests, variables, expected directions and assumption checks. You edit and approve
   the plan before any code runs.
4. **Run and report.** The model writes the code one section at a time: data preparation and descriptives first,
   then each hypothesis. LASDA runs each section and sends any error back to the model to fix. When every section
   works, LASDA reruns the finished script from a clean start, then builds:
   - `LASDA_Report.docx`: a summary table with decisions, the data, the method, results with tables and figures,
     discussion, limitations and a reproducibility appendix;
   - `replication/`: the complete script, the approved plan, the outputs, every code attempt with its log, and every
     prompt and model reply. A `replication.zip` copy is made too.

### Safeguards

- LASDA writes the data-loading code and the result helpers (`record_result`, `save_table`, `save_figure`,
  `describe_vars`) itself, so these parts are correct by construction.
- Every number in the report's tables comes from files the script wrote. Numbers the model writes in the prose are
  checked against the computed results, and any that do not match are highlighted in yellow.
- Code that calls the shell, deletes files, uses the network or installs packages is sent back to the model before
  it runs. So is code that swallows errors.
- If one hypothesis cannot be coded, the report marks it as not analysed; the rest of the run still finishes.
- The code is written by a language model and checked only by running it. Review it before relying on the results.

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
