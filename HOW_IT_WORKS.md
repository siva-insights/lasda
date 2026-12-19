# How LASDA is built

LASDA has three parts. You use the web page, the LASDA Helper runs on your computer, and the models write code and
text. Every number comes from code that runs on your computer.

```
 Web page (index.html)                LASDA Helper (backend/, runs on your computer, port 8765)
 GitHub Pages, or served       ──►    FastAPI app (app.py) + engine (lasda_core/)
 by the helper itself                   │
                                        ├─► Models: Ollama on this computer, or a cloud API (your key, never saved)
                                        ├─► LASDA's own Python (~/.lasda/python-env): reads data, runs Python code
                                        ├─► R / Stata / SPSS, if installed: runs code in those languages
                                        └─► Streamlit (Step 5): the dashboard, on 127.0.0.1 only
```

- **The page** has no server of its own. Everything goes through the helper at `http://localhost:8765`. The helper
  refuses requests from other websites (it checks the browser's Origin header).
- **The helper** is a desktop app (pywebview window) that CI builds with PyInstaller. It updates itself from GitHub
  releases. Its window (`helper.html`) shows Components (Ollama, Python, R, Stata, SPSS) and LLM Models.
- **Two model roles.** The *code model* writes and fixes code. The *interpretation model* plans, reviews and writes
  the report text. In cloud mode a *local planning model* drafts the analysis plan, so the plan is made on your
  computer.

## The six steps, and what runs in each

No step depends on another: each button checks what it needs (`ready()` in the page validates the models when first
needed; Steps 4 and 5 use a loaded file "as it is" when Step 3 was skipped, through `use_data_as_is`).

| Step | You do | The helper does (main function in `lasda_core/engine.py`) |
|---|---|---|
| 1 LLM Setup | Choose models, Validate | Checks the helper, Ollama, the models and LASDA's Python; sends each model one test prompt |
| 2 Data & hypotheses | 2.1 folder and files (Data view / Variable view), 2.2 hypotheses, 2.3 insights | `profiler.py` reads each file (types, missing values, top values); the model only ever sees this description |
| 3 Prepare (optional) | Language + plain-word instructions → **Generate** → edit → **Apply** | `generate_prep_code` (the interpretation model plans, the code model writes, LASDA test-runs and repairs) → `apply_prep_code` (clean run, cleaned CSV, fixed data checks). **Skip** = `use_data_as_is` |
| 4 Analysis | Language, **Draft plan**, tick or untick, **Approve** → code → edit → **Apply** | `make_plan` (the model drafts, `selection.py` rules choose each test) → `generate_code` (LASDA's tested library for known models, the model writes the rest, each piece test-run) → `apply_analysis` (clean run, results index) |
| 5 Visualise | 5.1 describe charts → **Make the charts**, tick which go in the report; 5.2 **Open the dashboard** | `charts.make_charts` (the code model writes matplotlib code, LASDA runs and repairs it; charts wait in `dashboard/added/` unticked); `dashboards.py` starts the Streamlit dashboard |
| 6 Report | Report instructions, **Write the report** | `report_from_folder`: the model reviews (it only flags) and writes the text; `report.py` builds the Word file (with the charts added in Step 5); the replication zip |

Fix it with the model (`repair_code`) appears when an edited script fails; **Fix this part** in 4.2 (`fix_section`) repairs one section only. After a page reload, the page offers
**Continue your last analysis** (`resume` reads everything back from the folder; nothing runs again).

## Where things are (code)

| File | What it does |
|---|---|
| `index.html` | The whole web page (HTML, CSS, JavaScript in one file) |
| `helper.html` | The helper's own window |
| `backend/app.py` | Every endpoint the page calls (`/prep/generate`, `/analysis/apply`, `/dashboard/start`, ...) and the app window |
| `lasda_core/engine.py` | The steps above: generate, apply, repair, results, report, resume |
| `lasda_core/codegen.py` | The fixed script parts LASDA writes itself (data loading, `save_table`, `record_result`), running scripts in each language |
| `lasda_core/prompts.py` | Every prompt sent to a model, and the JSON shapes the answers must have |
| `lasda_core/selection.py` | Rules that choose the statistical model for each hypothesis from the data |
| `lasda_core/library/lasda_tests.py` and `.R` | LASDA's tested statistics library (tests, describe, explore, predict, forecast, prescribe), the same in Python and R |
| `lasda_core/charts.py` | Step 5.1: charts asked for in plain words (code model + test run + repair) |
| `lasda_core/library/lasda_dashboard.py` | The Step 5.2 Streamlit dashboard (fixed code) |
| `lasda_core/report.py` | The Word report (python-docx); pictures get alt text, tables get header rows |
| `lasda_core/spss.py` | SPSS syntax written by rules from the approved plan |
| `lasda_core/llm.py` | Talking to Ollama and the cloud APIs |
| `lasda_core/env_manager.py`, `components.py` | Installing LASDA's Python and packages on demand; detecting R, Stata, SPSS, Ollama |
| `lasda_core/analysis_info.py` | Download Analysis Info / Load Analysis Config (a Word file with every input) |
| `lasda_core/updater.py` | The helper updating itself |
| `backend/tests/` | Tests (pytest); the pipeline tests use a stand-in model, so no LLM is needed |

## What an analysis leaves on disk

```
<your data folder>/LASDA_outputs/<Name>_<date>/
  data_preparation/   prepare_data.<py|R|do|sps>, output/analysis_data.csv (cleaned data), lasda_log/
  analysis/           analysis.<py|R|do>, analysis_plan.json, output/ (tables/, figures/, results.json,
                      results_summary.csv, results.xlsx), lasda_log/ (every prompt, reply, attempt and log)
  dashboard/          dashboard.py, added/ (charts made in Step 5 + charts.json: which go into the report),
                      chart_code_<time>.py (the code of the charts you asked for)
  README.md           how to rerun everything without LASDA
  LASDA_<Name>_Analysis_<date>.docx, ..._Analysis_Info_....docx, ..._Code_....zip, ..._Replication_....zip
```

The cleaned CSV links Step 3 to Step 4, so each step can use a different language. The zips never contain the data.

## Rules the code keeps

- Every number in a report table comes from a file the code wrote. Numbers in the model's prose that match no
  computed value are highlighted.
- Model-written code that uses the shell, deletes files, uses the network, installs packages or hides errors is
  refused before it runs.
- API keys stay in the browser tab's memory and are sent only to the helper. They are never written to disk or logs.
- The model never changes approved code. Its reviews only flag problems.

## Working on it

- Run the helper from source: `cd backend && .venv/bin/python app.py` (add `--no-gui` for no window;
  `LASDA_PORT=8799` for a second copy next to the installed app).
- Tests: `cd backend && .venv/bin/python -m pytest -q` (about 3 minutes; the R tests run if R is installed).
- Release: push to `main`. `.github/workflows/build.yml` runs the tests, builds the Mac and Windows apps and
  publishes them as a GitHub release; installed helpers update themselves.
- Progress and next tasks: `TRACKER.md`. How to use LASDA: `README.md`.
