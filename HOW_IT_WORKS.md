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
                                        └─► plotly (Step 7): its plotly.js goes inside each dashboard.html
```

- **The page** has no server of its own. Everything goes through the helper at `http://localhost:8765`. The helper
  refuses requests from other websites (it checks the browser's Origin header).
- **The helper** is a desktop app (pywebview window) that CI builds with PyInstaller. It updates itself from GitHub
  releases. Its window (`helper.html`) shows Components (Ollama, Python, R, Stata, SPSS) and LLM Models.
- **Model roles.** The *code model* writes and fixes code. The *interpretation model* plans, reviews and writes the report
  text. Local mode has one model for both (two local models take turns in memory on a laptop, which is slow); cloud mode can
  use two. Step 1 recommends no model for now (development phase).

## The seven steps, and what runs in each

No step depends on another: each button checks what it needs (`ready()` in the page validates the models when first
needed; Steps 5 and 6 use a loaded file "as it is" when Step 4 was skipped, through `use_data_as_is`). The data is chosen once, in
Step 3; 4.1 says whether it is ready (default), needs preprocessing, or is data preprocessed earlier, and Step 5 uses that
(`planChoice` in the page).

| Step | You do | The helper does (main function in `lasda_core/engine.py`) |
|---|---|---|
| 1 LLM Setup | Choose models, Validate | Checks the helper, Ollama, the models and LASDA's Python; sends each model one test prompt |
| 2 Extract data (optional) | Source (Google Trends), folder, keywords with a category (`keyword | category`, or two columns of a file), settings as fields (country, period, how often within Google's limits, scale) → **Find Google's matches** (change any) → **Get the data** | `extract.py`: `clean_keywords`, `keywords_from_file`, `match` (runs `lasda_match`: Google's topic of the closest kind per keyword), `keyword_code` (extract_trends.py with the checked matches), `run`; `library/lasda_extract.py`: `closeness`, `same_name`, `_match`, `lasda_match`, `lasda_trends` (long table: keyword, category, searched_as, date, score) |
| 2 Extract data: web pages | Links (typed, or a file's column; other columns kept), what to take in words, pages per link, how to read (automatic / always in the browser) → **Try on the first 3 links** (preview; Fix it in words, or Try my changes on edited code) → **Get all the data** | `web.py`: `links_of`, `try_on_first` (probe, code model writes `extract(page)` / `next_page(page)`, try with `LASDA_WEB_TRY=3`, corrections for errors, no rows, empty or same-everywhere columns), `_try_as_is`, `run`, `browser_ready`, `install_browser` (Playwright + Chromium headless shell into ~/.lasda/browser, only when needed), `find_pages` (sitemap → file of links), `save_file` (a data file the site offers), `blocked_help` / `_blocked_sites` (what to do instead, links only); `library/lasda_web.py`: `get` (robots.txt, pauses, blocks, saved copies), `Page`, `text`, `number`, `looks_empty`, `outline`, `lasda_probe` (with `offers`: data files, feeds, API/open-data pages, terms), `lasda_links`, `lasda_web`, `lasda_sitemap`, `lasda_save_file` (both with LASDA's rules; a robot-check page counts as a block) |
| 3 Data & hypotheses | 3.1 folder and files (Data view / Variable view), 3.2 hypotheses, 3.3 insights | `profiler.py` reads each file (types, missing values, top values) and flags numbers stored as text and missing-value codes (Check your data; a fix is a line in 4.4); the model only ever sees this description |
| 4 Preprocess (optional) | Language, standard cleaning, plain-word instruction → **Refine** → check and edit the refined instruction (corrections shown apart) → **Approve** → edit code → **Apply** | `generate_prep_code` (the interpretation model plans, the code model writes, LASDA test-runs and repairs) → `apply_prep_code` (clean run, cleaned CSV, fixed data checks). **Skip** = `use_data_as_is` |
| 5 Analyse | Type of analysis (quantitative for now), language, checks, one instruction box (charts included) → **Refine** → check and edit the refined instruction, tick suggestions → **Approve** → code → edit → **Apply** | `make_plan` (the model drafts, `selection.py` rules choose each test) → `generate_code` (LASDA's tested library for known models, the model writes the rest, each piece test-run) → `apply_analysis` (clean run, results index) |
| 6 Report | Report instructions, optional template, **Write the report** | `report_from_folder`: the model reviews (it only flags) and writes the text, section by section of the template if given (`report.template_outline`, `build_template_report`); the replication zip |
| 7 Dashboard | Data, instruction → **Draft the dashboard plan** → edit/approve → code → **Build** / View / Download | `dashboard.make_plan` (model) → `normalize_plan` (checked against the data) → `write_code` (dashboard.py = CONFIG + `library/lasda_dashboard_builder.py`) → `build` (runs it: dashboard.html with plotly.js and the data inside) |

**Refine, check, approve (4.4-4.5 and 5.4-5.5).** Box 1 is the researcher's own words; **Refine my instruction**
asks the interpretation model for the plan *and* for `corrections` (what could not be done as asked, what is done
instead, why) and, in Step 5, `instruction_notes` (other requests as clear sentences). In Step 5 LASDA's rules
(`selection.apply`) then check each test; where a rule overrides the model's test that is added to the corrections too.
Box 2 is the refined instruction as plain text, written by the page from the plan (`prepToText`, `analysisText`); the
corrections are shown in their own box and never sent to the code model. Spelling-only "corrections" and the model's
commentary are filtered out (`_rewording`, `_notes` in `engine.py`). On approval:
Step 4 reads the text back into the plan's parts (`parsePrepText`, no model call); Step 5 uses the plan as it is, or,
if the text was edited, re-plans from that text with `from_text` (the model is told the text is final, no
suggestions) and asks for approval again. Code generation then gets `prompts.approved_prompt` = the approved text plus
LASDA's fixed rules (short on purpose: it goes with every code section); `analysis_prompt.txt` keeps it, and Continue
your last analysis reads it back (`approved_instruction_of`). The 5.4 box is `analysis_instructions`; the Step 6 box is
only for the report.

**See the exact prompt(s) sent to the code model (4.5, 5.5).** Read-only views built by the helper with the same calls
generation makes (`engine.prep_code_prompt`, `engine.analysis_code_prompts`; endpoints `/prep/code-prompt`,
`/analysis/code-prompts`): system message + prompt for each part the code model writes, and the library call for each
part LASDA's tested library writes (no model). Hypotheses and charts are written side by side from LASDA's header
alone, so their prompts are exact before any code exists; a model-written robustness part also gets its main test's
code (marked in the prompt). Only the date and time in the header's first comment line differ. Repair prompts (after a
failed test run) are saved in `lasda_log/prompts_and_replies.jsonl`. A test checks the shown prompts equal the sent ones.
**Edit the full prompt** turns a shown prompt into an editable system message and prompt (with a warning) and **Reset to
LASDA's prompt** restores it. Edits are sent exactly as left (`prompt_override` for 4.5, `prompt_overrides` per part for
5.5, used by `_section` and `_untested_section`); repairs keep LASDA's repair prompt; a new Refine clears the edits.

**Repairs, the same in Steps 4 and 5** (`_until_it_runs` in `engine.py`, pure helpers in `repair.py`): the code runs; if it
stops, only the top-level statement that failed (Python, R) goes to the code model with the real error line and the exact
column names, and the answer is spliced back in. Only if that does not help, or the log does not name the statement
(Stata, SPSS), is the whole part rewritten. **Tries per error** (4.6 = 5.6, one setting) counts per error: getting further
than before starts a new count. A repeated answer is not run again but asked for differently, at a higher temperature.
Column names that are clearly meant (other letter case, a name the file cuts off at 32 letters, a near-identical
spelling) are put right by LASDA without a model: in the plan when refining (listed in the corrections) and in code that
fails on them. Code that still fails is kept with its error: **Fix this error** (`repair_code` in 4.6, 4.7, 5.7;
`fix_section` in 5.6) goes on from there. Local models are always loaded with one context window (`llm.window`):
changing it makes Ollama reload the model, which is slow and can hang.

**Several data files (Step 5).** `combine.py`, no model: `arrange` finds the one file each analysis needs. Where one needs
variables from more than one file, the researcher's own text decides (`asked_for`: their words, or the refined text once they edited
it). If it asks for a merge, LASDA finds the linking column, checks it on the data and makes the merged table; if not, the analysis is
left out (`waiting`) and a warning gives the sentence to add (`how_to_ask`). A merge keeps the rows of the file with the outcome (left join, checked
`many_to_one`); a file with several rows per case is summarised (`amount_mean`, `amount_sum`, `n_purchases`); files with the same
variables can be put under each other (`source_file`). `/analysis/check-plan` redoes this on approval. The tables are in
`data_preparation/output/`, one CSV each.

**Text analysis (Step 5).** `texts.py` (rules, no model) decides from the researcher's words whether texts are to be analysed, which
column, which method and which themes; the plan's `text` items (T1, ...) run through `lasda_text` in the tested library. *Language model*:
the interpretation model of Step 1, local or cloud, drafts a codebook from up to 100 texts, codes every text in batches of 10, and codes 50 texts a second time (Cohen's kappa).
*RoBERTa*: with themes, `roberta-base-zeroshot` judges each theme for each text; for sentiment a sentiment model; without themes, texts are
grouped by meaning. *Topic model*: TF-IDF and NMF, the number of topics by coherence. *LDA*: latent Dirichlet allocation on word counts,
the same way. Each way the researcher names gets its own item (T1 LDA, T2 language model, ...). "LLM" is the interpretation model of Step 1;
in cloud mode a local model only when the words say local or name an installed model. *Own code*: any technique the researcher names, written by
the code model. The codes are kept in `analysis/text_coding/T1.json` (hashes, no texts), so the script gives the same codes again without a
model; delete the file to code anew. With a cloud model the texts of that column are sent to its provider, and 5.5 says so; the script
reads the key from the environment variable `LASDA_API_KEY` (LASDA sets it for the run only, it is never in a file). The other methods run on
the computer, and a cloud model writing the report then gets counts, not quotes. The coded texts are never in the zip.

**The LASDA library switch (5.4).** On (default): hypotheses with a library model and the descriptive, explore, predictive,
prescriptive and text items run as library calls; the code model writes the rest. Off (`use_library` false): the code model writes
every part from the plan (`section_task` with `item`), each test-run and repaired; it is kept in generation.json, so Fix this part
follows it, and in the config file.

**Packages.** `packages.py` reads the imports of the code before it runs and installs what is missing (uv for Python, CRAN for R). Well-known
packages install by themselves; others only if the researcher's instruction names them, because models sometimes invent package names.
LASDA's own packages keep their versions. Packages that send data to an online service are refused.

**Thinking (Step 1).** `llm.thinking` asks which settings a model offers (Ollama: `/api/show`; Claude: its effort levels); the
page shows a slider only then, and the choice goes with every call (`LLMConfig.think`). The default is the model's own.
Test and warm-up calls use the least. After a page reload, the page offers
**Continue your last analysis** (`resume` reads everything back from the folder; nothing runs again).

## Where things are (code)

| File | What it does |
|---|---|
| `index.html` | The whole web page (HTML, CSS, JavaScript in one file) |
| `helper.html` | The helper's own window |
| `backend/app.py` | Every endpoint the page calls (`/prep/generate`, `/analysis/apply`, `/dashboard/build`, `/assistant/ask`, ...) and the app window |
| `lasda_core/engine.py` | The steps above: generate, apply, repair, results, report, resume |
| `lasda_core/formats.py` | Every data format LASDA reads, which language can load it, files inside .zip/.tar/.gz (`data.zip/survey.csv`), and the reading helpers put into the scripts. The original archive is read; nothing is unpacked into the data folder |
| `lasda_core/codegen.py` | The fixed script parts LASDA writes itself (data loading, `save_table`, `record_result`), running scripts in each language |
| `lasda_core/prompts.py` | Every prompt sent to a model, and the JSON shapes the answers must have |
| `lasda_core/combine.py` | Several data files: which file each analysis uses, and the merges offered to the researcher |
| `lasda_core/extract.py` and `library/lasda_extract.py` | Step 2: keywords and categories, Google's matches checked before the run, the extraction script, the run (Google Trends through pytrends; never joins periods) |
| `lasda_core/bigdata.py` | Large data (from 512 MB, CSV/TSV/Parquet): free memory and disk, DuckDB's memory cap, LASDA's compact DuckDB copy of a file (`cache_file`, ~/.lasda/large, the 3 most recent kept), `make_room` (pauses the local Ollama model only when a run's declared need does not fit; `codegen.run_script` reads `# LASDA memory need:` from a script's header), `analysis_need`, `step_need` (Ask: only model/test/chart steps). Profiler `load_large` (every row: SUMMARIZE, histograms, exact missing-code counts, saved summary); header `lasda_table` (DuckDB views for Step 4 and Ask), Step 5 `usecols` + categories (`engine.plan_columns`, `_for_large`); prompts `LARGE_PREP`, ask `LARGE_ASK` |
| `lasda_core/web.py` and `library/lasda_web.py` | Step 2, web pages: the try on the first links, the code model's extraction, the run; LASDA reads every page itself (robots.txt, pauses, no logins, blocks left alone, pages kept); LASDA's browser downloaded only when a page needs it |
| `lasda_core/ask.py` | Ask your data (#ask, outside the seven steps; `chat` / `is_chat`: words-only answers with no data, or for a general question that names no table or column and asks for nothing computed, API 56): `Session` (one Python or R worker process per session (`WORKER`, `WORKER_R`: R reads code between BEGIN/END lines and writes JSON itself; charts as PNG files); one namespace like a notebook; replies with printed text, tables, charts, the variables), `setup_code` (loading written by LASDA), `ask` (short prompt: tables, shared columns, variables, earlier steps → code → run → one fix), `run_code`/`delete_step` (an earlier change replays the whole timeline in order), `unchecked_numbers` (answer numbers typed into the print call), `split_upload`/`upload` (your code: cells, chunks, `# %%` parts, run as written), `setup_code_r`, `export` (.py/.ipynb or .R/.Rmd, checked by a fresh run) |
| `lasda_core/texts.py` | Text analysis: when it is asked for, the column, method and themes |
| `lasda_core/packages.py` | Extra packages: found in the code, downloaded before it runs |
| `lasda_core/selection.py` | Rules that choose the statistical model for each hypothesis from the data (and read its options: squared terms, reference group, one group vs the rest) |
| `lasda_core/process_models.py` | Mediation and moderation in the plan: the structure of a hypothesis (mediators, links, the paths W and Z change) and Hayes' PROCESS model number; the library (`_process` in lasda_tests.py and .R) runs it with its own copy of the table |
| `lasda_core/assumptions.py` | The assumptions of each method (fixed list, plain words): fills the plan's Assumptions field, and turns the library's `<id>_checks` table (each row tagged with the assumption it tests) into the Assumption checks section: Pass, Fail, Not testable, Not needed, with what a failure means and how to fix it |
| `lasda_core/wording.py` | Checks that each planned test answers what its hypothesis says (curved effects, one group vs the rest, a named reference group, controls kept per hypothesis); puts clear cases right when the plan is drafted and lists them, warns about the rest |
| `lasda_core/library/lasda_tests.py` and `.R` | LASDA's tested statistics library (tests, describe, explore, predict, forecast, prescribe), the same in Python and R |
| `lasda_core/dashboard.py` | Step 7: dashboard plan, checks, dashboard.py, build |
| `lasda_core/library/lasda_dashboard_builder.py` | The fixed dashboard builder (writes dashboard.html; filters and charts in JavaScript with plotly.js) |
| `lasda_core/report.py` | The Word report (python-docx); pictures get alt text, tables get header rows |
| `lasda_core/spss.py` | SPSS syntax written by rules from the approved plan |
| `lasda_core/llm.py` | Talking to Ollama and the cloud APIs |
| `lasda_core/env_manager.py`, `components.py` | Installing LASDA's Python and packages on demand; detecting R, Stata, SPSS, Ollama |
| `lasda_core/analysis_info.py` | Download Config / Load Config (a Word file with every input) |
| `lasda_core/updater.py` | The helper updating itself |
| `lasda_core/assistant.py` | Bunny, the help chat on the page (the rabbit at the bottom right): finds the relevant parts of these docs, the page and the code, and answers with the interpretation model |
| `backend/tests/` | Tests (pytest); the pipeline tests use a stand-in model, so no LLM is needed |

## What an analysis leaves on disk

```
<your data folder>/LASDA_outputs/<Name>_<date>/
  data_preparation/   prepare_data.<py|R|do|sps>, output/analysis_data.csv (cleaned data), lasda_log/
  analysis/           analysis.<py|R|do>, analysis_plan.json, output/ (tables/, figures/, results.json,
                      results_summary.csv, results.xlsx), lasda_log/ (every prompt, reply, attempt and log)
  dashboard/          dashboard.py (the plan + LASDA's builder), dashboard.html (the dashboard), the download zip
  README.md           how to rerun everything without LASDA
  LASDA_<Name>_Analysis_<date>.docx, ..._Analysis_Info_....docx, ..._Code_....zip, ..._Replication_....zip
```

The cleaned CSV links Step 4 to Step 5, so each step can use a different language. The zips never contain the data.

## Rules the code keeps

- Every number in a report table comes from a file the code wrote. Numbers in the model's prose that match no
  computed value are highlighted.
- Model-written code that uses the shell, deletes files, uses the network, installs packages or hides errors is
  refused before it runs.
- API keys stay in the browser tab's memory and are sent only to the helper. They are never written to disk or logs.
- The model never changes approved code. Its reviews only flag problems.

## Common problems

- **Is my data sent anywhere?** With local models (Ollama) nothing leaves the computer. With a cloud model the
  provider sees the description of the data (variable names, types, summaries), your hypotheses and instructions,
  and five example rows per file unless you switch off "Show the model five example rows per file" in Step 3 (on by default; Ask your data follows it too); never the data files. If you ask for themes in a text column, the cloud model reads the texts of that column
  (5.5 says so before you approve; RoBERTa and the topic model keep them on your computer). The code runs on
  your computer, in LASDA's own Python (or R, Stata, SPSS). API keys are never saved.
- **A button answers "not found", or a step says "Your LASDA Helper is older than this page"**: the page (the
  website) is newer than the LASDA Helper app on the computer. Click **Update the helper now** in the banner at the
  top of the page, or quit and reopen the LASDA Helper; it also updates itself as soon as nothing is running.
- **The Mac download says "LASDA Helper is damaged and can't be opened"**: the file is fine; macOS says this about
  apps without a paid Apple developer signature. Click Cancel (not Move to Trash), then run in Terminal
  `xattr -dr com.apple.quarantine ~/Downloads/LASDA\ Helper.app` and open it again (the opening tip in Step 1.1).
- **Which data files can LASDA read? My file is not in the list**: CSV, TSV, text, Excel (.xlsx, .xls, .xlsm), .ods, Stata
  .dta, SPSS .sav/.zsav/.por, SAS .sas7bdat/.xpt, R .rds/.RData, JSON, Parquet, Feather, also inside .zip, .tar, .tar.gz and
  .gz. Not .rar, .7z or password-protected archives: unpack those first (the list says which and why). Of an Excel
  workbook the first sheet is read; choose another under Sheet in the Preview and tick Use this sheet in the analysis. Python reads every format, R most; Stata and SPSS code cannot look inside
  archives: choose Python in 4.2, Step 5 can still use any language.
- **My zip has several CSV files**: each file inside is its own row in 3.1, by name (`data.zip/survey.csv`). Tick the ones
  to use. All ticked files go to Step 5, each as its own file.
- **Does LASDA merge my files?** Only if your instruction says so (5.4), e.g. "Merge purchases.csv into customers.csv by
  customer_id". Without that, an analysis that needs both files is left out and 5.5 tells you what to write. You can also
  merge and clean files in Step 4. With Stata, merge in Step 4.
- **Can LASDA find themes in comments or open answers?** Yes, in Step 5 under Quantitative: write in 5.4 e.g. "Find the main themes in
  the column comment, coded by a language model, and compare them by plan", "Code the comments with RoBERTa. Themes: price, delivery" or
  "Sentiment of the reviews". It runs in Python. The model you chose in Step 1 reads the texts: a local one on your computer, a cloud one at its
  provider. The first use of RoBERTa downloads about 1 GB (packages and model).
- **Can the code use other packages?** Yes. LASDA downloads well-known Python and R packages when the code needs them; for a less known one,
  name it in your instruction.
- **How do I save my inputs and go on later?** Click Download Config (bottom right of Steps 4 to 7): a Word file with everything you
  entered, the refined instructions and edited prompts included. Load Config in Step 3 fills it all in again.
- **Can I trust the results?** Language models can make mistakes. You are responsible for testing the code and checking
  the results and the report before you share or rely on them.
- **"Cannot reach the LASDA Helper"**: the app is not running. Open the LASDA Helper (Step 1.1). On a Mac, the
  first time it may need the Terminal command in the opening tip. If the browser blocks the page from talking to it
  (Safari can), open http://localhost:8765 instead: the same page, served by the helper.
- **Validate setup shows a red check**: the check says what is missing. Ollama or R: install them in the LASDA
  Helper (Components). A model: install it in the LASDA Helper (LLM Models). A cloud model: paste the API key again
  (keys are never saved) and click Load models.
- **A step fails while writing code**: click **Fix this error** (4.6, 4.7, 5.6, 5.7), or edit the code and
  click Apply. Small local models fail more often; a larger model (or a cloud model) fixes most of it.
- **The plan uses wrong variables or misses what you asked**: edit the plan in 4.5 or 5.5 before approving, or make
  the instruction (4.4, 5.4) more specific and draft again.
- **SPSS**: LASDA runs SPSS syntax only when SPSS Statistics is installed; otherwise it writes the syntax for you to
  run. Analyses in "SPSS" run in LASDA's Python and add an SPSS syntax file.
- **Stata or R not found**: install them, or give the Stata program path in 5.2 (or 4.2).
- **Nothing happens after a reload**: reloading starts an empty page (after asking). Everything LASDA made stays in
  the analysis folder; Step 6's "Use a results folder" writes a report from it again.

## Working on it

- Run the helper from source: `cd backend && .venv/bin/python app.py` (add `--no-gui` for no window;
  `LASDA_PORT=8799` for a second copy next to the installed app).
- Tests: `cd backend && .venv/bin/python -m pytest -q` (about 3 minutes; the R tests run if R is installed).
- Release: push to `main`. `.github/workflows/build.yml` runs the tests, builds the Mac and Windows apps and
  publishes them as a GitHub release; installed helpers update themselves.
- Progress and next tasks: `TRACKER.md`. How to use LASDA: `README.md`.
