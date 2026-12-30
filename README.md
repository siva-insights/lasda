# LASDA: LLM Assisted Systematic Data Analysis

LASDA turns a folder of data and a list of hypotheses into a Word report and a replication package in Python, R,
SPSS or Stata. It works with local LLMs through Ollama, so the data never leaves your computer, or with cloud models
(Claude, OpenAI, Gemini, OpenRouter) and your own API key, which see the description of the data with five example rows per file
(switch them off in Step 3 for more privacy), and a text column only if you ask for themes in it.

**Live page:** https://siva-insights.github.io/lasda/ (the page also opens at http://localhost:8765 when the helper runs)

## Getting started

1. Download and open the **LASDA Helper** app (links in Step 1 of the page). It must be running while you use LASDA.
2. Open the page (https://siva-insights.github.io/lasda/, or http://localhost:8765). Step 1: choose **Local** (free,
   offline, private; install a model in the helper app's LLM Models) or **Cloud** (paste your API key), then click
   **Validate setup**. If a model can think before it answers, a small **Thinking** slider under it turns that off or on, or
   sets how much (models without this setting show no slider).
   No data file yet? Step 2 extracts it for you (Google Trends, or web pages).
3. Step 3: name the analysis, point LASDA at the folder with your data, preview the files and tick the ones to use;
   write your hypotheses or questions and tick the insights you need.
4. Steps 4 to 7: preprocess the data (or use it as it is), approve the analysis plan and run it, write the report,
   and build an interactive dashboard. Each step's **?** explains its options.
5. Stuck? Click **Bunny**, the rabbit at the bottom right of the page: LASDA's help chat answers from LASDA's own
   guide and code.

## The LASDA Helper app

The helper is a small app with its own window (same design and logo as the page). It shows that it is open and
running, what it is doing, its components (Ollama, which it starts by itself; LASDA's own Python, which it installs
by itself once, about 290 MB; R; Stata) and your local models: install any Ollama model by name, and delete it. It checks GitHub for new builds and, unless switched off, updates
itself when no analysis is running (as the OLSEDG Helper does); the page shows the update status at the top right.

## How it works

1. **LLM Setup.** Install the LASDA Helper and choose local or cloud. **Local:** one model on your computer does every step
   (refines your instructions, writes and fixes the code, codes texts, writes the report). **Cloud:** a **code model** (writes and
   fixes code) and an **interpretation model** (plans, reviews and interprets). A model never changes approved code; it only flags
   problems. Click Validate setup.
2. **Extract data** (optional). For data you cannot download yourself: **Google Trends** or **web pages**. Choose the folder for the data,
   then give the **keywords and their category**, one per line as `Nokia | company` (or two columns of a file in that folder:
   keyword and category). A category (company, product, brand, person, place, disease, or a word of your own) means Google's
   topic of that kind (the company Nokia, not the word); if Google has none of that kind, the closest related kind of the same
   name; no category means the words as typed (Google's "search term"). **Settings** are plain fields: country, from and to, how often (daily, weekly,
   monthly, yearly; Google gives daily data for periods up to 9 months and weekly up to 5 years, and LASDA never joins shorter
   periods together, because the pieces would not be on one scale), and each keyword on its own scale or all on one scale
   with an anchor. **Find Google's matches** looks up each keyword's topic (a few seconds each) and shows them, so you can
   change a wrong one before the long run → **Get the data**. LASDA waits 1 to 2 minutes between requests, longer if Google
   asks it to slow down, keeps what it already has, and goes on where it stopped when you click Run again. The data file has
   one row per keyword and date (keyword, category, search_term_used_by_google, category_used_by_google, date, score,
   result); a keyword Google has no data for (too few searches) still gets one row, with the reason in result. It goes
   into your folder with a terms table
   (what was searched for each keyword and how it was matched) and the code; **Use in Step 3** opens it there.
   **Web pages**: give the links (one per line, or a file in the folder with a column of links; its other columns, such as an
   ID, are kept in every row of that link) and say in words what to take from each page and what one row is, e.g. "each
   review's date, score and text; one row per review". Pages per link: LASDA follows the page's Next link up to that many
   pages. **Try on the first 3 links**: LASDA opens the first page, the code model writes the code that takes the values out of
   it, and LASDA tries it and shows the rows (a column that is empty everywhere, or the same on every page, gets one more look
   by the model). Something wrong? Say what and click **Fix it**, or change the code yourself and click **Try my changes**
   (run as it is, without the model). Then **Get all the data**: one table with the link's own columns, what was taken, the
   page's address and when it was read, plus a list of the pages that could not be read and why. LASDA reads every page itself
   (the model's code only looks at a page LASDA already has, and cannot go online): public pages only, each site's robots.txt
   followed, 3 to 6 seconds between pages of one site (longer if the site asks), its own name in every request, no logins,
   and a site that blocks automatic reading (an error, or a robot check, also one that runs in the browser) is left alone,
   never got around. Which sites you read, and whether you may collect and use their data, is your decision and your
   responsibility: check each site's terms of use, data protection law and your study's ethics rules. Each page read is kept next to the code, so running it again gives the same data. No list of links? **Find the pages in the site's sitemap** (2.3) saves the site's page addresses (only those containing a word, if you like) as a file of links. When the first page shows data the site publishes itself (a data file, a feed, an API page), the try lists it, and a data file can be saved to your folder in one click. A site that does not allow automated reading gets a short list of what you can do instead (its own data or API, asking the site, other sources). Some sites fill in
   their content a moment after the page arrives: those need **LASDA's browser**, a one-time download of about 150 MB (about
   400 MB unpacked) into LASDA's own folder, offered only when a page needs it (or choose "Always in LASDA's browser").
3. **Data & hypotheses.** 3.1 *Select data*: name the analysis, point LASDA at a folder; it lists every data file it can read:
   CSV, TSV and text, Excel (.xlsx, .xls, .xlsm; every sheet, see Preview), OpenDocument (.ods), Stata (.dta), SPSS (.sav, .zsav, .por), SAS
   (.sas7bdat, .xpt), R (.rds, .RData), JSON, Parquet and Feather, also inside .zip, .tar(.gz) and .gz files; each file has a **Data view**
   (the first 500 rows, header fixed while scrolling) and a **Variable view** (types, missing values, summaries). The
   model sees only the variable description and five example rows per file (on by default; switch them off for more
   privacy with a cloud model); never the data files. **Check your data** lists possible problems in the files you
   ticked: numbers stored as text ("1,250", "45%", or a few words such as "unknown" in a number column) and codes that
   look like missing answers (-99, 999, 9 on a 1-5 scale, or a value labelled "Don't know"). Nothing changes by itself:
   **Add the fix to Step 4** writes one line into the preprocessing instruction (4.4) and sets 4.1 to Needs
   preprocessing, where you check, edit or delete it.
   3.2 *Hypotheses and questions*: what you want to know; each hypothesis becomes a formal test, questions guide the
   other analyses, and the report quotes them word for word. 3.3 *What insights do you need*: Explore patterns,
   Descriptive, Diagnostic, Predictive, Prescriptive; ticked kinds are planned in Step 5, others only suggested.
4. **Preprocess the data.** 4.1 *Is your data ready to analyse?* is a dropdown. **Ready to analyse** (the default): the file
   ticked in Step 3 goes to Step 5 as it is; several files all go to Step 5, each as its own file. Data you preprocessed earlier in
   LASDA is listed there too. **Needs preprocessing** opens: 4.2 the preprocessing code language (Python, R, Stata, SPSS), 4.3 standard cleaning,
   4.4 your instruction in plain words → **Refine my instruction**: the model checks it against your files, fixes the
   wording, uses the exact variable names and corrects what cannot be done as asked; 4.5 **Check the refined
   instruction**: one editable text, one step per line, that the code is written from, with what the model changed and
   why in a separate box (never sent to the code model) → **Approve & generate code**, 4.6 the code (LASDA test-runs and repairs it; you can edit it), 4.7 **Apply the preprocessing code** →
   View / Download Preprocessed Data. LASDA's fixed checks flag values that collapsed to one, heavy missingness,
   look-alike labels and extreme values; when code stops with an error, **Fix this error** sends only the line
   that failed to the code model (with the real error and the exact column names) and puts the answer back in place.
5. **Analyse.** **Several files:** write what you want with the variables of any of them. LASDA merges files only if your
   instruction says so, e.g. "Merge purchases.csv into customers.csv by customer_id": it then does the merge, with the code in
   the script. If an analysis needs variables from two files and you did not ask for a merge, it is left out and 5.5 tells you
   the sentence to add, with how many rows would match.
   **Themes in texts:** say so in 5.4, e.g. "Find the main themes in the column comment and compare them by plan", "Code the
   comments with RoBERTa. Themes: price, delivery, staff" or "Sentiment of the reviews". LASDA codes every text
   (with your interpretation model, local or cloud, an LDA topic model, a RoBERTa classifier or a topic model; name another technique, e.g. BERTopic, and the code model writes
   it) and gives the themes, how common they are, typical quotes, group comparisons and checks of the coding, with code that gives
   the same codes when run again. Read a sample of `t1_coded_texts.csv` before you rely on them. Name two ways ("with LDA, and also with a local LLM")
   and you get both, side by side. In cloud mode "LLM" means the cloud model; a model on your computer only if you say "local"
   or name it ("gemma4:e2b"). Text analysis runs in Python.
   **Packages:** if the code needs another well-known Python or R package, LASDA downloads it; a less known one if you name it.
   **Use the LASDA library** (5.4, on by default): LASDA's own tested code runs the common analyses; the code model writes only
   what the library cannot do. Switch it off and the code model writes every part (LASDA still runs and checks it).
   5.1 the type of analysis (Quantitative; Qualitative comes later). The data comes from Steps 3 and 4, and 5.1
   names it. Choose the analysis language (Python, R, SPSS or Stata; it can differ from the preprocessing language:
   the cleaned dataset links the two). 5.4 **Your instruction**: anything else the analysis should do, charts included
   (hypotheses, kinds of analysis, checks and settings are added for you) → **Refine my instruction**: the model checks
   it all against the data (e.g. ANOVA asked for a yes/no outcome becomes logistic regression) and LASDA's rules check
   each test; 5.5 **Check the refined instruction**: one editable text, one line per analysis, that the code is written
   from; what was changed and why sits in a separate box; the model's extra ideas are tick boxes. LASDA also checks that
   each test answers what its hypothesis says: a curved effect ("diminishing", "levels off", "U-shaped") gets a squared
   term, "CS vs the other majors" compares that one group with the rest, "compared with Arts" makes Arts the reference
   group, and a control you named for one hypothesis is not copied into the others. These changes are listed in the box;
   what LASDA cannot settle (an effect said to differ by something without a moderator, a variable the hypothesis names but
   the test leaves out, a test no library model fits) is under **Check before approving**. Each hypothesis's details
   have the fields **Curved effect**, **Reference group** and **One group vs the rest** (as variable=group) to set them
   yourself. Edit the text if you
   like (LASDA then turns your text into the plan again before any code), then **Approve & generate code**: the code model writes and test-runs each analysis (LASDA's
   tested library for the common models), and the interpretation model checks it against the plan. Edit the code if
   you like, then **Fix this error** on a part that stopped repairs only the line that failed, and **Fix this part** changes a working part in your own words (**Tries per error**, in 4.6 and 5.6, sets how often the model may try); **Apply the code & produce results**: every table and figure, `results.json` (an index of every
   analysis with its key numbers, tables, figures and checks), `results_summary.csv` and `results.xlsx`. Each test says
   how many rows it used ("308 of 320") and, in the report, why the others were left out (missing values per variable).
   **Assumptions:** each hypothesis's details list the assumptions of its method, filled in by LASDA from a fixed list (not
   by a model; your own text stays). After the run, **Assumption checks** under the results (and in the report) gives each
   one as Pass, Fail, Not testable (for example "each row is a separate case", which depends on how the data were collected)
   or Not needed, with the check and its numbers; for a failure, what it means and how to fix it. Robustness checks are
   separate: they re-run the analysis another way to see if the conclusion holds.
   **Mediation and moderation:** say it in the hypothesis ("works through trust", "stronger for women", "through trust and
   then loyalty") or name a model ("PROCESS model 7"). LASDA runs every current PROCESS model (Hayes: 1-22, 28, 29, 58-73, 75,
   76, 80-92) and paths of your own: any number of mediators in parallel or in series, up to two moderators on any path (and
   interacting), a predictor or moderator with several groups, and a yes/no outcome (logistic). It reports the indirect effects
   with 5,000-sample bootstrap intervals (decided on the interval), the index of moderated mediation, the effect at low,
   middle and high values of a moderator and the Johnson-Neyman values, in Python and R with the same numbers (checked
   against pyprocessmacro). Each hypothesis's details show the mediators, how they are linked and the paths each moderator
   changes (a: predictor to mediator, b: mediator to outcome, c: direct effect, d: mediator to mediator); LASDA names the
   PROCESS model they make. SPSS users get the matching PROCESS macro line.
   **Prescriptive** items take levers (numbers you can change), controls (other causes of the outcome), what-if
   scenarios (`price -10%`, `staff +2`, `budget =3`) and optionally a budget with costs per unit and allowed changes.
   LASDA fits a regression, predicts every case under each scenario (bootstrap 95% CIs), spends the budget where it
   buys the most, and checks the causal assumption you accepted, missing controls, weak lever effects, extrapolation
   beyond the observed values, curved effects and whether resampled data pick the same lever.
6. **Report.** Add report instructions and, if you like, a **report template** (a Word .docx or a .md/.txt outline).
   With a template, the report follows its structure: its headings in order, each written about your results in
   the kind of content and sentences the template shows, with figures and tables placed where they fit. Without
   one, LASDA's standard report. Either way: numbers in the text that match no computed value are highlighted, and
   the review, the approved plan and the reproducibility notes close the report.
7. **Interactive dashboard.** 7.1 the data from Step 3 or 4 (with several files, choose the one to show), 7.2 say what it should show, 7.3 review and edit the build plan
   (charts, filters, key numbers), 7.4 LASDA writes `dashboard.py` from it (the plan as a CONFIG block plus LASDA's
   drawing code; editable), 7.5 **Build the dashboard** → `dashboard.html`: one file that opens in any browser and
   works offline, with filters, key numbers, charts and "the numbers behind this chart" tables. The data is inside
   the file, so share it only with people who may see the data. **Download Dashboard** gives both files.

Charts for the report go in Step 5: **Charts you want** (5.4) become plan items C1, C2, ... (5.5) that the code model
draws with the analysis.

**No step depends on another.** Start where you need to: preprocess data only (Steps 3-4), analyse a file as it is (Steps
3 and 5), or chart a file straight away (Steps 3 and 7). A cleaned file you already have: tick it in Step 3 and leave 4.1
on **Ready to analyse**. Each button checks what it needs: the models are validated
when first needed, and a file you have not cleaned is used as it is.

### Language

The globe menu at the top right (also in Ask your data) sets the language the model answers in: Ask your data's
answers, step titles and explanations, Bunny's answers and the report's text. You can type your questions, hypotheses
and instructions in it too. LASDA's buttons, labels and report headings stay in English for now. Offered (by number of
speakers): English, Chinese, Spanish, Arabic, French, Portuguese, Russian, Indonesian, German, Japanese, Vietnamese,
Turkish, Korean, Persian, Italian, Polish and Dutch: the languages in which the default local model (qwen2.5-coder:7b)
wrote correct, fluent answers in LASDA's test (the same question typed in each language, real code run on real data,
then explained). Hindi, Bengali, Urdu, Marathi, Telugu, Tamil, Swahili, Filipino and Thai were tested and left out
for now. Numbers are checked against the computed results in any script; charts show Chinese, Japanese, Korean and
Thai text with a font the computer has; with Arabic or Persian the charts' labels stay in English (charts cannot shape
right-to-left text). The answers are marked with their language and direction for screen readers.

### Ask your data

**Ask your data** (next to Cite this tool) opens a page of its own for interactive analysis: the chat on the left, the
results on the right, the code in a third pane (**View code**). Choose the data with **+** (the files from Step 3, or a
file of your own; several files load as separate tables and are joined only when you ask), then ask in plain words and
press Enter. The model writes a few lines of Python, the helper runs them in a session that keeps the data and every
variable made so far, and each question becomes a numbered step with its table, chart and a one-sentence answer. It also works as a plain chat, with or without data: with no data the chosen model answers in words (and says when a question needs your data); with data, a general question ("what is a mixed model?") is answered in words and nothing runs, while a question about the data is analysed as above.
- **Run: Auto** runs the code at once; **Manual** shows it first and waits for **Run**. A failed run gets one fix from
  the real error. Code you edit yourself runs exactly as written; editing or deleting a step runs the later ones again.
- **Why and what it means:** each step shows the reason the model gave for its method ("Why this method: Welch t-test,
  two groups whose spread differs"). Ask "why did you use this test?", "what does this mean?" or "does this prove…?",
  or click **Explain** on a step: the same model answers in plain words from that step's code and results (why the
  method fits, what the result means, what it cannot show), no code runs and nothing is added to the script. Numbers in
  the explanation that the step did not compute are flagged; a failed step is explained by its error only.
- Numbers in the answer that the code did not compute are flagged. **Retry** asks again with the model chosen now; the
  model and its reasoning level can be changed by clicking its name.
- **Download** (in the code pane) gives one clean script, `.py` or `.ipynb`: the setup, then the numbered steps. LASDA
  first runs it again from the start and tells you if any result differs. Only the code is kept, no outputs.
- **Python or R**, chosen in the chat box before the first step (R needs R installed); the download is `.py`/`.ipynb`
  or `.R`/`.Rmd`.
- **Your own code**: the upload button (right end of the chat box) runs a `.py`/`.ipynb` (Python) or `.R`/`.Rmd` (R)
  file as written, split into steps at notebook cells, R Markdown chunks or `# %%` markers. In Auto it runs at once and
  stops at the first part that fails; in Manual the parts wait for **Run**. It may read files; it may not delete files,
  go online or start programs, as in all LASDA code.
- It stays light: the model gets the column names and the question, not the data (sample rows only with a local
  model), and writes plain code.

How LASDA is built (the parts, which file does what, the folders it writes): see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

Each analysis gets one folder in `LASDA_outputs/`: `data_preparation/` (the preprocessing code and the cleaned data),
`analysis/` (the analysis code, `output/` with the results), the Word report, the Analysis Info and the zips.

### Large data files

A data file of several gigabytes works on an ordinary laptop, and every row is used. From 512 MB, a CSV, TSV or Parquet
file is read with DuckDB, which works through it piece by piece and parks what does not fit under its memory cap on the
disk, instead of loading it all into memory:

- Step 3 checks every row (counts, missing values, averages, categories, codes such as -99) and keeps a compact copy of
  the file in LASDA's own folder, so the next look, Step 4 and Ask your data open it at once.
- Step 4 prepares it in Python with DuckDB: the code model writes the cleaning in SQL, and the cleaned data is written
  piece by piece.
- Step 5 loads all the rows of the cleaned data, but only the columns the plan uses, with text labels stored as categories.
- Ask your data answers with SQL over the whole table and pulls only the columns a model or chart needs.
- Before a data run, LASDA compares the memory it needs with what is free. Only if it does not fit does it pause the
  local model (it loads again for the next step, in 10 to 20 seconds); small data never waits.

Keep free disk space of about twice the file's size. Large data is prepared and analysed in Python (or SPSS for the
analysis). Measured on a 5 GB file with 63 million rows on an 18 GB Mac: Step 3 about 3 minutes the first time (under a
second after), peak memory 4 GB; Step 4's cleaning 1.7 GB; a one-way ANOVA with its robustness checks on 40 million rows
7.5 GB.

### Saving and reusing an analysis

Give each analysis a name in Step 3. Outputs are named after it, e.g. `LASDA_ABC_Analysis_2026-12-18_0930.docx`,
`LASDA_ABC_Analysis_Info_2026-12-18_0930.docx` and `LASDA_ABC_Replication_2026-12-18_0930.zip`.
**Download Config** (bottom right of Steps 4 to 7) writes everything you entered so far to a Word file: models, data, hypotheses, all
instructions, the refined instructions (4.5, 5.5), prompts you edited, the analysis plan, the report template and the dashboard
plan; empty boxes are left out, and API keys are never in it. **Load Config** (Step 3) fills all of it in again, also after you edit
the file in Word. Every report comes with such a file too (Analysis Info).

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

**macOS note:** the prebuilt app is not signed with a paid Apple developer certificate, so macOS may say it "is
damaged and can't be opened" or that Apple "could not verify" it. The file is fine: click Cancel (not Move to Trash)
and run `xattr -dr com.apple.quarantine "LASDA Helper.app"`.

## Layout

| Path | What it is |
|---|---|
| `index.html` | The page (Steps 1 to 7) |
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

Mariappan, S. S. (2026). LASDA: LLM assisted systematic data analysis (Version 0.1.0) [Computer software].
https://github.com/siva-insights/lasda

BibTeX and other formats: use **Cite this repository** on the GitHub page (from [CITATION.cff](CITATION.cff)) or
**Cite this tool** on the LASDA page.

## License

MIT. See [LICENSE](LICENSE).

## Authors

- Siva Shanmugam Mariappan ([ORCID 0000-0001-8200-3579](https://orcid.org/0000-0001-8200-3579)), The University of Texas at San Antonio
