# LASDA work tracker

Read this first when work resumes ("continue"). Update it after every block of work and commit it with the code.

Last updated: 2026-12-29 (large data with DuckDB: every row used, model paused only when needed; tested on a 5 GB file)

## Where things stand

LASDA is live at https://siva-insights.github.io/lasda/ with the LASDA Helper app (Mac + Windows) built by CI as
GitHub releases `build-<n>` (the helper updates itself from them, checked hourly). Six steps (see HOW_IT_WORKS.md):

1. **LLM Setup**: code model + interpretation model (local Ollama or cloud key), Validate setup (✓✓ when done).
2. **Data & hypotheses**: 2.1 name, folder, files (Preview / Use, select all, variable search), 2.2 hypotheses and
   questions, 2.3 insights wanted.
3. **Preprocess data**: 3.1 dropdown ready (default) / needs preprocessing / earlier data, 3.2 language, 3.3 standard cleaning, 3.4 instruction ->
   Draft the preprocessing plan, 3.5 review/approve, 3.6 code, 3.7 Apply / View / Download Preprocessed Data.
4. **Analyse**: 4.1 type of analysis (data comes from Steps 2-3), 4.2 language, 4.3 robustness, 4.4 instruction + charts wanted, 4.5 review/approve plan,
   4.6 code (Fix this part), 4.7 Apply / View Results / Download Results (workbook includes a figures sheet).
5. **Report**: instructions and an optional template (.docx/.md/.txt headings) -> Word report + replication zip.
6. **Interactive dashboard**: 6.1 data (from Steps 2-3), 6.2 instruction, 6.3 plan, 6.4 dashboard.py, 6.5 Build / View / Download
   (one offline dashboard.html with plotly.js inside).

Plus **Bunny**, the help chat (an animated rabbit at the bottom right of the page): answers questions from LASDA's own docs and code.

Folder per analysis: `LASDA_outputs/<Name>_<date>/` with `data_preparation/`, `analysis/`, `dashboard/`, README.md,
report, Info, zips (folder names unchanged by the Preprocess wording).

## Next: Step 2, Extract data (agreed with Siva, building)

- Siva: a new Step 2 after LLM Setup, for people who cannot get data out of a source themselves. First two sources: **Google Trends**
  and **a web page** ("the user gives the URL and the command, and our tool writes the code"). Siva will share an earlier web
  scraping project; Google Trends follows Siva's ~/Desktop/ra_task notebook (pytrends, weekly, topic or exact term, 4 + anchor for
  one scale, 3-6 min between requests, long waits after 429, resume). No VPN, proxy or user-agent rotation (blocked anyway, and
  against Google's terms).
- Done: `library/lasda_extract.py` `lasda_trends` (terms or topics, own or one scale with an anchor, pauses, 429 cooldown kept in a
  file, resume from saved requests, terms table) and tests/test_extract.py (a stand-in for Google). One live request works (Nokia, US,
  2021-2024: 210 weeks, 3 s). pytrends installs on first use.
- Built (Siva's answers): pauses start at 1-2 min and double after a 429 or a failed request (kept after a restart); the user pastes
  or browses to the folder and the data goes there; the time is shown before the run and live after each request. Step 2 on the
  page: 2.1 source, 2.2 folder, 2.3 terms (typed or a file column), 2.4 request → Refine, 2.5 settings + time, 2.6 code and Run
  (Stop, Continue), Use in Step 3. All later steps moved up by one (ids, sub-numbers, messages, docs). API_LEVEL = 45.
- Checked live: NOKIA CORP and BLACKBERRY LTD as companies, US 2021-2024: 17 s with short pauses; NOKIA CORP = Nokia (Telecommunications
  company), 4 on 2020-12-27 as in Siva's notebook. Topic choice: the first suggestion of the kind asked for, in Google's order (an exact
  name match was a rare entity without data).
- Siva: not every user wants companies. Topics now take Google's first (most searched) topic unless a kind is named (company,
  disease, person, ...): a "Kind of topic" field in 2.5; the model fills it only with a kind the researcher wrote.
- Open: Step 2 is not yet in Download / Load Config. Web pages: built 2026-12-29 (section at the end).

## Done in the last block (local model comparison)

- Siva asked which local model is best, and whether one light model can do it all (two models on a laptop take turns in memory).
  Compared the five installed models, each alone in both roles (refine with traps, own code with the library off, report sentences),
  on 400 made-up customers. Results in the reply of 2026-12-23; one dataset, one run each.
- Found and fixed on the way: thinking models (Qwen3.5:9b) spent the whole 6,000-token reply on thinking and gave nothing back: thinking
  models get 32,000 more, thinking loops are stopped, and a plain message if it still runs out. The header now imports sm and smf (the
  prompt names smf). A yes/no text outcome must be made 0/1 before a logistic model (rule in the prompt). save_table takes a fitted
  model or its summary. The error line was read inside a header helper (save_table), so LASDA said "before this part" and gave up:
  it now takes the line that called it.
- Siva decided: local mode has ONE model for every step (Step 1 shows one dropdown, "Model"); no model recommendations anywhere for
  now (page and helper window), "we are in the development phase, we don't want to hurry". Cloud keeps two dropdowns. 193 tests.

## Block before (Windows: model list, Browse)

- Siva tested on Windows: the installed models showed late, and the page "got stuck" on Browse.
  Model list: the helper asked Ollama at "localhost" (Windows tries IPv6 first and waits about 2 s per call) and twice per model, one after
  another. Now 127.0.0.1, one /api/show per model (kept), all at once: 6 models with a 1.5 s answer each, 18 s -> 1.5 s.
  Browse: the PowerShell folder dialog could open behind the browser while the page waited without a word. Now its owner is a shown,
  invisible, always-on-top window, the page says where to look, and the path comes back as UTF-8. Not yet checked on Windows by me.
- Siva: switch "Use the LASDA library for common analyses" in 4.4 (on by default, with ?). Off: the code model writes every part,
  including descriptive, explore, predictive, prescriptive and text items (also in Stata then). 186 tests.
- Siva: "topics with LDA, and also with a local LLM": each way named is its own text item (T1, T2), side by side. LDA is now in the library
  (method "lda"; written by the code model it gave a raw word-weight grid). In cloud mode "LLM" = the cloud model; local only if the words
  say local or name an installed model (Siva). Real run (gemma4:e2b): both in 49 s. 192 tests.
- A local model named for the text coding but not installed is now said in the corrections box (was silently the Step 1 model).
- Siva: "Find data files" removed. A pasted or typed folder path is read on paste, Enter or leaving the box (each folder once).
- Seen once: two forecast tests crashed (signal 11) when all test files ran at the same time; they pass alone. Watch it.

## Block before (themes in texts, extra packages)

- Siva: the prompts said "do not install anything". Now: import what the task needs, LASDA downloads the relevant package (Python, R; Stata
  `ssc install`). Well-known ones by themselves, others only if named in the instruction; core packages stay pinned (`packages.py`).
- Siva: themes in texts under Quantitative, same steps, replicable code: `text` items T1.. (`texts.py`, `lasda_text`): local language model,
  RoBERTa, topic model, or own code (BERTopic, ...). 4.1 Qualitative stays "coming later" (interviews, documents).
- Checked with real models on 158 made-up comments with 4 known themes: gemma4:e2b refine 11 s, coding about 40 s, report 12 s, kappa 0.72;
  roberta-base-zeroshot precision 0.98 to 1.00, recall 0.84 to 0.87; BERTopic by qwen2.5-coder:7b 143 s with downloads.
- Learned: small models loop on nested JSON lists (blanks until cut off): one key per text.
- Also: "Also:" lines and charts the user did not ask for are dropped or only suggested; a chart or text part that filters the data works on
  its own copy; free-text values are no longer in the data description unless example rows are allowed. API_LEVEL = 44. 185 tests.
- Siva decided (2026-12-21): no separate route for hand-corrected codes (t1_coded_texts.csv); the rule stays that the code as the user
  leaves it in 3.6 / 4.6 is the final code.
- Siva decided (2026-12-21): **with a cloud model, that model does everything the local model does**, reading texts included. So: no
  "Planning model (local)" in Step 1 any more; themes are coded by the interpretation model, local or cloud. 4.5 says when texts are
  sent, and to whom. The key goes to the script only through the environment (LASDA_API_KEY). Tested against a stand-in server with the
  real Claude SDK and the OpenAI, OpenRouter and Gemini request shapes; not yet with a real key. RoBERTa, topic model and own code stay
  on the computer; the cloud report model then gets no quotes.

## Block before (steps that open and close, Download Config, no merge tick box)

- Siva: no tick box for merging: the instruction decides. Not asked for = not merged; 4.5 says what is left out and the sentence to
  add. The model's own suggestions that would need a merge are dropped. (Replaces the tick box of the block below.)
- Siva: **Download Config** at the end of Steps 3 to 6, bottom right (Word), **Load Config** in Step 2. Holds only what was entered or generated:
  also thinking, 3.1, refined preprocessing text, edited full prompts, corrections, report template, dashboard instruction and plan.
  Replaces Download Analysis Info in 4.5; the report package still has its Analysis Info (same format). Older files still load.
- Siva: Steps 1 to 6 are closed on arrival and open one at a time with an arrow (`openStep`); running work goes on when closed.
- Siva: the arrow is at the far right of every step, not next to the title; no "Open the Analysis Info" button in Step 5 (the
  file is still in the output folder and the replication package).
- Fixed: loading a config lost the levers, scenarios and costs of what-if analyses. API_LEVEL = 42. 162 tests.

## Block before (several files in Step 4, sheets, Step 6 data)

- **Rule from Siva: never merge files automatically; it is the user's decision.** A tick box in 4.5 (unticked) says what the merge
  does; ticked, LASDA does it. Asking for it in the instruction counts as ticking. Not ticked: the analysis is left out.
- Siva: all files ticked in Step 2 go to Step 4; an instruction may use variables of different files. New `combine.py` (rules, no
  model), a table per analysis (`data`), the merge code in analysis.py. Python, R, SPSS; Stata is told to merge in Step 3.
- Siva: 6.1 no longer loads data ("A cleaned file I already have" is gone there too; /browse-file removed); it shows the Step 2/3
  data, with a choice of table when there are several.
- Siva: workbook sheets: a Sheet dropdown above Data view in the preview, with "Use this sheet in the analysis"
  (`book.xlsx/Wave 2` becomes its own row in 2.1).
- Checked with gemma4:e2b in the browser: refine 14 s, tick 4 s, code 5 s, dashboard, edited text. API_LEVEL = 41. 160 tests.
- Seen, not changed: "You asked: Pearson correlation" in the corrections box can be the model's own idea, not the user's words.

## Block before (thinking setting, data chosen once, ethical use notice)

- Siva: thinking as a user setting: a slider under each model, only where the model offers it (Ollama on/off or levels; Claude
  low to max; not for OpenAI, Gemini, OpenRouter). Default = the model's own. One comparison with gemma4:e2b: off was not faster
  (16 s against 14 s).
- Siva: 3.1 is a dropdown like 3.2, default Ready to analyse, so one ticked file goes straight to Step 4; several files: choose
  which; earlier preprocessed data is an option there. 4.1 is the type of analysis: Quantitative; Qualitative (coming later)
  is shown but cannot be chosen. "A cleaned file I already have" is gone: tick it in Step 2. 6.1 is unchanged.
- Siva: Holm stays only an option in 4.3, never added by LASDA.
- Ethical use notice below Cite this tool, like SEDG (closing it lasts until the next visit).
- Fixed: with 2.3 empty the model switched on analyses nobody asked for; now they are only suggestions (`_asked_for`).
- API_LEVEL = 40. 141 tests.

## Block before (choices start empty, find a variable in the preprocessed data)

- Siva: 2.3 insights, 3.3 standard cleaning and 4.3 robustness checks are dropdowns with checkboxes (`.multi`), nothing chosen at first.
- What that changes in the plan: hypotheses written in 2.2 are always tested; with no insight chosen the researcher's words decide
  (2.2, 4.4) and the rest is only suggested (before, an empty 2.3 turned even H1 into a suggestion). Refine with nothing
  asked for at all says what to choose and opens the dropdown. No robustness checks = no Holm correction either.
- 3.7 View Preprocessed Data has a "Find a variable" box (filters the columns, shows "2 of 42 variables").
- Asked, not changed: every model call is separate (no chat thread); only Bunny gets the last 3 questions and answers. API_LEVEL = 39. 140 tests.

## Block before (zip, gz and more data formats)

- Siva: .zip / .gz were not read. Now files inside .zip, .tar, .tar.gz and .gz(ip) are listed as `data.zip/survey.csv` and read from
  the original archive (temporary folder; the data folder is not touched), in preview, Python and R code. New formats:
  .xls .xlsm .ods .sas7bdat .xpt .por .zsav .rds .RData .json .jsonl .feather .tab. xlrd, odfpy, rdata (MIT; not pyreadr, AGPL)
  and pyarrow install on first use. One table in `formats.py`; the page gets each file's languages from the helper.
- Files LASDA cannot use are named with the reason (.rar, .7z, password, broken, nothing inside).
- The preview says when a workbook has more sheets (only the first is read). requirements.txt now also lists what the
  preprocessing script needs. API_LEVEL = 38. 139 tests.
- Offered: choose the Excel sheet (each sheet as its own row in the Step 2 list).

## Block before (one error at a time, Fix this error in Steps 3 and 4)

- Siva's run "test2" (survey.csv, qwen2.5-coder:7b) failed after 4 attempts / 150 s. Causes: the interpretation model
  completed a column name that Stata cuts at 32 letters and nothing checked the Step 3 plan's names; the prompt
  mentioned record_result, which LASDA rejects in Step 3 (one attempt lost); retries at temperature 0.2 were
  byte-identical; a failed Step 3 kept no code and offered no fix. Same case now: 41-45 s, first run.
- Now (both steps): names checked when refining and before code; only the failing statement is sent; **Tries per
  error** box in 3.6 and 4.6 (one setting; was "Repair attempts" in 4.4 More settings); **Fix this error** in 3.6, 3.7,
  4.6, 4.7; failed code is kept, also when every hypothesis fails. Checked with the real model: 7 s, 13 s, 10 s.
- Ollama hang (twice, 10 min): reproduced: changing num_ctx between calls makes Ollama reload the model and hang.
  Fixed with one window per model (16384 from 12 GB memory up); Stop works while Ollama has not answered; a message after 15 min.
- Stata and SPSS logs do not name the statement safely: there the whole part is rewritten. API_LEVEL = 37. 113 tests.

## What the user can change in the prompt the code model gets (state on 2026-12-19)

- CAN change (editable): Box 1 instruction (3.4 / 4.4) and the choices (2.2 hypotheses, 2.3 kinds, 3.3 cleaning,
  4.3 checks, language, significance, seed); **the refined instruction (3.5 / 4.5 Box 2)**: this text is put word for
  word into every code prompt ("Your task" in Step 3, "The approved instruction" in Step 4), so editing it changes
  what the code model is told; the detail cards (4.5 Advanced); suggestions (tick boxes).
- CANNOT change (read-only, shown under "See the exact prompt(s) sent to the code model"): the system message, LASDA's
  script header (data loading), the per-part task text, the coding rules (record_result, save_table, no try/except,
  allowed libraries) and LASDA's fixed analysis rules. Reason: they are what lets LASDA run, check and collect the
  results; a changed rule can silently break results, the report and the checks.
- Parts written by LASDA's tested library (most hypotheses in Python/R, descriptive/explore/predictive/prescriptive
  items) get no prompt at all: they change only through the plan (method, variables, controls).
- DECIDED (Siva, 2026-12-19): the full prompt is editable. "See or edit the exact prompt(s) sent to the code model"
  (3.5; 4.5 per part) has **Edit the full prompt** (system message + prompt, with a warning) and **Reset to LASDA's
  prompt**. The edited text is sent exactly as left (`prompt_override` / `prompt_overrides` -> ctx["overrides"] ->
  `_section`); repairs after a failed test run still use LASDA's repair prompt; a new Refine clears the edits; the
  summary line says "edited by you". No mention in the report (Siva: the prompt is copied as it is, so not needed).
  Parts written by LASDA's library have no prompt to edit (change them through the plan). API_LEVEL = 36.

## Done in the last block (Refine → check → approve, Steps 3 and 4)

- Follow-up: 3.5 and 4.5 have "See the exact prompt(s) sent to the code model" (read-only; per part in Step 4, with
  which parts LASDA's library writes without a model). Same functions as generation, verified by
  test_shown_code_prompts_are_the_ones_sent. The 3.5 "Standard cleaning:" line now goes to the code model as a step
  (before it only ticked the 3.3 boxes). API_LEVEL / REQUIRED_API = 35. 99 tests.

- Siva's flow: Box 1 = the user's input; **Refine my instruction** = the model rewrites it as one clear instruction and
  CHECKS it against the data (ANOVA on a yes/no outcome becomes logistic regression); Box 2 (3.5 / 4.5) = one big
  editable text, "This is exactly what the code is written from"; what was changed and why is in a SEPARATE box
  (Siva: never in the refined text, which goes to code generation). Suggestions stay tick boxes (tick adds the line,
  untick removes it). Charts merged into the one 4.4 box. "Your brief" and the {{...}} template UI are gone (the
  template stays hidden for old saved configs); the detail editor is "Advanced: edit each analysis in detail".
- Backend: PLAN_SCHEMA + charts, instruction_notes, corrections; CHECK_REQUESTS in plan_prompt; authoritative mode
  (from_text) for an edited text; LASDA rule overrides (model_flag) added as corrections; prep schema + corrections and
  "each action once"; `approved_prompt` (approved text + fixed rules) is what code sections get; resume and Analysis
  Info keep the refined text. Filters: `_rewording` drops spelling-only corrections, `_notes` drops model commentary,
  `normalize_prep` drops steps that repeat an exclusion or new variable. API_LEVEL / REQUIRED_API = 34.
- Tested: 97 pytest; browser with gemma4:e2b through 3.4-4.7 (typos, ANOVA on churn → logistic + reason in the
  separate box, chart from the one box, suggestion tick/untick, hand edit → re-plan → approve → code → results;
  analysis_prompt.txt has the edited text, no raw typos, no corrections); axe 0.
- Speed: refine = one model call (as the old Draft plan); an edited Step 4 text adds one call; Step 3 edits none.

## Block before (Your brief and What LASDA will do, Steps 3 and 4)

- Follow-up: Minimise / Show on both briefs (remembered per browser; minimised = title + "N lines · all filled in" or
  "k need an input"), and a Minimise button at the end of 4.4 Advanced. Open question to Siva: the brief shows the
  researcher's words verbatim (by design); offer a "Tidy my wording" model pass or rely on 4.5 as the model's reading.

- Siva: the inputs were spread out and the 4.4 template's `{{GENERAL_INSTRUCTIONS}}` confused users. Now:
  - 3.4 and 4.4 show **Your brief: what the model receives**: every input in plain words with where it came from
    (2.1, 2.2, 2.3, 3.2-3.4 / 4.1-4.4, More settings) and an Edit button that jumps there, plus "Always done by LASDA".
    Built by the page live (no model call).
  - 3.5 and 4.5 open with **What LASDA will do**: the plan as numbered sentences (4.5 keeps the tick boxes; suggestions
    unticked); the editors moved under **Change something** and the sentences follow every edit.
  - Bug fixed: Step 4 had no instruction box, and `{{GENERAL_INSTRUCTIONS}}` was filled from the Step 5 *report*
    instructions. New 4.4 box "Anything else for the analysis?" (`analysis_instructions`: page, AnalysisSettings,
    preview, brief, researcher_brief.json, report "Instructions for the analysis", Analysis Info save/load).
  - Bug fixed: "Show it with my inputs" (was "Preview with my inputs") left out the charts.
  - The template is under "Advanced: see or edit the model's full instruction" with a legend of what fills each slot.
  - API_LEVEL / REQUIRED_API = 33. Tests: tests/test_brief.py. Browser run (gemma4:e2b) through 3.4-4.7: briefs, edits,
    plans, code and results fine; saved analysis_prompt.txt has the 4.4 text and not the report text; axe 0.

## Block before (Community menu, views/users, search engines)

- Community in the top bar is now a menu like SEDG's (Raise an issue / Join the conversation / Research using LASDA;
  arrow keys, Escape, outside click). A "X views · X users" pill like SEDG's sits beside it (hidden under 1240 px).
- Counts come from GoatCounter (Siva does not use Supabase; the Supabase version was replaced): views = the public
  counter for /lasda/ (visits); users = the "lasda-new-user" event, sent once per browser (localStorage flag; not on
  localhost). The pill shows as soon as GoatCounter answers (0 before the first visit), on windows wider than 1205 px. Siva signed up and enabled the counter (2026-12-19; TOTAL.json answers, CORS *). Done: sign up at
  https://www.goatcounter.com/signup with site code `lasda`, then Settings: tick "Allow adding visitor counts on your
  website" (and, for page views instead of visits, Settings → Data collection → untick Sessions). Counts are cached
  up to 4 hours. The dashboard also shows countries, referrers and browsers.
- Search engines: canonical, robots, Open Graph/Twitter tags with og-image.png (1200x630), JSON-LD
  SoftwareApplication, sitemap.xml (https://siva-insights.github.io/lasda/sitemap.xml). Google Search Console
  verification tag added to <head> (2026-12-19). Siva to do: click Verify, submit the sitemap, request indexing; repo About website + topics; links from SEDG, personal site, Zenodo, posts.

## Block before (LASDA Helper chat)

- Follow-up 3: Bunny redrawn higher in its circle, ears popping out above it (the SVG is taller than the button; a
  clip keeps the body inside the circle). Nine moods, set by `data-mood` on #chatButton (CSS shows each mood's parts):
  hello, cool (sunglasses), think (thought cloud), carrot (munching), wink (sparkle), analyse (glasses + magnifier
  with bars; also while answering), party (hat + confetti; answer ready while minimised), oops (sweat drop; when an
  error box is showing), sleep (droopy ears, Zzz; after 2 idle minutes, wakes on any input). One mood + greeting
  every 4.5 s while minimised; each mood's animation is short; reduced motion = still poses. The chat header's
  avatar wears the analyse glasses while Bunny answers.

- Follow-up 2: opening Bunny no longer shifts the page (the chat floats over the right corner; layout checked equal
  at 800-1440 px). The close button is now Minimise (the chat is kept); an answer that arrives while minimised shows
  "Your answer is ready!" in the bubble, a red dot and a matching button name. Search: each numbered part of a step
  ("4.3 ...") is its own excerpt, part numbers are search words, heading words count extra (answers for "What does
  Step 4.3 do?", "What happens in 6.5?", "How do I get started?" checked with gemma4:e2b).

- Follow-up: Bunny's face ~40% bigger (tighter crop, 66 px button, 58 px on phones). Siva's "new download shows as
  corrupted": the build-32 Mac zip is intact (unzip -t ok, codesign --verify ok, runs, /health api 32, Bunny finds
  its bundled sources). It is ad-hoc signed and not notarised, so a downloaded (quarantined) copy is rejected by
  Gatekeeper; on Apple Silicon macOS calls that "damaged and can't be opened". The opening tip, README and
  HOW_IT_WORKS now name that message and the xattr fix. Real fix = Apple Developer ID ($99/yr) + notarisation (Siva's
  call). The .exe already has the logo icon (checked inside the downloaded exe: 7 sizes); a Mac shows a generic icon
  for any .exe, and Windows may show a cached icon for an earlier download.

- Siva: "a Chatbot like SEDG's, called LASDA Helper, that answers by reading the code we built". Button "Ask LASDA
  Helper" (bottom right) opens a panel (role=dialog, Escape closes, focus returns, starter questions, "Why did my step
  fail?" when an error box is showing, new chat, sources under each answer). Not saved between visits.
- How it answers (`lasda_core/assistant.py`, endpoint `/assistant/ask`, job kind "chat"): indexes README, HOW_IT_WORKS,
  index.html (visible text per step, each ? help text, page JS per function), helper.html, app.py, lasda_core/*.py and
  the library; BM25 with a light stem, word-pair and quoted-message boosts, docs/page preferred; top 8 excerpts + the
  HOW_IT_WORKS overview + page state (steps done/locked, models, visible errors; never data or keys) + last 6 turns
  -> the interpretation model (local = stays on the computer). The chat's own page code is left out of the index.
- The packaged app carries a readable copy (`source/` in LASDA Helper.spec: README, HOW_IT_WORKS, app.py, lasda_core/*.py).
- HOW_IT_WORKS "Common problems" (incl. "Is my data sent anywhere?", "not found" = old helper); README "Getting started";
  stale "preparation" wording in README fixed. API_LEVEL / REQUIRED_API = 32.
- Tested with gemma4:e2b: correct answers for getting started, privacy, the "not found" error, dashboard sharing,
  descriptive vs exploratory, an error shown on the page; axe 0 (desktop and phone); 88+ tests pass.
- Siva named the chat **Bunny**: an original rabbit drawing (SVG in index.html) that hops, waves an ear, blinks and
  twitches its nose twice on arrival, then rests (none with reduced motion); the greeting bubble above it changes every
  4.5 s ("Hi, I'm Bunny!", "Need a hand?", ...), hidden on phones. `assistant.NAME = "Bunny"`; the prompt tells the
  model that "the LASDA Helper" is the desktop app.

## Block before (helper/page version check, wording, Step 2 tools)

- Siva's "Draft the preparation plan: not found": the installed helper (build-23) was older than the page (it checked
  for updates every 6 h and said up to date). Now: the helper reports `api` (config.API_LEVEL = 31) in /health; the
  page (REQUIRED_API) shows a banner "Your LASDA Helper is older than this page" with "Update the helper now",
  asks it to check at once, and a 404 says the helper needs updating. Update check every hour; "Update now" checks
  first if needed. **Raise API_LEVEL and REQUIRED_API together whenever the page uses a new endpoint.**
- Lead rewritten (what you get; local = free, offline, private); the "?" keeps only "how the numbers stay honest".
- Validate: small chips while checking, then one green "✓✓ Setup validated" (Show the checks).
- Overwrite option hidden (commented out in the page; outputs are overwritten; code kept).
- Step 2 file list: Preview (left), Use for preprocessing / analysis (right), select-all boxes in the headers (start
  empty, show "some"), "Find a variable" search per preview (filters Variable view rows and Data view columns).
- "Prepare" -> "Preprocess" in everything the user reads (page, report, messages); folder names unchanged.
- Errors: a small "What went wrong" box with the real message (scrolls when long).

## Block before (charts in the plan, report templates, Step 6 dashboard)

- Steps now: 1 Setup, 2 Data, 3 Prepare, 4 Analysis, 5 Report, 6 Interactive dashboard. The old Visualise step
  (ask-for-charts, Streamlit dashboard) is gone: `charts.py`, `dashboards.py`, `lasda_dashboard.py` removed;
  Streamlit no longer used (uninstalled from LASDA's Python).
- Charts in the analysis: 4.4 "Charts you want" (one per line, also {{CHARTS}} in the instruction) -> plan items
  C1.. (`plan["charts"]`, ITEM_KEYS) -> code-model sections (any language) checked for a saved `c1_*` figure ->
  results, workbook, report ("Charts you asked for"); Fix this part works on them. Analysis Info saves them.
- Report template (Step 5): .docx/.dotx (Title + Heading styles) or .md/.txt (#, ## or 1. headings);
  `report.template_outline` -> one model call per section (`prompts.template_section_prompt`: heading, the
  template's example text, results, tables, figures) -> `build_template_report` (template order; figures/tables
  placed by the model; the rest after; LASDA review + appendices last). Structure only, not looks.
- Step 6 dashboard: 6.1 data, 6.2 instruction -> `/dashboard/plan` (interpretation model; JSON plan: title,
  filters, kpis, charts of 8 types) -> `normalize_plan` (exact variables, type rules, warnings) -> 6.3 edit/approve ->
  `/dashboard/generate` writes dashboard.py (CONFIG + fixed builder) -> 6.5 `/dashboard/build` runs it ->
  dashboard.html (plotly.js + data inside, offline; JS filters, KPIs, charts, numbers tables; long date axes by
  month/year; Okabe-Ito colours) + zip (html, py, README). plotly installed on demand (~20 MB).
- Download Results workbook also has a "figures" sheet with every figure.

## Block before (same last step in 3 and 4, overwrite option)

- 3.7 and 4.7 have the same three buttons: Apply the prep/analysis code, View Prepared Data / View Results, Download
  Prepared Data / Download Results (.xlsx). The code downloads sit with the code (3.6 preparation code, 4.6
  replication zip, refreshed after Apply so edits are in it). Downloads are not automatic, so the buttons stay.
- Dropdowns sit right of their titles (3.2, 4.1, 4.2, Step 5 data). 4.4: significance, seed, repair attempts in a
  closed "More settings".
- 2.1 "Overwrite the outputs when I change an instruction and run a step again" (ticked; remembered): on = Step 3
  reruns into the same folder (`reuse_dir`; old preparation and analysis replaced), Step 4 into the same analysis/;
  off = every new generation gets its own folder (`new_folder`; the prepared data is copied). Browser test: two prep
  runs same folder; second analysis generation in a new folder with overwrite off; earlier folder kept.

## Block before (Stage 3 like Stage 4)

- Stage 3: 3.1 "Is your data ready to analyse?" (Ready to analyse / Needs preparing), 3.2 preparation code language
  (dropdown), 3.3 standard cleaning (+ "other cleaning: describe it in 3.4"), 3.4 instruction -> Draft the preparation
  plan (`/prep/plan`, `engine.make_prep_plan`), 3.5 review/edit -> Approve plan & generate code (code written from the
  approved plan: `generate_prep_code(prep=...)`), 3.6 code, 3.7 Prepared data (Apply / View / Download).
- Stage 4 titles: 4.4 Instruct the model to create the analysis plan, 4.5 Review and approve the analysis plan,
  4.6 Generate the analysis code; 4.2 language is a dropdown. Models: unchanged (Siva: "let's not change anything").

## Block before (Step 2 columns, Step 4 in seven parts)

- Step 2 file list: "Use in analysis" (left; the files LASDA works with = S.profile) and "Preview" (right; its own
  profile S.previewProfile, cards and Data view); both empty at the start. 2.2 example line removed (placeholder
  stays). 2.3 bubbles rewritten (the "Question? lowercase" typo) with a clear Descriptive vs Exploratory difference.
- Step 4: 4.1 Select data to analyse, 4.2 Select the analysis code language, 4.3 Select robustness checks (one line
  each, ? bubbles; "another check: describe it in 4.4"), 4.4 Instruction to the model (collapsed) + significance,
  seed, repair attempts + Draft the analysis plan, 4.5 Review and approve the plan (buttons only with a plan),
  4.6 Analysis code, 4.7 Results: Download the replication code (.zip, made at Apply so edits are in it) and
  Download the results (.xlsx). Step 3 cleaning list also uses ? bubbles.

## Earlier: helper start, title, Step 2 views, fix one part, new analysis

- The helper no longer opens the web page at start (its window has "Open LASDA"); a second launch brings the running
  helper's window forward.
- Title: "LLM Assisted Systematic Data Analysis" (page, README, CITATION.cff, report); lead mentions local and cloud.
  "How LASDA keeps the numbers honest" is a "?" bubble at the end of the lead (no separate box).
- Step 2: 2.1 Select data (Data view: first 500 rows via `/data/rows` + `profiler.rows`, sticky header and row
  numbers; Variable view), 2.2 Hypotheses and questions, 2.3 What insights do you need.
- 4.2 "Fix this part" on each section (`/analysis/fix-section`, `engine.fix_section`): repairs one hypothesis (or
  rebuilds one library item); the rest of the script stays byte for byte; a planned `lasda_test` call must be kept
  (the model may only add after it). On failure the list and the editor stay as they were.
- Reload or close: the browser asks first when the page holds work; going ahead starts an empty page (model setup in
  Step 1 kept; files on disk stay, "Use a results folder" reopens them). The "Start a new analysis" button and the
  "Continue your last analysis" offer are gone with it (resume code kept but never offered).
- 2.1 file list: tick box last, "Select data to preview"; ticking/unticking re-reads and opens the previews (no Load
  button). Ticked files are also the data LASDA works with. 2.2: example H1, H2, Q1 (Q, not R: R1.. are what-if items).
  2.3: "Exploratory / Descriptive / Diagnostic / Predictive / Prescriptive analysis", descriptions in "?" bubbles.

## Earlier block (clean-data question, charts on request)

- Step 3 starts with "Is your data already clean?": Yes = the file as it is, straight to Step 4; No opens 3.1/3.2.
  3.2 buttons: Apply the prep code / View Cleaned Data / Download Cleaned Data (`<name>_cleaned_data.csv`).
- Step 4: "Data to analyse" also lists cleaned data from earlier analyses of the folder (`/prep/earlier`,
  `engine.earlier_prepared`; reused through `/analysis/resume`). Extra checks shown one per line.
- Step 5.1 Ask for charts (`lasda_core/charts.py`, `/charts/make|list|select`): the code model writes matplotlib code
  from the request, LASDA runs and repairs it, charts land in `dashboard/added/` unticked; the gallery ticks them into
  the report (`in_report`); chart code saved as `dashboard/chart_code_<time>.py`. 5.2 = the dashboard.
- Browser run (gemma4:e2b): 2 charts in 32 s; one was wrong (a "rate" above 1): charts start unticked, show their
  description and code, so the researcher checks them. A chart-review step by the interpretation model could come next.

- Analysis alone: Step 4 (and 5) "Data to analyse" has "A cleaned file I already have…": `/browse-file` picks it,
  `/data/profile` reads it, `/prep/as-is` makes it the analysis data; no Step 2 or 3. Browser test: plan in 20 s.

## Block before (independent steps, plain words)

- No locks between steps. Each action checks what it needs (`ready()`: data loaded? models validated? it validates
  them itself). Step 4 "Data to analyse" and Step 5 "Show in the dashboard" offer the cleaned data from Step 3, any
  loaded file as it is (made on the spot with `use_data_as_is`), and (Step 5) the Step 4 results. The dashboard works
  with data only (chart builder + data).
- Steps reordered: 5 Visualise, 6 Report (charts added in the dashboard go into the report).
- Plain words: robustness checks and standard cleaning have plain labels on the page (`ROBUSTNESS_PLAIN`,
  `CLEANING_PLAIN`; the model still gets the technical text); method names in the plan list simplified; "?" bubbles on
  the models, example rows, languages, extra checks, significance level, seed, repair attempts, planned analyses,
  key quantity, assumption checks, time order, levers, controls, causal assumption, estimate, CI and p. Bubbles use
  one delegated handler, so bubbles in cards drawn later work too.
- Accessibility after unlocking everything: card fields get their label's name, scrollable tables are focusable
  regions with their own names, unticked plan rows are readable (no fading). axe: 0 violations with the plan open.
- The nav marks the step on screen (scroll position), since steps no longer unlock in order.
- Browser test: data -> dashboard with no models; data -> plan with auto-validation and the file used as it is;
  bubbles open on hover, click and keyboard focus, and a bubble inside a label does not tick its checkbox.

## Block before (Step 6 Visualise, accessibility, resume)

- Visualise (now Step 5): `lasda_core/dashboards.py` starts `library/lasda_dashboard.py` with Streamlit on 127.0.0.1 (free
  port, no Deploy button, stopped with the helper). Tabs: Results, Chart builder (6 chart types, Okabe-Ito colours,
  numbers behind each chart, PNG download, "Add to the Word report"), Data, Figures; own images with required alt
  text. Added charts live in `dashboard/added/` (kept when Step 4 runs again); the report shows them under
  "Additional charts". Streamlit is installed on first use (~230 MB). The dashboard is in the replication zip.
- Accessibility: locked steps are `inert` (no keyboard focus or clicks; 80 axe contrast errors gone); skip link;
  notes and job titles announced (role status/alert); reduced motion respected; Word pictures have alt text and
  tables have header rows. axe: page 0 violations; dashboard 0 after replacing pale Streamlit captions.
- Resume: the page offers "Continue your last analysis" after a reload (`engine.resume`, `/analysis/resume`).
- HOW_IT_WORKS.md: the parts, the file map, the folders an analysis writes.
- Not tested: Safari (the https page calling http://localhost may be blocked as mixed content); Windows.

## Block before (five steps)

- Engine: `generate_prep_code`, `apply_prep_code`, `use_data_as_is`, `repair_code`, `generate_code` (header loads the
  cleaned CSV; dates parsed back), `apply_analysis` + `_collect_results` (results index), `report_from_folder`
  (reads results; run_code optional). SPSS preparation syntax: header (GET DATA per file, RENAME, DATASET NAME) +
  fixed SAVE TRANSLATE; run through SPSS's own Python (`import spss`) when found, otherwise written untested.
  **SPSS running is untested (no SPSS here): Siva tests later.**
- App: /setup/language, /prep/generate, /prep/apply, /prep/as-is, /code/repair, /analysis/apply; Step 1 status has no
  language. Edited code is checked for forbidden calls (LASDA's library loader allowed).
- Tests: `tests/test_pipeline.py` (stand-in model): prepare in Python/R, analyse in Python/R across languages, edit,
  apply, results.json/xlsx, report, zip without data; data as is; repair. Browser run (gemma4:e2b): R preparation 33 s,
  Python analysis, report 36 s, no JS errors.
- Fixed: report "some paragraphs could not be written" counted item paragraphs as missing.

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
1e. [x] Prescriptive: `lasda_prescribe` (Python + R): regression on levers + controls, what-if scenarios
       (g-computation, bootstrap CIs), greedy budget allocation (cost per unit, allowed change, goal max/min),
       checks (assumption accepted, controls, lever effects, extrapolation, curved-effects sensitivity, bootstrap
       agreement, improvement CI). Plan list `prescriptive` (R1..), default from the first hypothesis's numeric
       predictors, repair of items a small model fills wrongly, plan warnings, page cards with the assumption tick,
       report chapter "Prescriptive: what should we do?", Analysis Info, tests `tests/test_library_prescribe.py`.
       Browser run with gemma4:e2b passed.
1g. [ ] Prescriptive extras to consider: interaction of levers, non-linear (tree) model for scenarios, costs that
       differ by case.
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
- [x] GoatCounter: signed up with code `lasda`, visitor counts on (2026-12-19).
- [x] Decided: the full code prompt is editable (with a warning and Reset).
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

- Google Trends "How often" (auto/day/week/month/year), built 2026-12-24: day only for periods up to ~9 months, week up to 5 years (Google's limits); month and year are averages of Google's values. Open question for the user: daily data over longer periods by joining overlapping 9-month windows (not built).

## VS Code + Jupyter from the helper (tested 2026-12-27, not built)
- User's goal (corrected): the helper installs VS Code + Jupyter (like Ollama); the user codes in VS Code with chat (local model from LASDA or cloud key) and the code runs in a Jupyter notebook. Separate from the 7-step page.
- Test (separate VS Code 1.150 copy in the scratchpad, extensions Python + Jupyter + Ollama.ollama 0.0.14, 18 GB Mac):
  - Works without GitHub sign-in: all Ollama models appear in the chat model picker (marked Tools); Agent mode runs; the agent calls createJupyterNotebook.
  - Ollama gives 4K context by default; VS Code's Ollama extension asks for 64K (helper would have to set it). The agent's own instructions fill ~17K tokens.
  - gemma4:e2b (4K and 64K): broken tool-call JSON every time, then claimed it had made the notebook (it had not).
  - qwen3:8b (40K max): two failed Create File calls, no answer after 4.5 min.
  - Qwen3.5:9b (64K): no reply in 11 min, request timed out.
  - Not shown yet: notebook tools with a cloud model (needs the user's key).
- Earlier idea (LASDA's own chat + notebook window) below.

## Notebook workspace (planned 2026-12-27, not built)
- Goal (user): with the helper, a window where the user types to a local or cloud LLM on one side and a Jupyter notebook runs the code and shows results on the other.
- Proposed: LASDA's own split window (chat left, notebook right) on a Jupyter kernel in ~/.lasda/python-env (ipykernel + jupyter_client); model from Step 1; notebook saved as .ipynb in the user's folder; "Open in JupyterLab / VS Code" buttons. VS Code not bundled (Microsoft's licence does not allow shipping it inside our app; large); offered as an optional install/open.
- Open decisions: own window vs real VS Code; run each cell after approval vs automatic; place in the page (outside the 7 steps).

## Ask your data (decided 2026-12-27; stage 1 page built, not committed)
- Button next to Cite this tool opens #ask: a view inside index.html (own address, Back returns) so the cloud key stays in memory only.
- Layout A: chat | results, View code (</>) opens a third pane; drag handles, minimise/maximise, tabs on narrow screens.
- Chat box (Claude-style): Enter sends (no send button); + menu = Use data from Step 3 / Select a data file; Python|R (locks after the first step); Run: Auto/Manual (Manual shows a Run button); model chip with green dot, switch model + reasoning levels; upload code (.py/.R/.ipynb) at the right end.
- Step 3 data (and Step 4 preprocessed data) offered; several files load as separate tables; join only when the user asks (common columns told to the model).
- No saved outputs: only the code is kept; download = clean numbered script (.py/.ipynb/.R/.Rmd), checked by a fresh run before download.
- Stage 2 built 2026-12-27 (not pushed, waiting for the user's look): lasda_core/ask.py + /ask/* endpoints (API 46; page REQUIRED_API stays 45, old helpers get the 404 message), result cards, code pane (language, how to rerun, Download .py/.ipynb checked by a fresh run), Manual Run, edit/delete with replay, Stop (kills the worker; next step replays), number check, printed-method check. tests/test_ask.py 10 tests.
- gemma4:e2b in the browser: 2-4 s per question; sometimes sloppy code (missing (), failed join even after the fix); the machinery handles it, quality depends on the model.
- Stage 2 pushed 2026-12-27 (f0699b4; build failed on pyflakes, fixed in 0dda433).
- Stages 3 and 5 built 2026-12-27: upload your code (.py/.ipynb, .R/.Rmd; split by cells, chunks, # %% or RStudio sections; run as written, may read files; Auto stops at the first failure, Manual waits for Run which runs all waiting steps in order) and R sessions (WORKER_R without jsonlite; setup_code_r; .R/.Rmd download checked by a fresh run). Known packages a step needs are installed on first use (packages.ensure). tests/test_ask.py 13 tests (R test skips without R).
- Released as build-73 (commit 37b1b77, Mac and Windows) on 2026-12-27.
- Still open: saving the session's code in the user's folder (only kept in the helper's memory now).

## Review as expert + student (2026-12-27), waiting for the user's decisions
Walkthrough: students.csv (320 rows; exam score 0-100, study hours, sleep, major, gender, passed), gemma4:e2b, all steps in ~1.5 min.
Wrong results (fix first):
1. selection.variable_facts: any non-negative integer column with >10 values is a "count" -> Poisson/negative binomial for exam scores, ages, incomes. The model had asked for correlation/ANOVA; LASDA's rule overrode it.
2. lasda_tests.py/.R _key_param: a categorical predictor with >2 groups is judged on its first dummy only (H2 "Not supported", p=0.117; correct ANOVA F=8.0, p=0.00004). Affects ols-with-controls, logit, poisson/negbin, likely mixed/ordinal.
3. Dashboard: no "share of rows where X = value" summary -> "Overall Pass Rate: 320" and "Pass rate by gender" as row counts.
4. Descriptives include ID columns (student_id mean 1160.5).
Experience: Ask your data says "No local model" when the helper is closed; Ask does not load Step 3's data by itself; first model in the list (Qwen3.5:9b, thinking on) is the default in a fresh browser (slowest); Mac install needs a Terminal command (unsigned app); report on NB uses log-scale estimates students cannot read.
Fixed already: step numbers in messages (da4f4ab, local); five example rows on by default (1081385, local).
- Review fixes pushed 2026-12-27 (6159979): count rule (count_like), overall Wald test for group predictors (Py + R, ols/logit/poisson/negbin/ordinal/mixed), dashboard "share" summary, IDs out of lasda_describe (keep_ids=True keeps) and shown as ID in the report, default local model qwen2.5-coder:7b (page + helper's install box), Ask says "Open the LASDA Helper". Walkthrough again: OLS (+1.75/hour), ANOVA F=8.01 p=0.00004, pass rate 65.3%. 232 tests pass.

## Second review (2026-12-27)
Breaks: numbers with thousands separators read as text with no hint in Step 3 (Ready to analyse is the default); missing codes (-99, 999) taken as real values, not flagged, no cleaning option; report never says rows were dropped for missing values (Q: 308 of 320); "Checked against your data: nothing needed changing" even when the plan does not test the hypothesis.
Plan gaps (qwen2.5-coder:7b, 63 s): curved/diminishing effect -> plain linear OLS (no squared term); moderation "CS vs other majors" -> all-majors interaction (no derived CS indicator); mediation with a yes/no outcome -> custom code; controls from one hypothesis leak into others.
Flexibility missing: survey/sampling weights; choosing the reference group; squared terms/log transforms in the library; imputation choice (listwise only); directional contrasts (one group vs the rest).

Siva chose to build all four (2026-12-27), and asked that the Mac and Windows helpers are both up to date and work:
- Step 3 **Check your data** (`profiler.py` issues: text_numbers, missing_codes; n_missing per column; top_values keep every group of a
  category with <= 20 groups). Nothing is fixed by itself: "Add the fix to Step 4" adds one line to 4.4 and sets 4.1 to Needs
  preprocessing. 4.1 Ready to analyse says when problems are left. The model's data description has a "check:" note per column.
- Library (Py + R): `squared=[...]` (curved effect, decided on the squared term, note with the turning point, curved line in the
  figure, no Spearman check), `reference={var: group}`, `versus_rest={var: group}` (a 0/1 column takes the variable's place, also
  for a moderator or the outcome). Plan fields `squared`, `reference_group`, `one_vs_rest` ("var=group"), in the schema, the cards
  (shown only with helper API >= 47), the Info file, SPSS syntax (COMPUTE lines), the code-model prompt. API_LEVEL 47 (page still
  requires 45).
- `wording.py`: at drafting, clear mismatches are put right and listed in corrections (curved -> squared + direction, "X vs the
  other ..." -> one_vs_rest, "compared with X" -> reference, a control named for one hypothesis removed from the others); after
  edits only warnings. Warnings: effect said to differ without a moderator, "works through" without a mediator, a variable the
  statement names but the test leaves out, custom (no library test). The corrections box no longer says "Nothing needed changing"
  when there are warnings.
- Rows used: `engine.rows_used` -> each decision has rows_total / rows_note ("305 of 320 rows were used; 15 were left out because of
  missing values (missing in exam_score 12, age 3) ..."); report summary n column "305 of 320", a line under each hypothesis, the
  report model sees it, the page's results table shows it.
- Walkthrough (students.csv, qwen2.5-coder:7b, 47 s plan): H2 CS vs other majors -> one_vs_rest; H5 diminishing -> squared,
  direction negative; sleep_hours copied into H2/H5 removed; H3 binary mediation flagged (custom). Binary-outcome mediation and
  survey weights / imputation are still not built.
- Found by the new CI smoke test (2026-12-27): the Windows helper (a windowed exe, no console) never opened its port:
  sys.stdout/sys.stderr are None there and uvicorn's logging setup failed ("Unable to configure formatter 'default'"), so
  the page could not connect. Fixed at the top of app.py (they go to os.devnull); tests/test_windowed.py. The Mac app was fine.

## Mediation, moderation and all PROCESS models (2026-12-27, Siva: "add mediation moderation and all possible process models")
- One engine, `_process` in library/lasda_tests.py and .R (same numbers in both, to 1e-14): any number of mediators (parallel,
  serial, into the last, from the first, two chains or own links), up to two moderators W and Z on any path (a, a1, b, bk, c,
  d or "X->M2"), W x Z three-way, X/W/Z/covariates as numbers, yes/no or several groups, yes/no outcome (logistic). Effects:
  indirect (each route, total), conditional at the 16th/50th/84th percentiles (or chosen values), index of moderated mediation
  (when linear in the moderator), high-minus-low contrast otherwise, direct/conditional effects with analytic SEs, Johnson-Neyman.
  5,000 percentile bootstrap resamples (0.4 s; 1.2 s with a yes/no outcome).
- Hayes' numbers: every model of PROCESS 3+ (1-22, 28, 29, 58-73, 75, 76, 80-92); structures taken from pyprocessmacro (MIT)
  and, for 80-92, the Sheffield figureitout Mplus pages (Hayes 2018 Appendix A not seen). Retired models (23-27, 30-57, 74)
  are not offered. Point estimates match pyprocessmacro to 6 decimals (models 1, 3, 4, 6, 7, 14, 21, 58, 59, 75).
- Plan: mediators, mediator_order, moderator2, moderator_paths, moderator2_paths, moderators_interact, process_model (only if
  the researcher names one; it then decides the paths). `process_models.py` (page-side copy of the table, tested equal) names
  the model; selection: mediation -> process (count outcome too, OLS as PROCESS); moderation of a continuous or yes/no outcome
  -> process model 1-3; counts with a moderator keep Poisson / negative binomial. Card: "Mediation and moderation details"
  (API 48). SPSS: the PROCESS macro line. Decisions on the bootstrap CI (decide, report rule, section check, robustness).
- Found on the way: in students.csv passed = exam_score >= 60, so mediation through exam_score has no logistic estimate.
  The library now says "Cannot be tested: passed is perfectly predicted by exam_score ..." and LASDA does NOT let the code model
  write another test in its place (before: it tested only study hours -> exam score and reported the mediation as Supported).
- Walkthrough (qwen2.5-coder:7b, 50 s plan, 7.5 s code): H1 binary-outcome mediation 0.39 [0.30, 0.51]; H2 CS vs the rest
  (model 1); H3 moderation by study hours (model 1); H4 "PROCESS model 7" -> model 7 with gender on path a.

## Ask your data explains (2026-12-27, Siva: "build all three and keep qwen2.5 coder as default")
- Each step records "# Why: ..." (second code line; shown as "Why this method" on the step). Questions about a step ("why
  did you...", "what does this mean", "does this prove", "explain step 2") are answered in words by the same model from the
  step's code, output and recorded reason: no code runs, no step is added (scripts stay code only). Explain button per step
  (API 49). Numbers in an explanation that the step's output does not show are flagged (significance levels excepted); a
  failed step is explained by its error only ("THIS STEP FAILED: it has no results"); p-values described as "if there were no
  real difference, a gap this large would be rare". Analyses phrased with "why"/"explain ... by/using" still run as code.
- First test (qwen2.5-coder:7b): the explanation of a FAILED step invented t = 2.34, p = 0.02 and "95% confidence"; fixed and
  checked again (real t = 3.86, p = 0.0001, correct p wording). Also found: newer matplotlib renamed boxplot(labels=) to
  tick_labels=; told to the model and fixed by rule (KNOWN_FIXES) when it happens.
- Model comparison for explanations (same step, thinking off): Qwen3.5:4b clearest (9 s), qwen2.5-coder:7b correct (8 s),
  Qwen3.5:9b, qwen3:8b fine, gemma4:e2b thinnest. qwen2.5-coder:7b stays the default (one model in memory).

## Language setting (2026-12-28, Siva: "model's words + typing"; languages by speakers, only where qwen works perfectly)
- Globe menu top right (main bar and Ask's bar, in sync, saved, shown with helper API >= 50): the model answers in that
  language (Ask answers/titles/why/explanations, Bunny, report text); typing in it works; buttons/headings stay English.
  languages.py: list, prompt rule (digits 0-9, decimal point, names unchanged), digits of any script normalised for checks.
  Text the model writes is marked lang=/dir= (screen readers, right-to-left); typing boxes dir="auto".
- Test (tests in TRACKER): the same question typed in 26 languages through Ask with qwen2.5-coder:7b (real code on data2),
  then Explain in that language; read by me. Kept (17): en zh es ar fr pt ru id de ja vi tr ko fa it pl nl. Left out: hi,
  bn, ur, mr, te, ta, sw, tl (repetitive/garbled/contradicting), th (confused the groups on the second run). One or two runs
  each: a first look, not a benchmark; Siva has not yet chosen whether to try another model for the Indic languages.
- Found on the way: CJK/Thai chart text drew as boxes and the font warning became the "answer" -> setup code sets
  font.family to DejaVu Sans + the CJK/Thai fonts the computer has (font.sans-serif does not fall back), glyph warnings
  silenced; RTL languages keep chart labels in English (matplotlib cannot shape Arabic script); `from scipy import stats` in
  the setup (the model forgot it in Japanese); number check now reads 3,86 (decimal comma) and 8.25e-05; the boxplot
  labels= fix follows nested brackets and no longer uses up the model's one repair.
- Voice input: not built; asked Siva again in plain words.
- Fix (Siva: "where s that language setting; why my data info moved to left"): the menu was hidden until an up-to-date
  helper connected, and `.ask-lang-pick + .ask-data-wrap` still applied to the hidden menu, pulling the data chip left.
  Now the menu always shows (a connected helper below API 50 disables it with "Update the LASDA Helper"), and the rule is
  `:not([hidden])`. Commit 3fbbd42; checked in Chrome at 1440.

## Assumption checks (2026-12-28, Siva: "build it always on, no setting"; hidden switch for a later study)
- `assumptions.py`: a fixed list per method (A: plain name, testable, what a failure means, how to fix; METHODS per model;
  custom has none). `selection.apply(fresh=True)` at drafting replaces the model's text; after edits only an empty field or
  one of LASDA's lists is replaced (the researcher's own text is final); the page swaps the list when the method changes
  (lists come with /analysis/template).
- Library (Py + R, same numbers on 20 + 7 cases): each `<id>_checks` row has `assumption`. New checks: Box-Tidwell (logit),
  events per coefficient, Brant proportional odds (ordinal; matches the brant package except that we transpose the
  off-diagonal blocks, which the package does not: a covariance matrix must be symmetric), correlation linearity and
  Cook's distance, mixed residual spread and group-effect normality (7/100 false alarms at 5%: fine), PROCESS per-equation
  spread and normality, group normality for every group (t-test/ANOVA), Levene not for Welch. R ordinal and mixed results
  now keep `fit`; `_vif_rows` fixed for ordinal models (threshold names had crashed every check after it).
- Results: each hypothesis item has `assumptions` (Pass / Fail / Not testable / Not needed / Not checked); page section under
  the results table; report: "Assumption checks" table + notes per hypothesis (raw checks table no longer printed),
  template reports get one section. Robustness is separate (re-runs the analysis another way).
- Hidden switch (not on the page, not in README): `?assumptions=off` in the page link stores `lasdaAssumptions=off` in the
  browser until `?assumptions=on`. Off: no Assumptions field (sent empty), no section, no check concerns, `_checks` tables kept
  from the page and the report model; results.json gets `"assumption_info": "hidden"`. The analysis and robustness are
  unchanged. The repository is public, so the code shows it to anyone who reads it.
- API_LEVEL 51 (page still requires 45; an older helper simply shows no section). tests/test_assumptions.py (6).

## Step 2 Google Trends made simple (2026-12-29, Siva: "it has to be easy for user; no complex")
- Siva's rules: a category is given per keyword by the user; LASDA takes Google's topic of the closest kind, else the next
  most closely related kind. Never join periods (stitching gives scores that are not comparable): stay within Google's limits
  (daily <= 269 days, weekly <= 5 years) and say so. Output: keyword, category, (searched_as), date, score.
- Library: CATEGORIES (word lists per kind), RELATED (next kinds), closeness() 3 kind / 2 same-kind word / 1 related / 0.5
  spelling; a related kind or spelling only for a topic of the keyword's own name (same_name: "Tootsie Roll" must not become
  "Frooties Tootsie"); ties go to Google's order; nothing related: Google's first, said so. lasda_match() (quick lookups,
  saved in <name>_lasda/matches.json; failed ones are not kept; 500s retried) for the check before the run; lasda_trends()
  takes "kw | cat", pairs or dicts with the checked match; long table; weeks averaged from Google's days. search/prefer kept
  for older scripts.
- Page: 2.3 keywords | category (or keyword and category columns of a file), 2.4 settings as fields (country list, period,
  how often with the options Google cannot give disabled, scale + anchor), 2.5 Find Google's matches (dropdown per keyword,
  "chosen by you"), Get the data (writes the code and runs it; code under "Show the code"). The model step (Say what you
  want / Refine) is gone from the page; its endpoint stays for older pages. API 52.
- Plan B (web pages): built 2026-12-29, see the next section.

## Step 2 web pages (2026-12-29, Siva: "go with both, download only when needed")
- Released as build-87 (caf1e74, Mac and Windows; Mac zip checked: API 53, web files inside).
- Page (2.1 "Web pages", needs API 53): 2.3 links typed or a file's column (other columns kept in every row of that link);
  2.4 what to take in words, pages per link (follows next_page), how to read (Automatic / Always in LASDA's browser), time
  note; 2.5 Try on the first 3 links → rows preview, notes, "Not read" list; Fix it (words) or Try my changes (the edited
  code as it is, no model: the researcher's code is final); Get all the data → 2.6 (shared run box; each source keeps its
  own code). Download prompt only when a page needs the browser, then the try goes on by itself.
- Library `library/lasda_web.py` (copied next to the script, like lasda_extract): LASDA reads every page (urllib, or
  Playwright for the browser); the model's extract(page)/next_page(page) only read a Page (select, tables, jsonld,
  absolute; text(), number()). robots.txt (unreadable 401/403/5xx: no), 3-6 s per site (crawl-delay if longer), 429 waits
  once (Retry-After, max 5 min), 401/407 login refused, 403/451/second 429/robot-check text or browser bot-check markup
  (Cloudflare, AWS WAF, Imperva, PerimeterX, DataDome) = Blocked: the whole site is left alone. User agent names LASDA (the
  browser's own name + LASDA's). Pages kept in <name>_lasda/pages/ (pages.json: how, when); rerun uses them (FRESH=True to
  read again); a stopped run goes on quickly. Output <name>.csv (link columns, extracted, page_url, read_at; lists as
  "a; b"), <name>_failed.csv, summary.json. LASDA_WEB_TRY=n: first n links, at most 2 pages, try.json, a mistake stops.
- What the model sees: outline() of the first page (repeated items first, then the structure; menus, scripts, icons left
  out; title/alt/content attributes shown), tables, JSON-LD; 9,000 chars local, 24,000 cloud. Rules: BeautifulSoup CSS (no
  ::text), no variable named text/number/page, no imports but re/json/datetime, no LASDA columns.
- web.py: try_on_first: probe → if empty and no browser: needs_browser; code model; up to 3 runs: an error (only the
  script's own lines + the error), no rows, or one automatic look at columns empty everywhere / the same on every page;
  keeps the last code that ran. Fix it: the correction prompt (what is wrong last); if the model gives the same code back
  (qwen2.5-coder:7b did, twice), a fresh write with the complaint folded in.
- Browser: `playwright` via packages._install_python, then `playwright install --only-shell chromium` into ~/.lasda/browser
  (PLAYWRIGHT_BROWSERS_PATH). Measured on this Mac: 47 MB + about 90 MB download, 12 s; on disk 213 MB + 173 MB.
- Checked live (source helper on 8799, qwen2.5-coder:7b): books.toscrape.com (51 rows over 3 pages, Next followed; the
  7b model needs a Fix it or Try my changes for full titles and the star class), quotes.toscrape.com/js (fills in later:
  needs_browser → download → 30 quotes over 3 pages, all read in the browser), Booking.com hotel page: robots.txt allows
  it, but it answers with a browser bot check (div#challenge-container) → "the site blocks automated reading", left alone.
  Page driven in headless Chromium at 1440: try → rows → Get all the data → Use in Step 3; switching sources keeps each code.
- API_LEVEL 53. tests/test_web.py (11, a local test site; no request leaves): pages, next, kept columns, saved copies,
  robots, blocks (site left alone), robot checks, fill-in-later, try mode, outline, probe, script checks. requirements-dev:
  beautifulsoup4, lxml.

## Fixes from Siva's tool check (2026-12-29, doc "LASDA check: what works and what to fix"; Siva: "if that mistake is on our side we should correct ourselves")
- Checked each finding against the code; all of ours were real. Fixed:
  - Google Trends: saved requests are now named by what they ask (keywords + categories + checked matches, anchor, country,
    period, language): changed settings ask Google again, unchanged ones are reused (was unit_1.json by number only).
  - A request Google did not answer (3 failures) is no longer saved as "no data": listed in _terms.csv with the reason, asked
    again on the next run; all failed -> "Google did not answer", not "no data".
  - The anchor stays in the file when it is one of the keywords (same words; its category if it names one), in its place.
    The time estimate (page and helper) no longer counts it twice (demo: 1 request, not 2).
  - Monthly/yearly data no longer start a period early (Google's first week begins 26 Dec): periods before the start dropped.
  - A keyword that is exactly "date" (or "term"/"score") is kept (internal date column renamed).
  - Cleaning (Step 4): df['x'].replace(..., inplace=True) does nothing in pandas 3 (LASDA installs 3.1): rewritten to
    df['x'] = df['x'].replace(...) when the model's code comes in (repair.fix_inplace), and the Python header turns pandas'
    ChainedAssignmentError into an error so any other change on a copy stops the run (and the fix loop sees it).
  - The model now sees every value of a category column (up to 50 distinct; was the 5 most common). Siva: "even if we
    select 50 any value that is not in 50 will influence the outputs?" Yes: the root cause is .map({...}), which blanks
    every value the dict leaves out. So: lasda_recode(values, mapping) in the Python and R headers (capitals/spaces do
    not matter; a value that is already a new label gets it; any other value is KEPT and listed in
    output/tables/lasda_recode_kept.csv); the model is told to use it (never .map with a dict / a lookup like map[x] in R);
    LASDA rewrites df['x'].map({...}) or .map(named_dict) to lasda_recode (repair.fix_map); the cleaned-data checks list
    the kept values per variable. SPSS rule: RECODE INTO needs (ELSE=COPY).
  - New checks of the cleaned data: a column blank in many more rows than before (beyond missing codes) is named with the
    values it had; missing codes (-99, 99 on a 1-5 scale) still in the cleaned data are named.
  - A numbered hypothesis/question (H1:, Q1:) that no plan item answers is named in the plan warnings (not added for them).
  - Template reports: summary/introduction/conclusion sections hold no tables or figures; what they named goes to the
    results/findings section (else Other tables and figures).
- Model mistakes left as they are (Siva: nothing to do there): the renewal chart averaging Yes/No (shown as failed, rest
  finished), the model's own extra charts on the dashboard.
- H3 p = .58 vs the guide's .68. Siva: "if the user ask for something we need to take that into account, all other analysis
  we are keeping open as suggestion only; our main focus should be addressing user inputs". Built "Only these groups"
  (only_groups = variable=group,group; API 54): wording.check sets it when a hypothesis names two or more groups of its
  predictor, linked (and/or/than/vs/compared with), and the predictor has more groups ("women and men" -> gender=Female,Male;
  GROUP_WORDS maps women/men/girls/boys to Female/Male/F/M); listed in the corrections (undo in the plan details). Two
  groups -> a two-group test (t-test etc.). Python/R lasda_test(only=...) keep those rows for that test only; SPSS: FILTER BY
  a flag, T-TEST GROUPS with the two named values, FILTER OFF; the code prompt says it for model-written tests; plan
  details field "Only these groups" (page shows it with API >= 54); analysis info sheet lists it.
- Demo guide: Siva updates it later.
- Tested with qwen2.5-coder:7b (Siva: "if the user writes explore other patterns in the data, what our model might do; test
  that too"): hypotheses H1-H3 + "Explore other patterns in the data." in 5.4. Found and fixed: (1) the exploration was an
  unticked suggestion unless the Exploratory box was ticked -> EXPLORE_WORDS in the 5.4 words adds "explore" to the asked
  kinds (make_plan); (2) the model narrowed it to one pair -> words naming no variable: the associations item covers every
  study variable (_whole_data); (3) H1/H3 became OLS because the model also set a reference group -> with only two named
  groups a reference group no longer blocks the two-group test. End to end (plan, code, run): H1/H3 Welch t-tests on the
  named groups only, E1 associations over all 8 variables found plan -> monthly_spend (confirmed in both halves), E2
  segments, no failed part.

## Web pages: sitemap, data the site offers, blocked-site help (2026-12-29, Siva: "build the API, sitemap and blocked-site suggestions; in a way that is most easy for the user to understand and use productively")
- Declined: getting past robot checks (Siva asked; a robot check is the site's "no"; standing rule: no anti-bot circumvention).
- 2.3 "No list of links? Find the pages in the site's sitemap" (API 55): site (filled from the first link) + "only addresses
  containing" (commas: any) -> lasda_sitemap (robots.txt Sitemap lines, else /sitemap.xml and /sitemap_index.xml; index
  followed; .gz; saved while it runs) -> links_<site>_<date>.csv picked as the links file (column link).
- Try result: "This site also offers data directly" (offers() on the first page, no extra request): data files (also
  /file?uri=...xlsx, named by their own file name) with "Save to my folder" (lasda_save_file: robots, pauses, never
  overwrites) -> "Use in Step 3"; feeds; API/open-data pages (label words, or first/last path part); its terms/contact.
- Blocked (first page): the try returns {blocked: blocked_help(...)} -> card "What you can do instead": the site's API or
  download (search links), ask the site (home page), other sources (Google Dataset Search), robots.txt when it said no.
  Other blocked sites in the try and in the full run: one card per site (_blocked_sites).
- A sitemap or file answered with a robot-check page counts as a block (challenges.cloudflare.com added to BLOCK_MARKUP).
- lasda_links: a one-column file of addresses is no longer split at ':' (pandas' separator guess).
- Live: realpython.com sitemap 9,636 addresses -> 33 with /tutorials/; python.org / blog.python.org: no sitemap (said so);
  ONS dataset page: 8 Excel files found, one saved (1 MB) and ticked in Step 3; booking.com: blocked card. Page driven in
  headless Chromium against a source helper on 8799 (stopped).

## Ask your data works as a chat, with or without data (2026-12-29, Siva: "a user can add data or even without data they should be able to chat")
- No data: /ask/chat -> ask.chat (CHAT_SYSTEM + NO_DATA: words only, never facts about their data, says to add data with +).
- With data: ask.ask -> explanation of a step (as before) -> is_chat (GENERAL starters, no table/column named, no DATA_WORDS such
  as average/compare/chart) -> chat with the tables' column names only (no rows); else the analysis as before.
- The page keeps the last 6 words-only turns (ASK.chat, not saved) for follow-ups; answers show "Answered in words";
  empty state "Ask anything"; placeholder "Ask anything, or about your data…". Needs API 56 (older helper: "choose the data first").
- Live: qwen2.5-coder:7b answered "mixed model vs regression" in 3.7 s and a follow-up using the conversation; page driven
  headless against a source helper on 8799 (stopped).

- Released as build-93 (ccdb602, API 56; Mac zip checked). Build-92 had the sitemap / site data / blocked help (5de17dc).

## Large data files with DuckDB (2026-12-29, Siva: "build all three, test on a 5gb file ... include ask the data too")
- Siva's rules: every row is used in the analysis ("no compromise"); the model is paused only when a run does not fit
  ("if the data is small a 10-20 sec wait is a loss"); Ask works the same way (data in DuckDB so the model can stay on).
- bigdata.py: LARGE_BYTES 512 MB (CSV/TSV/TXT/Parquet; env LASDA_LARGE_BYTES), free memory (vm_stat / GlobalMemoryStatusEx /
  MemAvailable), disk check, DuckDB cap = half the free memory (1-6 GB), cache_file (~/.lasda/large/<file>_<hash>.duckdb +
  .profile.json, 3 kept), make_room (Ollama /api/ps + keep_alive 0, only when need + 1.5 GB > free), script_need
  ("# LASDA memory need:" in a script header), analysis_need (rows x cols x 8 x 6 + 1 GB), step_need (Ask: only model/test/chart).
- Step 3: profiler load_large imports the file once into the DuckDB copy (types from the whole file; BOOLEAN excluded so
  Yes/No stay text), SUMMARIZE + histograms + top-6 for many-valued text + exact missing-code counts; summary saved, so a
  repeat is instant. missing_codes now tests only known codes (was O(n^2) on ID columns). Page note for large files.
- Step 4 (Python only for large): header lasda_table() makes DuckDB views (the copy, else the file); small tables registered;
  LARGE_PREP rules (SQL, CASE ... ELSE col for labels, no ELSE for text -> numbers, fetchall()[0][0], no pandas methods);
  save_analysis_data writes a relation piece by piece; save_table takes a small relation. Code checked on the first
  200,000 rows while written (LASDA_TRY_ROWS); Apply and the downloaded script use every row.
- Step 5: _for_large sets load_columns = plan_columns (variables + columns named in questions); header pd.read_csv(usecols,
  engine=pyarrow) + text as category; R/Stata rejected with a clear message (Python or SPSS). No warm-up of the writer
  during large runs (generate and report).
- Ask: large tables are DuckDB views + sql(query) -> small DataFrame; LARGE_ASK rules; file-reading SQL blocked; heavy steps
  pause the model only if needed; download check keeps the flag.
- Measured (5.02 GB CSV, 63,000,000 rows, 18 GB Mac): Step 3 first look 192 s, peak 4.0 GB (repeat 0.8 s); copy 0.6 GB;
  Step 4 Apply (cleaning to 39,972,166 rows) 1.7 GB, checks of the 3.2 GB result 4.2 GB, 313 s; Step 5 one-way ANOVA + D1 on
  all 39,972,166 rows, 4 of 12 columns, peak 7.5 GB, 96 s; Ask: summary query over 63 M rows 2.6 s; OLS on 63 M rows 100 s,
  ~12 GB peak (statsmodels' own copies). Step 4 code writing: 848 s -> 200 s with first-rows checks.
- DuckDB 2.0 pitfalls found and fixed in the instructions: relations have no fetchone (6 failed attempts); an unfinished
  execute() result blocks the connection; CASE ... ELSE col mixing types when text becomes numbers.
- Known, model-side: qwen2.5-coder:7b sometimes returns only the changed steps when asked for the whole section (lost views).
- Not done: exact OLS by sufficient statistics in DuckDB (would cut the 12 GB Ask regression); large Stata/SPSS/Excel files.


## Google Trends: common words found again (2026-12-29, Siva: "apple | company says google's match: the exact words")
- Google's topic search returns no topics for some single common words when a program asks (apple, amazon; nokia, tesla fine).
  _match now asks once more with the category added ("apple company") before falling back to the exact words. Live: Apple,
  Technology company. Test: test_a_common_word_is_looked_up_again_with_its_category.

## Google Trends: more matches to choose from, output columns (2026-12-29, Siva: "keyword category - both given by user then google-keyword, google-category score timeline"; "if there is no combination of keyword for the category then find the relevant keyword list for that category")
- _candidates: Google's topics for the keyword, then 'keyword category', then (while none is of the category's kind) up to 4
  dictionary words of the category and 2 related kinds ('apple corporation', ..., 'apple brand'); the keyword itself never
  changes. Best pick by closeness as before; every topic found is listed (up to 12). Page: best marked '(best for company)',
  'Use the best match for each' button; time estimate per lookup 10 s.
- Output columns: keyword, category, google_keyword, google_category, date, score (google_category 'exact words' without a topic).
- Page: example without bitcoin; file help (column A keywords, column B categories) + 'Download a sample file'; columns A/B
  picked by default. Live: Apple -> Apple, Technology company (via 'apple company'); Nokia -> Telecommunications company;
  flu -> Influenza-like illness, Illness; 3 x 48 months in one request.
- Options: _options lists the keyword's own topics first (same name, any kind), then the category's kind; other names of
  other kinds are left out (apple | organisation listed authors and OpenAI before Apple). No model polishes the input: the
  category is matched by rules (singular, dictionary incl. British spellings, near spelling for Google's types).

## "Cannot reach the LASDA Helper" during work (2026-12-30, Siva: "this error happened when i tried to run a extraction; LASDA app was on and running")
- Cause: the automatic update installs when no job runs, which includes the gap between two clicks; the helper restarts
  (Siva's restarted at 11:44:30) and the next request finds no helper. Also: an unexpected error (500) had no CORS headers,
  so the browser hid it and the page could only say "Cannot reach".
- Fixes: automatic updates wait until the page has sent no POST for 10 minutes (_busy_or_in_use; "Update now" unchanged);
  the page retries a failed request for up to a minute when the helper was connected, with "The LASDA Helper is restarting"
  (#restartNote); an unknown job (after a restart) says the step was stopped; unexpected errors come back as JSON 500 with
  CORS headers (middleware added before CORSMiddleware). Tested: helper down 10 s, request succeeded after 11 s.
- Siva: the app said "up to date" when reopened, so the helper had already been on build-97: more likely it quit (closing
  its window quits it) than updated. Added ~/.lasda/logs/helper.log (_log: started + build, every quit reason, unexpected
  errors in requests and threads; kept under 512 KB). Asked Siva whether closing the window should hide it instead.
- Siva: "closing the app should quit; when opening the app it should look for updates and promptly show if updates are
  available". Kept quit on close. The window shows a banner (A new version is available (build-N) · Update now · Later) as
  soon as the start-up check finds one; no silent automatic install in the first 10 minutes after opening (STARTED), so the
  researcher chooses; later, automatic updates still wait for 10 idle minutes.
- Siva: "if automatic update is on even when user is using the page you can update the app and say in page LASDA app is
  updating to its latest version". Automatic updates now install as soon as nothing is running: any running job (ask and
  chat included, which the old list missed) or a request still being answered (IN_FLIGHT, counted in the middleware); the
  10-minute idle and just-opened waits are gone. The page shows "The LASDA Helper is updating to its latest version
  (build-N)…" pinned under the top bar while it downloads and restarts, keeps the helper as connected (no "not running")
  for up to 4 minutes, retries requests for up to 3 minutes, then says "updated and connected again". Also when the page
  only saw "update available" before the helper closed (updateDue). Helper window: with automatic updates on, the banner
  says it is updating (no buttons); off, Update now / Later. An open Ask session ends with the restart (choose the data
  again). Tested in Chrome with a stand-in for the restart; 304 tests pass.

## "No module named 'pandas'" on Get the data (2026-12-30, build-100)
- The helper works out the time estimate and the progress lines by reading lasda_extract.py in its own process; that file
  imported pandas at the top, and the helper app is built without pandas (the spec excludes it; only LASDA's analysis
  Python has it). So /extract/trends/code failed in the app since Google Trends began; before build-98 the error came back
  without CORS headers and the page said "Cannot reach the LASDA Helper" (likely Siva's earlier error during an extraction).
  Tests missed it: the dev venv has pandas.
- Fix: pandas imported inside the three functions that use it (interest, _every, _combine). Test
  test_the_helper_needs_no_pandas_for_its_part runs the helper's part with pandas and numpy blocked (fails on the old file).

## Google Trends: a long list of matches scrolls (2026-12-30, Siva: "if the keyword and category list is long say 100 are we providing a scroll bar")
- The keyword box already scrolled (fixed height, resizable). The matches table grew with the list (100 keywords: ~5,600 px).
  Now it scrolls in its own box (min(500px, 65vh), about 9 rows) with the headings fixed at the top; changing a match
  redraws the table and keeps the scroll position. Page only. Tested in Chrome with 100 keywords.

## Google Trends: every keyword in the file, Google's own terms (2026-12-30, Siva: "add that info the output so that user knows we checked and no data available for that combo"; "keep the terminology clear search_term_used by google category used by google")
- Siva's run: aadhya | company matched "Aadhya International - Chocolate Glazing Agent Manufacturer" (Manufacturer in Ranchi):
  Google had too few searches, so the keyword was missing from the data file (only the run log and terms file said so).
- Output columns now: keyword, category, search_term_used_by_google, category_used_by_google, date, score, result.
  result: "data found"; a keyword checked with no data gets one row with empty date and score and "no data: Google Trends has
  too few searches for this"; one Google did not answer: "not received: ... (run it again later)". A run where no keyword has
  data saves the file saying so (it used to stop with an error). Rows follow the keyword order.
- "exact words" replaced by Google's own name "Search term" (category_used_by_google, matches table option "Search term (the
  words as typed)", how: "search term (no category)"); "exact words" / "search term" still accepted as a category.
- Page: the end-of-run note lists "keyword (category): Google Trends has too few searches for this, so it has no data".
- Checked on Siva's saved run (no new requests): 4 data rows + 1 no-data row for aadhya (company).
