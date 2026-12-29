"""Step 2, second source: data from web pages (one link, or a column of links in a file).

The researcher says in words what to take from each page and how to lay it out. LASDA opens the first page itself, shows the
code model a short outline of it, and the model writes extract(page) (and next_page(page) for lists over several pages).
LASDA tries the code on the first three links and shows the rows; the researcher can say what is wrong, and runs it on all
the links once it is right. The model's code never goes online: LASDA's library (library/lasda_web.py) reads every page,
follows robots.txt, waits between pages, never logs in or gets around a block, and keeps a copy of each page.

Pages that fill in their content later in the browser need LASDA's browser (Playwright's Chromium headless shell: about
150 MB to download with its Python part, about 400 MB unpacked), downloaded only when a page needs it, into LASDA's own folder."""
import json
import os
import re
import shutil
import urllib.parse
from datetime import date
from pathlib import Path

from . import codegen, packages
from .config import APP_DIR, PYTHON_ENV_DIR
from .env_manager import analysis_python
from .extract import folder_ok, terms_from_file
from .jobs import run_streamed
from .llm import chat

LIBRARY = Path(__file__).resolve().parent / "library" / "lasda_web.py"
LOADER = 'exec((Path(__file__).resolve().parent / "lasda_web.py").read_text(encoding="utf-8"), globals())'
BROWSER_DIR = APP_DIR / "browser"
TRY_LINKS = 3
START = "# ---- Written by the code model from your words ----"
END = "# ---- End of the code model's part ----"

SYSTEM = """You write Python that takes data out of one web page that LASDA has already read. LASDA does all the reading; your
code only looks at the page it is given. Reply with one ```python code block and nothing else."""

HELPERS = """`page` gives you:
- page.select(css), page.select_one(css): elements of the page (BeautifulSoup; page.soup is the whole page)
- page.tables(): the page's tables as pandas DataFrames
- page.jsonld(): the page's structured data, a list of dicts
- page.url, and page.absolute(href) for a full address
- text(element): its text, cleaned ("" when the element is None); number(text_or_element): the first number in it, or None

Rules:
- One row is what the researcher calls a row (for example one review, or one item of a list). Values that belong to the whole
  page (for example the hotel's name) go into every row of that page.
- Column names: short, lower_case_with_underscores, as the researcher names them, in the order they give.
- Take the selectors from the page shown: prefer ids, itemprop and data-testid attributes; avoid class names that look
  machine-made (random letters and digits).
- A value missing on the page is None: never let one missing value stop the page (text() and number() accept None).
- Take only what is on the page; never invent values.
- LASDA adds the link, the page's address (page_url) and the time it was read (read_at) to every row itself: do not add them.
- CSS selectors as BeautifulSoup reads them: no ::text, ::attr() or XPath (those belong to other tools). For text use
  text(element); for an attribute use element.get("title"), element.get("href"); the classes of an element are
  element.get("class"), a list.
- Never name a variable text, number or page: those are LASDA's (use e.g. quote_text, score).
- No imports except re, json and datetime. No downloads: LASDA reads the pages.

Example of the style (for another page):
def extract(page):
    rows = []
    for item in page.select("li.product"):
        link = item.select_one("h3 a")
        rows.append({"name": text(link), "link": page.absolute(link.get("href")) if link else None,
                     "price": number(item.select_one(".price"))})
    return rows"""


# ---------- the links ----------

def clean_links(links):
    return list(dict.fromkeys(str(x).strip() for x in links or [] if str(x).strip()))


def links_of(folder, links, file="", column=""):
    """The links to read: typed, or the distinct values of a file's column. Each must be a web address."""
    if file:
        if not column:
            raise RuntimeError("Choose the column with the links.")
        got = terms_from_file(folder, file, column)["terms"]
    else:
        got = clean_links(links)
    if not got:
        raise RuntimeError("Give the web pages first (2.3): one link per line, or a file and its column of links.")
    bad = [x for x in got if not re.match(r"https?://\S+$", x, re.I)]
    if bad:
        raise RuntimeError(f"{len(bad)} of the links {'is' if len(bad) == 1 else 'are'} not a web address (it must start with "
                           f"http:// or https://), e.g. {bad[0][:120]}")
    return got


def sites(links):
    return len({re.sub(r"^https?://(www\.)?", "", x, flags=re.I).split("/")[0].lower() for x in links})


def name_for():
    from datetime import datetime
    return f"web_{datetime.now():%Y-%m-%d_%H%M}"


# ---------- LASDA's browser: downloaded only when a page needs it ----------

def browser_ready():
    if not analysis_python():
        return False
    pkg = any(PYTHON_ENV_DIR.glob("lib/python*/site-packages/playwright")) or (PYTHON_ENV_DIR / "Lib" / "site-packages" / "playwright").exists()
    return pkg and BROWSER_DIR.is_dir() and any(BROWSER_DIR.glob("chromium*/INSTALLATION_COMPLETE"))


def _env(try_links=0):
    env = {**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(BROWSER_DIR), "LASDA_HOME": str(APP_DIR)}
    if try_links:
        env["LASDA_WEB_TRY"] = str(try_links)
    else:
        env.pop("LASDA_WEB_TRY", None)
    return env


def install_browser(job):
    """The one-time download: Playwright's Python part, then its Chromium (the small headless build) into ~/.lasda/browser."""
    job.define_steps([("pkg", "Downloading the browser's Python part (about 50 MB)"), ("browser", "Downloading the browser (about 90 MB)")])
    py = analysis_python()
    if not py:
        raise RuntimeError("LASDA's Python is not installed yet: open the LASDA Helper and let it finish its setup.")
    job.step("pkg", "running")
    with packages._LOCK:
        ok, out = packages._install_python(job, ["playwright"])
    if not ok:
        job.step("pkg", "failed")
        raise RuntimeError("The browser's Python part could not be downloaded:\n" + "\n".join(out.strip().splitlines()[-6:]))
    job.step("pkg", "done")
    job.step("browser", "running")
    BROWSER_DIR.mkdir(parents=True, exist_ok=True)
    code, out = run_streamed(job, [py, "-m", "playwright", "install", "--only-shell", "chromium"], env=_env(), timeout=3600, prefix="  │ ")
    if code != 0 and "only-shell" in out:   # an older Playwright: the full Chromium
        code, out = run_streamed(job, [py, "-m", "playwright", "install", "chromium"], env=_env(), timeout=3600, prefix="  │ ")
    if code != 0 or not browser_ready():
        job.step("browser", "failed")
        raise RuntimeError("The browser could not be downloaded. Check the internet connection and try again.\n"
                           + "\n".join(out.strip().splitlines()[-6:]))
    job.step("browser", "done")
    return {"browser_ready": True}


# ---------- the script ----------

def _links_code(links, file, column):
    if file:
        return f"LINKS = lasda_links({json.dumps(file)}, column={json.dumps(column)})   # the file's other columns are kept"
    return "LINKS = lasda_links([\n" + "".join(f"    {json.dumps(x)},\n" for x in links) + "])"


def compose(name, links, file, column, pages, browser, words, body):
    said = "\n".join("#   " + line for line in (words.strip() or "(nothing)").splitlines())
    return f"""# Data from web pages, written by LASDA on {date.today():%Y-%m-%d}.
# What to take (your words):
{said}
#
# LASDA's library reads every page itself: it follows each site's robots.txt, waits a few seconds between pages of a site,
# never logs in and never gets around a block. The code below only takes the values out of a page LASDA already has.
# The pages read are kept in pages/ next to this script, so running it again gives the same data; FRESH = True reads
# them again from the web.
from pathlib import Path
{LOADER}

{_links_code(links, file, column)}
PAGES = {int(pages)}        # pages per link: LASDA follows next_page() up to this many
BROWSER = {bool(browser)}   # True: read the pages in LASDA's browser (for sites that fill in their content later)
FRESH = False

{START}
{body.strip()}
{END}

lasda_web(LINKS, extract, globals().get("next_page"), pages=PAGES, browser=BROWSER, name={json.dumps(name)}, fresh=FRESH)
"""


def model_part(script):
    m = re.search(re.escape(START) + r"\n(.*?)\n" + re.escape(END), script or "", re.S)
    return m.group(1).strip() if m else ""


def _setting(script, key, default):
    m = re.search(rf"^{key}\s*=\s*(\w+)", script or "", re.M)
    return m.group(1) if m else default


# ---------- the prompts ----------

def _page_text(probe):
    parts = [f"Address: {probe.get('url') or probe['link']}", f"Title: {probe.get('title') or '(none)'}"]
    if probe.get("tables"):
        parts.append("Tables (page.tables()): " + "; ".join(f"table {i}: {t['rows']} rows, columns {', '.join(t['columns'])}"
                                                           for i, t in enumerate(probe["tables"])))
    if probe.get("jsonld"):
        parts.append("Structured data (page.jsonld()), the start of it:\n" + probe["jsonld"])
    parts.append(probe.get("outline") or "")
    return "\n".join(parts)


def _wanted(words, pages):
    want = "def extract(page):\n    # one dict per row\n"
    if pages > 1:
        want += ("\ndef next_page(page):\n    # the address of the next page of this list (for example the \"Next\" link), or None on the last page\n"
                 f"(LASDA follows it for up to {pages} pages per link.)\n")
    return want


def prompt_new(words, probe, pages):
    return f"""## What the researcher wants from each page
{words.strip()}

## The first page (LASDA has read it; this is a short outline: repeated items are shown once or twice)
{_page_text(probe)}

## Write
{_wanted(words, pages)}
{HELPERS}"""


def prompt_again(words, probe, pages, body, problem, tried=None):
    """The correction: what is wrong comes last, where a small model attends most (in the middle it copied the code back)."""
    rows = f"\n## The rows this code gave (the first ones)\n{_sample(tried)}\n" if tried else ""
    funcs = "extract(page)" + (" and next_page(page)" if pages > 1 else "")
    return f"""## What the researcher wants from each page
{words.strip()}

## The first page (a short outline)
{_page_text(probe)}

## The code so far
```python
{body}
```
{rows}
{HELPERS}

## What is wrong: put this right
{problem}

Write the whole corrected code ({funcs}). Change what is needed to put this right; keep what works."""


def _empty_columns(t, keep):
    """Columns extract() gives that are empty in every row tried."""
    cols, rows = t.get("columns") or [], t.get("sample") or []
    if not rows:
        return []
    return [c for i, c in enumerate(cols) if c not in keep and c not in ("page_url", "read_at")
            and all(r[i] in (None, "") for r in rows)]


def _same_everywhere(t, keep):
    """Columns with one value in every row although the rows come from several pages (e.g. 5 stars counted as icons, which
    every item shows): worth one look by the code model."""
    cols, rows = t.get("columns") or [], t.get("sample") or []
    pages = len({r[cols.index("page_url")] for r in rows}) if "page_url" in cols else 0
    if len(rows) < 10 or pages < 2:
        return []
    return [c for i, c in enumerate(cols) if c not in keep and c not in ("page_url", "read_at")
            and len({str(r[i]) for r in rows}) == 1 and rows[0][i] not in (None, "")]


def _tried(work):
    try:
        return json.loads((work / "try.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _sample(t, n=5):
    cols = t.get("columns") or []
    rows = (t.get("sample") or [])[:n]
    return "\n".join([", ".join(cols)] + [", ".join(str(v)[:60] for v in r) for r in rows]) if rows else "(no rows)"


# ---------- 2.5 Try ----------

def _run(job, work, try_links, step):
    def progress(line):
        _, done, total, _left = line.split()
        job.step(step, detail=f"{done} of {total} links")
    code, log = run_streamed(job, [analysis_python(), "-I", "extract_web.py"], cwd=work, env=_env(try_links), prefix="  │ ",
                             on_line=progress, timeout=None if not try_links else 1800)
    return code, log


def _probe(job, work, link, browser, limit):
    script = work / "probe_web.py"
    script.write_text(f"from pathlib import Path\n{LOADER}\nlasda_probe({json.dumps(link)}, browser={bool(browser)}, limit={int(limit)})\n",
                      encoding="utf-8")
    code, log = run_streamed(job, [analysis_python(), "-I", script.name], cwd=work, env=_env(), prefix="  │ ", timeout=600)
    try:
        return json.loads((work / "probe.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise RuntimeError("LASDA could not open the first page.\n" + "\n".join(log.splitlines()[-8:]))


def _host(link):
    return urllib.parse.urlsplit(link).netloc.lower().removeprefix("www.")


def blocked_help(link, problem, kind="Blocked"):
    """What a researcher can do when a site does not allow automated reading: its own data, asking it, other sources. Links
    only (the researcher opens them); LASDA makes no request for this."""
    host = _host(link)
    q = urllib.parse.quote_plus
    robots = kind == "Refused" and "robots.txt" in problem
    return {"site": host, "link": link, "problem": problem, "robots": robots,
            "title": f"{host} does not allow automated reading" + (" of these pages" if robots else ""),
            "steps": [
                {"text": "Use the data the site publishes itself: many sites offer an API (a way to ask for data directly) or a "
                         "download, often with clear terms for research.",
                 "links": [{"label": f"Search for {host} API", "url": f"https://duckduckgo.com/?q={q(host + ' API')}"},
                           {"label": f"Search for {host} data download", "url": f"https://duckduckgo.com/?q={q(host + ' data download')}"}]},
                {"text": "Ask the site: researchers can often get access or a data export on request. Its terms of use usually say whom to ask.",
                 "links": [{"label": "The site's home page", "url": f"https://{host}/"}]},
                {"text": "Look for the same data elsewhere: published datasets, or another site that allows reading.",
                 "links": [{"label": "Google Dataset Search", "url": f"https://datasetsearch.research.google.com/search?query={q(host.split('.')[0])}"}]},
            ] + ([{"text": "Read the site's rules for automated readers.", "links": [{"label": "robots.txt", "url": f"https://{host}/robots.txt"}]}]
                 if robots else [])}


def _blocked_sites(failed):
    """The sites in a list of pages not read that did not allow automated reading (one card per site)."""
    out = {}
    for f in failed or []:
        reason = str(f.get("reason", ""))
        if "blocks automated reading" in reason or "robots.txt" in reason or "needs a login" in reason:
            link = f.get("page") or f.get("link") or ""
            if _host(link) and _host(link) not in out:
                out[_host(link)] = blocked_help(link, reason, "Refused" if "robots.txt" in reason or "login" in reason else "Blocked")
    return list(out.values())


def _error(log):
    """The error for the code model and the researcher: the lines of the script where it stopped, and the error itself
    (not the inside of the libraries it went through)."""
    lines = [x.replace("  │ ", "", 1) if x.startswith("  │ ") else x for x in log.splitlines() if x.strip()]
    at = max((i for i, x in enumerate(lines) if x.lstrip().startswith("Traceback")), default=None)
    if at is None:
        return "\n".join(lines[-12:])
    tail, keep = lines[at + 1:], []
    for i, x in enumerate(tail):
        if x.lstrip().startswith("File ") and "extract_web.py" in x and "lasda_web(" not in (tail[i + 1] if i + 1 < len(tail) else ""):
            keep += [x.strip().replace(str(Path(x.split('"')[1]).parent) + "/", "") if '"' in x else x.strip(),
                     *([tail[i + 1].strip()] if i + 1 < len(tail) else [])]
    last = next((x.strip() for x in reversed(tail) if not x.lstrip().startswith(("File ", "^", "~")) and x.strip()), "")
    return "\n".join(keep + [last])


def try_on_first(job, cfg, folder, name, links, file, column, words, pages, browser_mode="auto", fix="", code="", as_is=False):
    """Open the first page, have the code model write extract(), try it on the first links. Returns the script and the rows,
    or needs_browser when a page fills in later and LASDA's browser is not downloaded yet. as_is: the researcher edited the
    code; it is tried as it is (no model), and their code is final."""
    folder = folder_ok(folder)
    links = links_of(folder, links, file, column)
    if not words.strip():
        raise RuntimeError("Say what to take from each page (2.4), for example: the name, price and rating of each product, one row per product.")
    pages = max(1, min(int(pages or 1), 500))
    browser = browser_mode == "always"
    if browser and not browser_ready():
        return {"needs_browser": True, "why": "chosen", "name": name}
    if as_is:
        return _try_as_is(job, folder, name, links, code, browser)
    job.define_steps([("look", "Opening the first page"), ("write", f"Writing the extraction code ({cfg.describe()})"),
                      ("try", f"Trying it on the first {min(TRY_LINKS, len(links))} link{'s' if len(links) > 1 else ''}")])
    job.step("look", "running")
    problem = packages.ensure(job, "python", "import bs4\nimport lxml\nimport pandas", say=lambda t: job.step("look", detail=t))
    if problem:
        raise RuntimeError(problem)
    work = folder / f"{name}_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_web.py")
    limit = 9000 if cfg.is_local else 24000
    probe = _probe(job, work, links[0], browser, limit)
    notes = []
    if probe.get("problem"):
        job.step("look", "failed")
        if probe.get("kind") in ("Blocked", "Refused"):   # the site said no: what the researcher can do instead
            return {"name": name, "blocked": blocked_help(links[0], probe["problem"], probe["kind"]), "n_links": len(links)}
        raise RuntimeError(f"LASDA cannot read the first page ({links[0][:150]}): {probe['problem']}.")
    if probe.get("read_with") == "browser" and not browser:   # read in the browser in an earlier try: it needs it
        browser = True
        notes.append("This site fills in its content after the page arrives, so LASDA reads it in its browser.")
    if probe.get("empty") and not browser:
        if not browser_ready():
            job.step("look", "done", "this site fills in its content later")
            return {"needs_browser": True, "why": "empty", "name": name, "link": links[0]}
        job.step("look", detail="this site fills in its content later: reading it in LASDA's browser")
        browser = True
        probe = _probe(job, work, links[0], True, limit)
        if probe.get("problem"):
            job.step("look", "failed")
            raise RuntimeError(f"LASDA cannot read the first page in its browser either: {probe['problem']}.")
        notes.append("This site fills in its content after the page arrives, so LASDA reads it in its browser.")
    if browser and probe.get("empty"):
        job.step("look", "failed")
        raise RuntimeError("Even in LASDA's browser this page shows almost nothing. It may need a login, or show its content only "
                           "after a click; LASDA cannot read it.")
    job.step("look", "done", probe.get("title") or "")

    job.step("write", "running")
    old = model_part(code) if code else ""
    keep = {"link"} if not file else set(terms_from_file(folder, file)["columns"])
    if fix.strip() and old:
        said = "The researcher says: " + fix.strip()
        reply = chat(cfg, SYSTEM, prompt_again(words, probe, pages, old, said, _tried(work)), job=job)
        if codegen.extract_code(reply).strip() == old.strip():   # small models copy code they are shown: write it afresh instead
            job.say("The code model gave the same code back; asking it to write the code afresh, with what you said")
            again = (words.strip() + "\n\nAfter a first try, the researcher says: " + fix.strip()
                     + "\n\nThe first try gave these rows (wrong as said above):\n" + _sample(_tried(work)))
            reply = chat(cfg, SYSTEM, prompt_new(again, probe, pages), job=job, temperature=0.4)
    else:
        reply = chat(cfg, SYSTEM, prompt_new(words, probe, pages), job=job)
    job.step("write", "done")

    job.step("try", "running")
    best, tries, asked_empty = None, 0, False   # best: (rows tried, script) of the last code that ran
    while True:
        tries += 1
        body = codegen.extract_code(reply)
        wrong = ""
        if not re.search(r"^def extract\(", body, re.M):
            wrong = "The code must define extract(page)."
        elif codegen.forbidden_calls("python", body):
            wrong = ("The code uses " + ", ".join(codegen.forbidden_calls("python", body)) + ". LASDA reads the pages itself: "
                     "take the values from `page` only.")
        script = compose(name, links, file, column, pages, browser, words, body)
        if not wrong:
            (work / "extract_web.py").write_text(script, encoding="utf-8")
            (work / "try.json").unlink(missing_ok=True)
            rc, log = _run(job, work, TRY_LINKS, "try")
            tried = _tried(work)
            if rc != 0 or tried is None:
                wrong = "The code stopped with this error:\n" + _error(log)
                shadow = re.search(r"local variable '(text|number|page)'", wrong)
                if shadow:
                    wrong += (f"\n(This happens because the code names a variable {shadow.group(1)}, which hides LASDA's "
                              f"{shadow.group(1)}. Give that variable another name.)")
            elif not tried["rows"] and not tried["failed"] and tries == 1:
                wrong = "The code ran but found no rows on the first pages. Look again at the page's outline for the items the researcher wants."
            else:
                best = (tried, script)
                empty_cols, same = _empty_columns(tried, keep), _same_everywhere(tried, keep)
                if (empty_cols or same) and not asked_empty:   # one look by the model; then the researcher decides
                    asked_empty = True
                    said = []
                    if empty_cols:   # e.g. a title taken from a link that has no text
                        said.append(f"{', '.join(empty_cols)} {'is' if len(empty_cols) == 1 else 'are'} empty in every row. Find where "
                                    f"{'it is' if len(empty_cols) == 1 else 'they are'} on the page (the value may be in an attribute such as "
                                    "title=\"...\", or in another element of the item).")
                    if same:
                        vals = {c: tried["sample"][0][tried["columns"].index(c)] for c in same}
                        said.append("; ".join(f"{c} is {v!r} in every row" for c, v in vals.items()) + ", although the rows come from "
                                    "different pages. Check that each value is taken from its own item (for example a class name "
                                    "such as \"Four\", or an attribute), not from something every item shows. If it really is the "
                                    "same everywhere, keep it.")
                    wrong = "\n".join(said)
        if not wrong or tries >= 3:
            break
        job.say(f"Try {tries}: {wrong.splitlines()[-1][:200]} Asking the code model to correct it.")
        job.step("try", detail=f"correcting the code (try {tries + 1})")
        reply = chat(cfg, SYSTEM, prompt_again(words, probe, pages, body, wrong, _tried(work)), job=job, temperature=0.4)
    if best is None:
        job.step("try", "failed")
        raise RuntimeError("The code model could not write working code for this page. Say more precisely what to take, or try "
                           "another model.\n\nLast problem: " + wrong)
    result, script = best
    (work / "extract_web.py").write_text(script, encoding="utf-8")   # the code that gave these rows
    still = _empty_columns(result, keep)
    if still:
        notes.append(f"{', '.join(still)} {'is' if len(still) == 1 else 'are'} empty in every row. Say where on the page "
                     f"{'it is' if len(still) == 1 else 'they are'} below, and click Fix it.")
    for c in _same_everywhere(result, keep):
        v = result["sample"][0][result["columns"].index(c)]
        notes.append(f"{c} is {v} in every row, from different pages. If that is wrong, say where its value is below, and click Fix it.")
    job.step("try", "done", f"{result['rows']} rows")
    if not result["rows"]:
        notes.append("No rows were found on the first pages. Say what is wrong below (for example where the items are), and "
                     "LASDA asks the code model again.")
    if result.get("empty"):
        notes.append("Some pages looked almost empty: they may fill in their content later. Choose \"In LASDA's browser\" in 2.4.")
    return {"name": name, "code": script, "browser": browser, "try": result, "notes": notes, "n_links": len(links),
            "sites": sites(links), "title": probe.get("title") or "", "offers": probe.get("offers") or {},
            "blocked_sites": _blocked_sites(result.get("failed"))}


def _try_as_is(job, folder, name, links, code, browser):
    """The researcher's own code, tried on the first links as it is."""
    if not model_part(code) or not re.search(r"^def extract\(", model_part(code), re.M):
        raise RuntimeError("The code must keep LASDA's two marker lines and define extract(page) between them.")
    code_lines = "\n".join(x for x in code.replace(LOADER, "").splitlines() if not x.lstrip().startswith("#"))
    bad = codegen.forbidden_calls("python", code_lines)
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ". LASDA reads the pages itself.")
    if _setting(code, "BROWSER", "False") == "True" and not browser_ready():
        return {"needs_browser": True, "why": "chosen", "name": name}
    job.define_steps([("try", f"Trying your code on the first {min(TRY_LINKS, len(links))} link{'s' if len(links) > 1 else ''}")])
    job.step("try", "running")
    problem = packages.ensure(job, "python", "import bs4\nimport lxml\nimport pandas", say=lambda t: job.step("try", detail=t))
    if problem:
        raise RuntimeError(problem)
    work = folder / f"{name}_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_web.py")
    (work / "extract_web.py").write_text(code.replace("\r\n", "\n"), encoding="utf-8")
    (work / "try.json").unlink(missing_ok=True)
    rc, log = _run(job, work, TRY_LINKS, "try")
    tried = _tried(work)
    if rc != 0 or tried is None:
        job.step("try", "failed")
        raise RuntimeError("Your code stopped with this error:\n" + _error(log))
    job.step("try", "done", f"{tried['rows']} rows")
    notes = [] if tried["rows"] else ["No rows were found on the first pages."]
    return {"name": name, "code": code, "browser": _setting(code, "BROWSER", "False") == "True", "try": tried, "notes": notes,
            "n_links": len(links), "sites": sites(links), "title": ""}


# ---------- 2.6 Get all the data ----------

def run(job, folder, name, text):
    code_lines = "\n".join(x for x in text.replace(LOADER, "").splitlines() if not x.lstrip().startswith("#"))   # your words are comments
    bad = codegen.forbidden_calls("python", code_lines)
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ".")
    work = folder_ok(folder) / f"{name}_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_web.py")
    job.define_steps([("run", "Reading the web pages")])
    job.step("run", "running", "starting")
    problem = packages.ensure(job, "python", "import bs4\nimport lxml\nimport pandas", say=lambda t: job.step("run", detail=t))
    if problem:
        raise RuntimeError(problem)
    if _setting(text, "BROWSER", "False") == "True" and not browser_ready():
        raise RuntimeError("These pages are read in LASDA's browser, which is not downloaded yet: click Download the browser in 2.5.")
    (work / "extract_web.py").write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    (work / "summary.json").unlink(missing_ok=True)
    code, log = _run(job, work, 0, "run")
    (work / "run_log.txt").write_text(log, encoding="utf-8")
    data = work.parent / f"{name}.csv"
    if code != 0 or not (work / "summary.json").exists():
        job.step("run", "failed")
        raise RuntimeError("The run stopped before it finished. The pages already read are kept: run it again to go on.\n\n" + _error(log))
    s = json.loads((work / "summary.json").read_text(encoding="utf-8"))
    job.step("run", "done", f"{s['rows']} rows")
    from .engine import _csv_preview
    failed = work.parent / f"{name}_failed.csv"
    return {"kind": "web", "folder": str(work.parent), "data": str(data), "script": str(work / "extract_web.py"), "name": name,
            "file": data.name, "preview": _csv_preview(data), "failed": s["failed"][:200], "n_failed": len(s["failed"]),
            "failed_file": str(failed) if failed.exists() else "", "links": s["links"], "empty": s.get("empty", [])[:20],
            "blocked_sites": _blocked_sites(s["failed"])}


# ---------- 2.3 Find the pages from a sitemap; save a data file the site offers ----------

def _lib_job(job, folder, script, step, label):
    """Run a small script with LASDA's web library in <folder>/web_links_lasda (its output goes into the folder)."""
    work = folder_ok(folder) / "web_links_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_web.py")
    (work / "find.py").write_text(f"from pathlib import Path\n{LOADER}\n{script}\n", encoding="utf-8")
    job.define_steps([(step, label)])
    job.step(step, "running")

    def progress(line):
        _, done, total, kept = line.split()
        job.step(step, detail=f"{done} of {total} sitemap files read · {int(kept):,} addresses")
    code, log = run_streamed(job, [analysis_python(), "-I", "find.py"], cwd=work, env=_env(), prefix="  │ ", on_line=progress,
                             timeout=None)
    return work, code, log


def find_pages(job, folder, site, contains=""):
    """2.3: the page addresses in a site's sitemap (with LASDA's rules), saved as a file of links in the folder."""
    site = (site or "").strip()
    if not site:
        raise RuntimeError("Give the site's address, for example https://www.example.org")
    name = "links_" + re.sub(r"[^\w]+", "_", _host(site if "//" in site else "https://" + site)).strip("_") + "_" + date.today().isoformat()
    work, code, log = _lib_job(job, folder, f"lasda_sitemap({json.dumps(site)}, contains={json.dumps(contains or '')}, name={json.dumps(name)})",
                               "find", "Reading the site's sitemap")
    try:
        s = json.loads((work / "sitemap.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        job.step("find", "failed")
        raise RuntimeError("The sitemap could not be read.\n" + "\n".join(log.splitlines()[-6:]))
    job.step("find", "done", f"{s['links']:,} addresses")
    stop = next((p for p in s.get("problems") or [] if "blocks automated reading" in p or "robots.txt" in p), "")
    if stop and not s["links"]:
        s["blocked"] = blocked_help(s["site"], stop.split(": ", 1)[-1], "Blocked" if "blocks" in stop else "Refused")
    return s


def save_file(job, folder, url):
    """A data file the site offers, saved into the folder (with LASDA's rules)."""
    if not re.match(r"https?://", url or "", re.I):
        raise RuntimeError("This is not a web address.")
    work, code, log = _lib_job(job, folder, f"lasda_save_file({json.dumps(url)})", "save", "Saving the file")
    try:
        got = json.loads((work / "saved_file.json").read_text(encoding="utf-8"))
        (work / "saved_file.json").unlink()
    except (OSError, ValueError):
        job.step("save", "failed")
        raise RuntimeError("The file could not be saved: " + (_error(log).splitlines() or [""])[-1])
    job.step("save", "done", got["file"])
    return {"file": got["file"], "folder": str(folder_ok(folder)), "bytes": got["bytes"]}
