"""Step 2: extracting data the researcher cannot get out of a source themselves. First source: Google Trends.

The researcher gives keywords, each with an optional category (typed as "keyword | category", or two columns of a file), and
the settings in plain fields (country, period, how often, scale); no model is needed. LASDA finds Google's topic of the
closest kind for each keyword with a category (quick), the researcher checks the matches, then LASDA writes the script (a call
of its tested library) into the folder the researcher chose and runs it. The data file (keyword, category, date, score) goes
into that folder, ready for Step 3. (The older way, settings from the researcher's words, is kept for older pages.)"""
import json
import re
import shutil
from datetime import date
from pathlib import Path

from . import codegen, profiler
from .env_manager import analysis_python
from .llm import chat_json

LIBRARY = Path(__file__).resolve().parent / "library" / "lasda_extract.py"
PACE = (60, 120)               # Siva: 1-2 minutes between requests, more after trouble
SLOWEST = (360, 720)
COUNTRIES = {"united states": "US", "usa": "US", "u.s.": "US", "us": "US", "america": "US", "united kingdom": "GB", "uk": "GB",
             "britain": "GB", "england": "GB", "india": "IN", "canada": "CA", "australia": "AU", "germany": "DE", "france": "FR",
             "japan": "JP", "china": "CN", "brazil": "BR", "mexico": "MX", "spain": "ES", "italy": "IT", "netherlands": "NL",
             "singapore": "SG", "south korea": "KR", "korea": "KR", "nigeria": "NG", "south africa": "ZA", "indonesia": "ID",
             "worldwide": "", "world": "", "global": "", "globally": ""}

SYSTEM = """You turn a researcher's request for Google Trends data into settings. You never invent search terms: they are
given. Reply with one JSON object and nothing else."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["geo", "start", "end", "search", "comparable", "anchor", "every"],
          "properties": {"geo": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
                         "search": {"type": "string", "enum": ["term", "topic"]}, "prefer": {"type": "string"},
                         "comparable": {"type": "boolean"}, "anchor": {"type": "string"},
                         "every": {"type": "string", "enum": ["auto", "day", "week", "month", "year"]}}}


def prompt(words, terms):
    shown = ", ".join(terms[:12]) + (f" and {len(terms) - 12} more" if len(terms) > 12 else "")
    return f"""The researcher wants Google Trends interest over time for these search terms: {shown}.

## What they wrote
{words.strip() or "(nothing more)"}

## Settings to fill in
- geo: the two-letter country code (US, GB, IN, ...; a region like US-CA is allowed), or "" for worldwide.
- start, end: dates as YYYY-MM-DD ("2021 to 2024" is 2021-01-01 to 2024-12-31). If no period is given: the last five years up to
  {date.today():%Y-%m-%d}.
- search: "topic" when they mean the company, brand, person or thing (Google's topic, which covers all ways of writing it);
  "term" when they want the exact words searched. When unsure: "term".
- prefer: for topics, the kind of thing the researcher names (e.g. "company", "disease", "person", "city"), else "".
- comparable: true only if they want the terms on one common scale (comparable, relative to each other, with an anchor).
- anchor: the anchor term they name for one scale, else "".
- every: "day", "week", "month" or "year" if they say how often (daily, weekly, monthly, yearly), else "auto".
Reply with JSON: {json.dumps({k: "..." for k in SCHEMA["properties"]})}"""


def _date(v, fallback):
    v = str(v or "").strip()
    if re.fullmatch(r"\d{4}", v):
        v += "-01-01"
    try:
        return date.fromisoformat(v[:10]).isoformat()
    except ValueError:
        return fallback


def settle(raw, words, terms):
    """The model's settings, put right by fixed rules from the researcher's words. Returns (settings, notes)."""
    words = words or ""
    low, notes = words.lower(), []
    today = date.today()
    s = {"geo": str(raw.get("geo") or "").strip().upper(), "start": _date(raw.get("start"), f"{today.year - 5}-01-01"),
         "end": _date(raw.get("end"), today.isoformat()), "search": raw.get("search") if raw.get("search") in ("term", "topic") else "term",
         "prefer": str(raw.get("prefer") or "").strip(), "comparable": bool(raw.get("comparable")), "anchor": str(raw.get("anchor") or "").strip(),
         "every": raw.get("every") if raw.get("every") in ("auto", "day", "week", "month", "year") else "auto"}
    said = re.search(r"\b(daily|per day|each day|by day|weekly|per week|each week|by week|monthly|per month|each month|by month|"
                     r"yearly|annual(ly)?|per year|each year|by year)\b", low)
    s["every"] = ({"dai": "day", "wee": "week", "mon": "month", "yea": "year", "ann": "year"}.get(said.group(0).split()[-1][:3], s["every"])
                  if said else "auto")
    years = re.findall(r"\b(19[89]\d|20\d\d)\b", words)
    if len(years) >= 2:   # "2021 to 2024": these, whatever the model made of them
        s["start"], s["end"] = f"{min(years)}-01-01", f"{max(years)}-12-31"
    named = [code for name, code in COUNTRIES.items() if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", low)]
    if named and named[0] != s["geo"]:
        s["geo"] = named[0]
    if not re.fullmatch(r"([A-Z]{2}(-[A-Z0-9]{1,3})?)?", s["geo"]):
        notes.append(f"\"{s['geo']}\" is not a country code Google Trends knows: worldwide is used. Name the country if you want one.")
        s["geo"] = ""
    if re.search(r"\bexact(ly)?\b|\bas written\b|\bkeywords?\b", low):
        s["search"] = "term"
    elif re.search(r"\b(topics?|entit(y|ies)|as (a |the )?compan(y|ies)|the compan(y|ies)|brands?)\b", low):
        s["search"] = "topic"
        s["prefer"] = "company" if re.search(r"compan|firm|business|brand", low) else s["prefer"] if s["prefer"].lower() in low else ""
    if s["search"] == "term":
        s["prefer"] = ""
    wants_scale = bool(re.search(r"\b(one|same|common) scale\b|\bcomparab\w*|\brelative to each other\b|\banchor\b", low))
    s["comparable"] = wants_scale
    if s["anchor"] and s["anchor"].lower() not in low:   # an anchor the researcher did not name is the model's guess
        s["anchor"] = ""
    if wants_scale and not s["anchor"]:
        m = re.search(r"\banchor(?: term)?(?: is| of)?[:\s]+[\"']?([^\"'.,;\n]{2,40})", words, re.I)
        s["anchor"] = m.group(1).strip() if m else ""
    if wants_scale and not s["anchor"]:
        notes.append("One common scale needs an anchor: a stable, well-known term searched with every group (e.g. \"anchor: Costco\"). "
                     "Without one, each term gets its own 0-100 scale.")
        s["comparable"] = False
    if s["start"] >= s["end"]:
        s["start"], s["end"] = s["end"], s["start"]
    if s["start"] < "2004-01-01":
        notes.append("Google Trends starts in 2004: the period starts on 2004-01-01.")
        s["start"] = "2004-01-01"
    days = (date.fromisoformat(s["end"]) - date.fromisoformat(s["start"])).days
    if s["every"] == "day" and days > 269:
        notes.append(f"Google gives daily data only for periods up to about 9 months (this one has {days} days): weekly data is used. "
                     "For days, choose a shorter period.")
        s["every"] = "week" if days <= 5 * 366 else "month"
    if s["every"] == "week" and days > 5 * 366:
        notes.append("Google gives weekly data only for periods up to 5 years: monthly data is used. For weeks, choose a shorter period.")
        s["every"] = "month"
    return s, notes


def plan(job, cfg, words, terms):
    """2.3 Refine: the settings for these terms, the time it will take, and what was put right."""
    terms = clean_terms(terms)
    if not terms:
        raise RuntimeError("Give the search terms first (2.2): type them, one per line, or take a column of a file.")
    job.define_steps([("plan", f"Reading your request ({cfg.describe()})")])
    job.step("plan", "running")
    try:
        raw, _ = chat_json(cfg, SYSTEM, prompt(words, terms), job=job, schema=SCHEMA)
    except Exception as e:   # noqa: BLE001  the fixed rules still give usable settings
        raw = {}
        job.say(f"The model did not answer usefully ({str(e)[:120]}); LASDA's rules filled in the settings")
    s, notes = settle(raw, words, terms)
    job.step("plan", "done")
    return {"settings": s, "notes": notes, "terms": terms, **timing(s, len(terms))}


def clean_terms(terms):
    return list(dict.fromkeys(str(t).strip() for t in terms or [] if str(t).strip() and str(t).strip().lower() not in ("nan", "none")))


def timing(s, n):
    """How many requests, and about how long the run takes (pauses of 1-2 minutes; longer if Google pushes back)."""
    requests = -(-n // 4) if s.get("comparable") else n
    space = {"OUT": Path(".")}
    exec(LIBRARY.read_text(encoding="utf-8"), space)
    seconds = space["estimate"](requests, PACE, s.get("search", "term"), None, 4 if s.get("comparable") else 1)
    return {"requests": requests, "seconds": int(seconds), "time_words": space["_words"](seconds)}


def name_for(words):
    return "google_trends_" + date.today().strftime("%Y%m%d")


def clean_keywords(keywords):
    """[{keyword, category, and the checked match if any}], without blanks or repeats (the same keyword in two categories
    stays twice)."""
    out, seen = [], set()
    for k in keywords or []:
        k = k if isinstance(k, dict) else {"keyword": str(k).partition("|")[0], "category": str(k).partition("|")[2]}
        word, cat = str(k.get("keyword") or "").strip(), str(k.get("category") or "").strip()
        if not word or word.lower() in ("nan", "none") or (word.lower(), cat.lower()) in seen:
            continue
        seen.add((word.lower(), cat.lower()))
        item = {"keyword": word, "category": "" if cat.lower() in ("nan", "none") else cat}
        if k.get("search"):
            item.update({f: str(k.get(f) or "") for f in ("search", "searched_as", "topic_type", "topic_id")}, how=str(k.get("how") or "checked by you"))
        out.append(item)
    return out


def needs_lookup(k):
    return not k.get("search") and str(k.get("category") or "").strip().lower() not in EXACT


EXACT = ("", "exact", "exact words", "exact word", "none", "-", "keyword", "term", "word", "words", "search term")


def anchor_is_keyword(s, keywords):
    """Whether the anchor is also one of the keywords (same words, and its category if it names one): it is then asked with
    every group anyway, so it needs no place of its own (as in lasda_trends)."""
    word, _, cat = str(s.get("anchor") or "").partition("|")
    word, cat = word.strip().lower(), cat.strip().lower()
    return bool(word) and any(str(k.get("keyword", "")).strip().lower() == word
                              and (not cat or str(k.get("category") or "").strip().lower() == cat) for k in keywords)


def keyword_timing(s, keywords):
    """Requests and time for the run: one request per keyword (or per group of 4 with an anchor), plus a quick topic lookup
    for each keyword with a category whose match was not checked first."""
    n = len(keywords)
    requests = max(1, -(-(n - anchor_is_keyword(s, keywords)) // 4)) if s.get("comparable") and n else n
    space = {"OUT": Path(".")}
    exec(LIBRARY.read_text(encoding="utf-8"), space)
    share = sum(needs_lookup(k) for k in keywords) / n if n else 0
    seconds = space["estimate"](requests, PACE, "term", None, 4 if s.get("comparable") else 1, share)
    return {"requests": requests, "seconds": int(seconds), "time_words": space["_words"](seconds)}


def keyword_code(s, keywords, name):
    """extract_trends.py for keywords with categories (and the matches the researcher checked). It runs again as it is."""
    args = [f"geo={s.get('geo', '')!r}", f"start={s['start']!r}", f"end={s['end']!r}"]
    if s.get("comparable"):
        args += ["comparable=True", f"anchor={s['anchor']!r}"]
    if s.get("every", "auto") != "auto":
        args.append(f"every={s['every']!r}")
    args += [f"pace={PACE!r}", f"name={name!r}"]
    listed = "\n".join("    {" + ", ".join(f"{f!r}: {v!r}" for f, v in k.items()) + "}," for k in keywords)
    return f'''# LASDA data extraction: Google Trends ({date.today():%Y-%m-%d}).
# Written by LASDA from your settings. To run it again: python extract_trends.py
# It saves {name}.csv (keyword, category, search_term_used_by_google, category_used_by_google, date, score, result: one row
# per keyword and date; a keyword Google has no data for: one row saying so) and {name}_terms.csv
# (what was searched for each keyword) in the folder above this one.
# A keyword with a category is searched as Google's topic of the closest kind (the one you checked, where "search" is given);
# without a category, as the exact words. A stopped run goes on where it ended: what Google already sent is kept in saved/.
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent   # the folder you chose
exec((Path(__file__).resolve().parent / "lasda_extract.py").read_text(encoding="utf-8"), globals())

KEYWORDS = [
{listed}
]

lasda_trends(KEYWORDS, {", ".join(args)})
'''


def match(job, folder, name, keywords):
    """2.5: Google's topic of the closest kind for each keyword with a category (one quick request each), to check before
    the long run. Earlier lookups in the same folder are kept."""
    from . import packages
    from .jobs import run_streamed
    work = folder_ok(folder) / f"{name}_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_extract.py")
    pairs = [{"keyword": k["keyword"], "category": k["category"]} for k in keywords]
    script = work / "match_trends.py"
    script.write_text(f'''# LASDA: Google's topic for each keyword of a category (the matches you check before the run).
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
exec((Path(__file__).resolve().parent / "lasda_extract.py").read_text(encoding="utf-8"), globals())

lasda_match({json.dumps(pairs, ensure_ascii=False, indent=1)}, name={name!r})
''', encoding="utf-8")
    job.define_steps([("match", "Finding Google's topic for each keyword")])
    job.step("match", "running", "starting")
    problem = packages.ensure(job, "python", "import pytrends", say=lambda t: job.step("match", detail=t))
    if problem:
        raise RuntimeError(problem)

    def progress(line):
        _, done, total, _left = line.split()
        job.step("match", detail=f"{done} of {total} keywords looked up")
    code_, log = run_streamed(job, [analysis_python(), "-I", script.name], cwd=work, prefix="  │ ", on_line=progress)
    (work / "match_log.txt").write_text(log, encoding="utf-8")
    table = work / "matches_table.json"
    if code_ != 0 or not table.exists():
        job.step("match", "failed")
        raise RuntimeError("Google's topics could not all be looked up. Try again in a few minutes.\n\n" + "\n".join(log.splitlines()[-8:]))
    job.step("match", "done")
    return {"name": name, "matches": json.loads(table.read_text(encoding="utf-8"))}


def keywords_from_file(folder, file, keyword_column, category_column=""):
    """2.3: keywords from one column of a file and, if named, their categories from another (in the order they appear)."""
    prof = profiler.profile(folder, [file])
    d = prof["datasets"][0]
    if d.get("error"):
        raise RuntimeError(f"{file}: {d['error']}")
    cols = [c["name"] for c in d["columns"]]
    for c in (keyword_column, category_column):
        if c and c not in cols:
            raise RuntimeError(f"{c} is not a column of {file}.")
    rows = profiler.rows(prof["folder"], file, n=200000)
    k, c = cols.index(keyword_column), (cols.index(category_column) if category_column else None)
    pairs = [{"keyword": r[k], "category": r[c] if c is not None and c < len(r) and r[c] is not None else ""}
             for r in rows if k < len(r) and r[k] is not None]
    return {"columns": cols, "keywords": clean_keywords(pairs)}


def code(s, terms, name):
    """extract_trends.py: LASDA's library, called with the approved settings. It runs again as it is, anywhere."""
    args = [f"geo={s['geo']!r}", f"start={s['start']!r}", f"end={s['end']!r}", f"search={s['search']!r}"]
    if s.get("prefer"):
        args.append(f"prefer={s['prefer']!r}")
    if s.get("comparable"):
        args += ["comparable=True", f"anchor={s['anchor']!r}"]
    if s.get("every", "auto") != "auto":
        args.append(f"every={s['every']!r}")
    args += [f"pace={PACE!r}", f"name={name!r}"]
    listed = "\n".join(f"    {t!r}," for t in terms)
    return f'''# LASDA data extraction: Google Trends ({date.today():%Y-%m-%d}).
# Written by LASDA from your settings. To run it again: python extract_trends.py
# It saves {name}.csv (one row per date, one column per term) and {name}_terms.csv in the folder above this one.
# A stopped run goes on where it ended: what Google already sent is kept in saved/.
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent   # the folder you chose
exec((Path(__file__).resolve().parent / "lasda_extract.py").read_text(encoding="utf-8"), globals())

TERMS = [
{listed}
]

lasda_trends(TERMS, {", ".join(args)})
'''


def folder_ok(folder):
    p = Path(str(folder or "").strip()).expanduser()
    if not str(folder or "").strip() or not p.is_dir():
        raise RuntimeError("Choose the folder to save the data in (paste its path, or click Browse).")
    return p.resolve()


def write(folder, name, text):
    work = folder_ok(folder) / f"{name}_lasda"
    work.mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, work / "lasda_extract.py")
    script = work / "extract_trends.py"
    script.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    return script


def run(job, folder, name, text):
    """2.6: write and run the script. Long runs are fine: the page shows the time left, and a stopped run goes on later."""
    bad = codegen.script_forbidden_calls("python", text.replace('exec((Path(__file__).resolve().parent / "lasda_extract.py").read_text(encoding="utf-8"), globals())', ""))
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ".")
    from . import packages
    script = write(folder, name, text)
    job.define_steps([("run", "Getting the data from Google Trends")])
    job.step("run", "running", "starting")
    problem = packages.ensure(job, "python", "import pytrends", say=lambda t: job.step("run", detail=t))
    if problem:
        raise RuntimeError(problem)

    def progress(line):
        _, done, total, left = line.split()
        space = {"OUT": Path(".")}
        exec(LIBRARY.read_text(encoding="utf-8"), space)
        job.step("run", detail=f"{done} of {total} requests done" + (f" · about {space['_words'](int(left))} left" if int(left) else ""))
    from .jobs import run_streamed
    code_, log = run_streamed(job, [analysis_python(), "-I", script.name], cwd=script.parent, prefix="  │ ", on_line=progress)
    (script.parent / "run_log.txt").write_text(log, encoding="utf-8")
    data = script.parent.parent / f"{name}.csv"
    if code_ != 0 or not data.exists():
        job.step("run", "failed")
        tail = "\n".join(log.splitlines()[-12:])
        raise RuntimeError("The extraction stopped before it finished. Requests already made are kept: run it again to go on.\n\n" + tail)
    job.step("run", "done")
    from .engine import _csv_preview
    terms = script.parent.parent / f"{name}_terms.csv"
    return {"folder": str(script.parent.parent), "data": str(data), "terms_file": str(terms), "script": str(script), "name": name,
            "file": data.name, "preview": _csv_preview(data), "terms_table": _csv_preview(terms, 200), "long": _is_long(data)}


def _is_long(path):
    try:
        return path.read_text(encoding="utf-8").split("\n", 1)[0].strip().startswith("keyword,category")
    except OSError:
        return False


def terms_from_file(folder, file, column=""):
    """2.2: the columns of a file, and the distinct values of one of them (the search terms), in the order they appear."""
    prof = profiler.profile(folder, [file])
    d = prof["datasets"][0]
    if d.get("error"):
        raise RuntimeError(f"{file}: {d['error']}")
    cols = [c["name"] for c in d["columns"]]
    if not column:
        return {"columns": cols, "terms": []}
    if column not in cols:
        raise RuntimeError(f"{column} is not a column of {file}.")
    rows = profiler.rows(prof["folder"], file, n=200000)
    k = cols.index(column)
    return {"columns": cols, "terms": clean_terms(r[k] for r in rows if k < len(r) and r[k] is not None)}
