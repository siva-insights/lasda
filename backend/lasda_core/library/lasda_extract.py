# LASDA extraction library for Python (written and tested by LASDA; do not change).
#
# lasda_trends(...) downloads Google Trends interest over time for a list of keywords, each with an optional category (company,
# product, person, ...): with a category, Google's topic of the closest kind is searched; without one, the words as a search term.
# lasda_match(...) only finds those topics (quick), so the researcher can check them before the long run. It is slow on purpose:
# Google Trends has no official open API (pytrends reads the public website), and it answers fast requests with
# "429 Too Many Requests". So LASDA waits between requests, waits much longer after a 429, saves every finished term at once,
# and a stopped run goes on where it ended. It never rotates IP addresses, proxies or browser identities to get round
# Google's limits.
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

# pandas is imported where it is used: the LASDA Helper reads this file for its time estimate, and the helper has no pandas.

def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _say(text):
    print(text, flush=True)


def _wait(seconds, why):
    """Sleep, saying so every few minutes (the run log shows that LASDA is waiting, not stuck)."""
    _say(f"{why}: waiting {seconds / 60:.1f} minutes (until {datetime.now() + timedelta(seconds=seconds):%H:%M}).")
    left = float(seconds)
    while left > 0:
        step = min(300.0, left)
        time.sleep(step)
        left -= step
        if left > 1:
            _say(f"  still waiting, {left / 60:.0f} minutes left")


def _is_429(exc):
    text = f"{type(exc).__name__} {exc}".lower()
    return "429" in text or "too many requests" in text or "toomanyrequests" in text


class _Trends:
    """One connection to Google Trends, with LASDA's own retries (pytrends' own retry code fails with newer urllib3)."""

    def __init__(self, hl, tz, timeout):
        from pytrends.request import TrendReq
        self.make = lambda: TrendReq(hl=hl, tz=tz, timeout=timeout, retries=0)

    def suggestions(self, term):
        return self.make().suggestions(keyword=term)

    def interest(self, terms, timeframe, geo):
        import pandas as _pd
        t = self.make()
        t.build_payload(kw_list=list(terms), timeframe=timeframe, geo=geo)
        df = t.interest_over_time()
        if df is None or df.empty:
            return _pd.DataFrame()
        return df.drop(columns=[c for c in ("isPartial",) if c in df.columns]).rename_axis(DATE).reset_index()


DATE = "__lasda_date__"   # the date column inside LASDA: a keyword may be the word "date" itself


# The category a researcher names, and the words Google's topic types use for things of that kind
CATEGORIES = {
    "company": ["company", "corporation", "business", "firm", "manufacturer", "retailer", "organization", "brand", "bank",
                "airline", "enterprise", "conglomerate", "chain", "startup", "holding", "maker", "provider", "operator"],
    "product": ["product", "device", "software", "app", "application", "smartphone", "phone", "car", "vehicle", "automobile",
                "game", "console", "drink", "beverage", "food", "snack", "toy", "drug", "medication", "service", "website",
                "platform", "model", "computer", "camera", "shoe", "clothing"],
    "brand": ["brand", "trademark", "product line", "label"],
    "person": ["person", "actor", "actress", "singer", "musician", "rapper", "politician", "athlete", "player", "author",
               "writer", "businessperson", "entrepreneur", "executive", "investor", "scientist", "artist", "celebrity",
               "president", "minister", "personality", "influencer", "comedian", "director"],
    "place": ["place", "city", "town", "country", "state", "region", "province", "village", "county", "island", "capital",
              "district", "neighborhood", "territory"],
    "disease": ["disease", "disorder", "illness", "infection", "syndrome", "condition", "virus", "cancer", "symptom", "pandemic"],
    "organization": ["organization", "organisation", "agency", "institution", "association", "foundation", "charity", "party",
                     "university", "college", "school", "nonprofit", "union", "club", "team"],
    "event": ["event", "festival", "election", "tournament", "competition", "championship", "holiday", "conference", "war"],
    "topic": ["topic", "concept", "field", "subject", "discipline", "theory", "activity", "hobby", "sport"],
}
# When nothing of the named kind is found: the next most closely related kinds, in order
RELATED = {"company": ["brand", "organization", "product"], "brand": ["company", "product"], "product": ["brand", "company"],
           "organization": ["company"], "place": ["organization"], "person": [], "disease": ["topic"], "event": ["topic"],
           "topic": []}
EXACT = ("", "exact", "exact words", "exact word", "none", "-", "keyword", "term", "word", "words", "search term")
SEARCH_TERM = "Search term"   # Google Trends' own name for the words searched as typed (no topic)
NO_DATA = "no data: Google Trends has too few searches for this"
COMPANY = r"\b(" + "|".join(CATEGORIES["company"]) + r")\b"   # kept for older scripts


def _singular(word):
    w = word.strip().lower()
    irregular = {"people": "person", "companies": "company", "cities": "city", "countries": "country", "parties": "party",
                 "universities": "university", "businesses": "business", "diseases": "disease", "places": "place"}
    if w in irregular:
        return irregular[w]
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _group(category):
    """The group of a category: its own (company), the one it is a word of (firm -> company), or none (a word of its own)."""
    c = _singular(category)
    if c in CATEGORIES:
        return c
    return next((g for g, words in CATEGORIES.items() if c in words), None)


def _has(words, text):
    return any(re.search(r"\b" + re.escape(w) + r"(s|es)?\b", text) for w in words)


def closeness(category, topic_type):
    """How closely a topic type fits the category: 3 the category itself, 2 a word of the same kind, 1 a closely related
    kind, 0.5 a near spelling, 0 nothing. Ties go to Google's order (the most searched first)."""
    import difflib
    c, t = _singular(category), str(topic_type or "").lower()
    if not t:
        return 0
    if _has([c], t):
        return 3
    g = _group(c)
    if g and _has([g] + CATEGORIES[g], t):
        return 2
    for r in RELATED.get(g, []):
        if _has([r] + CATEGORIES[r], t):
            return 1
    if difflib.get_close_matches(c, re.findall(r"[a-z]+", t), n=1, cutoff=0.8):
        return 0.5
    return 0


SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "llc", "plc", "group", "holdings",
            "holding", "sa", "ag", "nv", "se", "the", "inds", "intl", "international"}


def same_name(keyword, title):
    """Whether a topic's title is the keyword's name ("BED BATH & BEYOND INC" and "Bed Bath & Beyond"), not another thing
    whose type happens to fit ("Frooties Tootsie" for "Tootsie Roll")."""
    import difflib
    norm = lambda x: " ".join(w for w in re.findall(r"[a-z0-9]+", str(x).lower()) if w not in SUFFIXES)  # noqa: E731
    a, b = norm(keyword), norm(title)
    if not a or not b:
        return False
    return a == b or a.startswith(b + " ") or b.startswith(a + " ") or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def _candidates(conn, keyword, category):
    """Google's topics to choose from: for the keyword as it is, and for the keyword with its category ("apple company").
    While none of them is of the category's kind, also with the words of the category's dictionary ("apple corporation",
    "apple business", ...) and then the closely related kinds ("apple brand").
    The keyword itself is never changed: these searches only find more of Google's topics for it. (Google's topic search
    also gives nothing for some single common words, such as "apple", unless the category is added.)"""
    if str(category).strip() == "*":   # older scripts: Google's topics for the keyword only
        return [s for s in (conn.suggestions(keyword) or []) if s.get("mid")]
    cat = str(category).strip()
    group = _group(cat)
    # the category's own words in its dictionary, then the closely related kinds: tried only while no topic of the
    # category's kind has been found, at most a handful (each is one more request to Google)
    more = [w for w in (CATEGORIES.get(group) or []) if w != _singular(cat)][:4] + list(RELATED.get(group) or [])[:2]
    found, seen = [], set()
    for i, words in enumerate([keyword, f"{keyword} {cat}"] + [f"{keyword} {w}" for w in more]):
        if i >= 2 and any(closeness(cat, s.get("type", "")) >= 2 for s in found):
            break   # a topic of the category's kind is already among them
        if i:
            time.sleep(random.uniform(2, 4))   # LASDA's usual pace between requests
        for s in conn.suggestions(words) or []:
            if s.get("mid") and s["mid"] not in seen:
                seen.add(s["mid"])
                found.append(s)
    return found


def _options(found, keyword, category):
    """The topics offered to choose from: those named like the keyword first (Apple, of any kind), then those of the
    category's kind, best fit first; topics with another name and another kind (an author found by "apple organisation")
    are left out."""
    cat = str(category).strip()
    def fit(i, s):
        named = same_name(keyword, s.get("title", ""))
        kind = closeness(cat, s.get("type", "")) if cat != "*" else 0
        return (named, kind, -i)
    ranked = sorted(((fit(i, s), s) for i, s in enumerate(found)), key=lambda x: x[0], reverse=True)
    keep = [s for (named, kind, _), s in ranked if named or kind >= 2] or [s for _, s in ranked]
    return [{"mid": s["mid"], "title": s.get("title", keyword), "type": s.get("type", "")} for s in keep[:12]]


def _match(conn, keyword, category):
    """Google's topic for a keyword of a category: the closest kind first, then the next most closely related; with no
    category, the words as a search term. Returns what to search and how it was found."""
    if str(category).strip().lower() in EXACT:
        return {"search": keyword, "searched_as": keyword, "topic_type": SEARCH_TERM, "topic_id": "", "how": "search term (no category)", "options": []}
    found = _candidates(conn, keyword, category)
    options = _options(found, keyword, category)
    if not found:
        return {"search": keyword, "searched_as": keyword, "topic_type": SEARCH_TERM, "topic_id": "",
                "how": "no Google topic found: searched as a search term", "options": []}
    if str(category).strip() == "*":   # older scripts: Google's first topic, of any kind
        score, best = 3, found[0]
    else:
        # the kind first; a related kind or a near spelling only for a topic of the keyword's own name
        scored = [(c if c >= 2 or same_name(keyword, s.get("title", "")) else 0, -i)
                  for i, s in enumerate(found) for c in [closeness(category, s.get("type", ""))]]
        score, k = max(scored)
        best = found[-k]
    how = ("matches the category" if score >= 2 else "closest related kind" if score > 0 else
           "nothing of a related kind: Google's first topic")
    return {"search": best["mid"], "searched_as": best.get("title", keyword), "topic_type": best.get("type", ""),
            "topic_id": best["mid"], "how": how, "options": options}


def _items(keywords, search="term", prefer=""):
    """Keywords as dicts: from strings ("Nokia", or "Nokia | company"), pairs, or dicts (with a checked match: search etc.)."""
    out, seen = [], set()
    for k in keywords or []:
        if isinstance(k, dict):
            item = {"keyword": str(k.get("keyword", "")).strip(), "category": str(k.get("category") or "").strip(),
                    "fixed": {f: k[f] for f in ("search", "searched_as", "topic_type", "topic_id", "how") if f in k} or None}
        elif isinstance(k, (list, tuple)):
            item = {"keyword": str(k[0]).strip(), "category": str(k[1] if len(k) > 1 else "").strip(), "fixed": None}
        else:
            word, _, cat = str(k).partition("|")
            item = {"keyword": word.strip(), "category": cat.strip(), "fixed": None}
            if not cat.strip() and search == "topic":   # older scripts: one kind for every term
                item["category"] = str(prefer or "").strip() or "*"
        if item["fixed"] is not None and "search" not in item["fixed"]:
            item["fixed"] = None
        pair = (item["keyword"].lower(), item["category"].lower())
        if item["keyword"] and pair not in seen:
            seen.add(pair)
            out.append(item)
    names = [x["keyword"].lower() for x in out]
    for x in out:   # the same keyword in two categories: both kept, told apart by the category
        x["key"] = x["keyword"] if names.count(x["keyword"].lower()) == 1 else f"{x['keyword']} ({x['category'] or 'search term'})"
    return out


def _cooled(pause_file):
    if pause_file.exists():   # Google refused recently: wait out the cooldown first, also after a restart
        until = datetime.fromisoformat(json.loads(pause_file.read_text())["until"])
        if until > _now():
            _wait((until - _now()).total_seconds(), "Google asked LASDA to slow down earlier")


def lasda_match(keywords, name="google_trends", pace=(5, 12), cooldown=(600, 3600), hl="en-US", tz=360, timeout=(20, 60)):
    """Only the matches: for each keyword with a category, Google's topic of the closest kind (one quick request each).
    Saves <name>_lasda/matches.json, which the page shows so the researcher can change a match before the long run."""
    items = _items(keywords)
    work = OUT / f"{name}_lasda"
    (work / "saved").mkdir(parents=True, exist_ok=True)
    file, pause_file = work / "matches.json", work / "saved" / "cooldown.json"
    done = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    conn, failed = _Trends(hl, tz, timeout), {}
    todo = [x for x in items if x["category"].lower() not in EXACT and f"{x['keyword']}|{x['category']}" not in done]
    _say(f"Finding Google's topic for {len(todo)} keyword(s) with a category ({len(items) - len(todo)} need no request or are done).")
    for i, x in enumerate(todo, start=1):
        _cooled(pause_file)
        if i > 1:
            time.sleep(random.uniform(*pace))
        strikes, tries = 0, 0
        while True:
            try:
                got = _match(conn, x["keyword"], x["category"])
                break
            except Exception as exc:   # noqa: BLE001
                if _is_429(exc) and strikes < 4:
                    strikes += 1
                    wait = min(cooldown[0] * 2 ** (strikes - 1), cooldown[1])
                    pause_file.write_text(json.dumps({"until": (_now() + timedelta(seconds=wait)).isoformat()}))
                    _wait(wait, "Google answered 429 Too Many Requests")
                    continue
                tries += 1
                if not _is_429(exc) and tries < 3:   # Google sometimes fails a request (500): try again shortly
                    _say(f"  {x['keyword']}: the request failed ({str(exc)[:80]}); trying again")
                    time.sleep(15 * tries)
                    continue
                got = {"search": x["keyword"], "searched_as": x["keyword"], "topic_type": SEARCH_TERM, "topic_id": "",
                       "how": "could not look it up: Google's topic search failed for this word (try writing it another way, "
                              "e.g. the full name); for now a search term", "options": []}
                break
        pause_file.unlink(missing_ok=True)
        if got["how"].startswith("could not"):
            failed[f"{x['keyword']}|{x['category']}"] = got   # not kept: looked up again next time
        else:
            done[f"{x['keyword']}|{x['category']}"] = got
            file.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        _say(f"  {x['keyword']} ({x['category']}): {got['searched_as']} - {got['topic_type']} [{got['how']}]")
        print(f"LASDA_PROGRESS {i} {len(todo)} {int((len(todo) - i) * (sum(pace) / 2 + 2))}", flush=True)
    rows = []
    for x in items:
        exact = x["category"].lower() in EXACT
        key = f"{x['keyword']}|{x['category']}"
        got = _match(None, x["keyword"], "") if exact else done.get(key) or failed[key]
        rows.append({"keyword": x["keyword"], "category": x["category"], **got})
    file.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "matches_table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    _say(f"Saved the matches of {len(rows)} keyword(s).")
    return rows


def lasda_trends(keywords, geo="", start="2021-01-01", end="2024-12-31", search="term", prefer="", comparable=False, anchor="",
                 batch=4, pace=(60, 120), slowest=(360, 720), cooldown=(1800, 43200), name="google_trends", hl="en-US", tz=360,
                 timeout=(20, 60), every="auto"):
    """Google Trends interest over time (0-100) for each keyword.

    keywords: "Nokia" (the exact words), "Nokia | company", (keyword, category) pairs, or dicts with keyword and category, and
    optionally the checked match (search: the topic id or the words; searched_as, topic_type, topic_id, how). With a category
    LASDA searches Google's topic of the closest kind (the company, the disease, the person); with none, the exact words.
    comparable: False gives each keyword its own 0-100 scale (100 = its own busiest date). True puts them on one scale: sent in
    groups of `batch` with `anchor` ("Costco" or "Costco | company") for the same period, each group rescaled to the anchor.
    every: "auto" (as Google gives it: days up to about 9 months, weeks up to 5 years, months beyond), or "day", "week",
    "month", "year". LASDA never joins periods together: daily data needs a period of 269 days or less, weekly one of 5 years
    or less (Google gives nothing finer for longer periods); weeks, months and years are the average of Google's own values in
    them, from the one request for the whole period.
    pace: seconds to wait between requests (at random within the range). After a 429 or a failed request the pause doubles,
    up to `slowest`, and stays so for the rest of the run, also after a restart.
    Saves <name>.csv (one row per keyword and date: keyword, category, search_term_used_by_google, category_used_by_google,
    date, score, result: your keyword and category, then what Google searched (its topic and the topic's kind, or the words as
    a "Search term"); a keyword Google has no data for gets one row with an empty date and score, and the reason in result) and <name>_terms.csv (what was
    searched for each keyword, and how it went) in OUT. Finished requests are kept in <name>_lasda/saved/, so a stopped run
    goes on from there. search and prefer are for older scripts (one kind for every keyword)."""
    every = _check_every(every, start, end)
    items = _items(keywords, search, prefer)
    if not items:
        raise ValueError("No keywords were given.")
    anchor_item = (_items([anchor]) or [None])[0] if str(anchor).strip() else None
    if comparable and not anchor_item:
        raise ValueError("Comparable scores need an anchor term (a stable, well-known term searched in every group).")
    timeframe = f"{start} {end}"
    out = OUT / f"{name}.csv"
    saved = OUT / f"{name}_lasda" / "saved"
    saved.mkdir(parents=True, exist_ok=True)
    pause_file, state_file = saved / "cooldown.json", saved / "pace.json"
    if state_file.exists():   # slowed down in an earlier run: stay slow
        pace = tuple(max(a, b) for a, b in zip(pace, json.loads(state_file.read_text())["pace"]))

    def slower():
        nonlocal pace
        pace = tuple(min(p * 2, s) for p, s in zip(pace, slowest))
        state_file.write_text(json.dumps({"pace": list(pace)}))
        _say(f"  LASDA now waits {pace[0] / 60:.0f} to {pace[1] / 60:.0f} minutes between requests.")
    conn = _Trends(hl, tz, timeout)
    order, kept = [x["key"] for x in items], ""
    if comparable:   # the anchor goes into every group by itself; if it is also one of the keywords, it stays in the file
        same = next((x for x in items if x["keyword"].lower() == anchor_item["keyword"].lower()
                     and (not anchor_item["category"] or anchor_item["category"].lower() == x["category"].lower())), None)
        if same:
            kept, anchor_item = same["key"], dict(same)
            items = [x for x in items if x is not same]
        anchor_item["key"] = "__anchor__"
    units = ([items[i:i + batch] for i in range(0, len(items), batch)] or [[]]) if comparable else [[x] for x in items]
    files = [saved / f"request_{_ask_id(u, anchor_item if comparable else None, geo, timeframe, hl)}.json" for u in units]
    done = [k for k, f in enumerate(files, start=1) if f.exists()]
    lookups = sum(1 for x in items if not x["fixed"] and x["category"].lower() not in EXACT)
    _say(f"Google Trends: {len(order)} keyword(s), {geo or 'worldwide'}, {timeframe}, "
         f"{'one scale with the anchor ' + repr(anchor_item['keyword']) if comparable else 'each keyword on its own 0-100 scale'}. "
         f"{len(done)} of {len(units)} request(s) already saved.")
    asked, spent = 0, []
    per = (batch if comparable else 1)
    looks = lookups / max(len(items), 1)
    _eta(len(done), len(units), pace, spent, per, looks)
    failed = {}
    for k, unit in enumerate(units, start=1):
        file = files[k - 1]
        if file.exists():
            continue
        _cooled(pause_file)
        if asked:
            _wait(random.uniform(*pace), "Pause between requests, so Google does not block this computer")
        asked += 1
        _say(f"Request {k} of {len(units)}: {', '.join(x['key'] for x in unit) or anchor_item['keyword']}")
        info, strikes, tries, began = [], 0, 0, time.time()
        while True:
            try:
                info = []
                for x in unit + ([anchor_item] if comparable else []):
                    if x["fixed"]:
                        got = {"searched_as": x["keyword"], "topic_type": "", "topic_id": "", "how": "checked by you", **x["fixed"]}
                    else:
                        lookup = x["category"].lower() not in EXACT
                        got = _match(conn, x["keyword"], x["category"])
                        if lookup:
                            time.sleep(random.uniform(2, 5))
                    info.append({"term": x["key"], "keyword": x["keyword"], "category": x["category"],
                                 "searched_as": got["searched_as"], "topic_type": got["topic_type"], "topic_id": got["topic_id"],
                                 "how": got.get("how", ""), "query": got["search"]})
                queries = list(dict.fromkeys(i["query"] for i in info))   # two keywords on one topic: asked once
                frame = conn.interest(queries, timeframe, geo)
                break
            except Exception as exc:   # noqa: BLE001  one failed request must not end the run
                if _is_429(exc):
                    strikes += 1
                    slower()
                    wait = min(cooldown[0] * 2 ** (strikes - 1), cooldown[1])
                    if strikes > 4:
                        raise RuntimeError("Google Trends keeps refusing requests from this computer (429 Too Many Requests). "
                                           f"{sum(f.exists() for f in files)} of {len(units)} request(s) are saved. "
                                           "Run it again later: it goes on from there.")
                    pause_file.write_text(json.dumps({"until": (_now() + timedelta(seconds=wait)).isoformat()}))
                    _wait(wait, "Google answered 429 Too Many Requests")
                    continue
                tries += 1
                if tries == 1:
                    slower()
                if tries >= 3:   # not saved: Google failed, which says nothing about the keyword; the next run asks again
                    frame = None
                    failed[k] = [{"term": x["key"], "keyword": x["keyword"], "category": x["category"], "searched_as": "",
                                  "topic_type": "", "topic_id": "", "how": "", "query": "",
                                  "error": f"Google did not answer ({str(exc)[:200]}); run again later to get it"} for x in unit]
                    _say(f"  Could not get {', '.join(x['key'] for x in unit) or 'the anchor'}: Google did not answer ({exc}). "
                         "Not saved, so running again asks for it again.")
                    break
                _wait(30 * tries, f"Request failed ({str(exc)[:120]})")
        pause_file.unlink(missing_ok=True)
        if k in failed:
            spent.append(time.time() - began)
            continue
        rows = []
        if frame is not None and not frame.empty:
            frame = frame.assign(**{i["term"]: frame[i["query"]] for i in info if i["query"] in frame})[[DATE] + [i["term"] for i in info if i["query"] in frame]]
            rows = frame.assign(**{DATE: frame[DATE].astype(str)}).to_dict("records")
        file.write_text(json.dumps({"unit": [x["key"] for x in unit], "info": info, "rows": rows, "fetched_at": _now().isoformat(),
                                    "asked": {"geo": geo, "period": timeframe}}, ensure_ascii=False))
        _say(f"  saved ({len(rows)} dates)" if rows else f"  {NO_DATA}")
        spent.append(time.time() - began)
        _eta(sum(f.exists() for f in files), len(units), pace, spent, per, looks)
    _combine([[x["key"] for x in u] for u in units], files, out, name, comparable, "__anchor__" if comparable else "", every,
             start=start, failed=failed, kept=kept, order=order)
    if failed:
        _say(f"{len(failed)} request(s) got no answer from Google and are not in the file (see {name}_terms.csv). "
             "Run it again later: only those are asked again.")


def _ask_id(unit, anchor, geo, timeframe, hl):
    """What a request asks, as a short id for its saved file: a saved answer is used again only for the same keywords (with
    their categories and checked matches), anchor, country, period and language."""
    who = lambda x: {"keyword": x["keyword"], "category": x["category"].lower(), "fixed": x["fixed"]}  # noqa: E731
    what = {"terms": [who(x) for x in unit], "anchor": who(anchor) if anchor else None, "geo": geo, "period": timeframe, "hl": hl}
    return hashlib.sha1(json.dumps(what, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def estimate(requests, pace=(60, 120), search="term", per_request=None, terms_per_request=1, lookups=None):
    """Seconds a run of this many requests takes: the pauses between them, and the requests themselves (with a topic lookup
    of 2-5 seconds for each keyword that has a category; lookups = the share of keywords that need one)."""
    share = lookups if lookups is not None else (1 if search == "topic" else 0)
    each = per_request if per_request is not None else 4 + 10 * terms_per_request * share   # a lookup: 2 or more topic searches
    return max(0, requests - 1) * sum(pace) / 2 + requests * each


def _eta(done, total, pace, spent, per, looks=0):
    """The time left, after each request (the page shows it); measured once requests have been made."""
    left = total - done
    seconds = estimate(left, pace, "term", sum(spent) / len(spent) if spent else None, per, looks) if left else 0
    print(f"LASDA_PROGRESS {done} {total} {int(seconds)}", flush=True)
    if left:
        _say(f"  {done} of {total} done; about {_words(seconds)} left")


def _words(seconds):
    h, m = divmod(int(seconds // 60), 60)
    return (f"{h} h {m} min" if h else f"{m} min") if seconds >= 60 else "less than a minute"


GOOGLE_EVERY = ("Google gives days for periods up to about 9 months (269 days), weeks up to 5 years, months beyond; "
                "LASDA does not join shorter periods together, because the pieces would not be on one scale.")


def _check_every(every, start, end):
    every = str(every or "auto").lower()
    if every not in ("auto", "day", "week", "month", "year"):
        raise ValueError(f"every must be auto, day, week, month or year, not {every!r}.")
    days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days
    if every == "day" and days > 269:
        raise ValueError(f"Daily data needs a period of 269 days or less (this one has {days}). {GOOGLE_EVERY}")
    if every == "week" and days > 5 * 366:
        raise ValueError(f"Weekly data needs a period of 5 years or less. {GOOGLE_EVERY}")
    return every


def _every(table, every, start=None):
    """Google's dates as they come, or averaged to weeks (from days), months or years: the score is relative, so the
    average of Google's own values from the one request is the summary. Google's first week can begin a few days before the
    start (26 December for a start on 1 January): a month or year before the start month or year is left out."""
    import pandas as _pd
    d = DATE if DATE in table else "date"
    if every in ("auto", "day"):
        return table
    dates = _pd.to_datetime(table[d])
    if every == "week":
        if len(dates) < 2 or dates.diff().dt.days.median() >= 7:
            return table   # Google already gives weeks
        key = (dates - _pd.to_timedelta((dates.dt.day_of_week + 1) % 7, unit="D")).dt.strftime("%Y-%m-%d")   # weeks from Sunday, as Google's
    else:
        per = "M" if every == "month" else "Y"
        key = dates.dt.to_period(per).dt.start_time.dt.strftime("%Y-%m-%d")
        if start:
            first = _pd.Timestamp(start).to_period(per).start_time.strftime("%Y-%m-%d")
            table, key = table[(key >= first).values], key[key >= first]
    terms = [c for c in table.columns if c != d]
    return table[terms].apply(_pd.to_numeric, errors="coerce").groupby(key.values).mean().round(2).rename_axis(d).reset_index()


def _combine(units, files, out, name, comparable, anchor, every="auto", start=None, failed=None, kept="", order=None):
    """One long table from the saved requests: keyword, category, search_term_used_by_google, category_used_by_google, date,
    score, result (with comparable scores rescaled to
    the anchor of the first group). An anchor that is also one of the keywords is kept, from the first group. Requests Google
    did not answer (`failed`) are listed in <name>_terms.csv with the reason."""
    import pandas as _pd
    if isinstance(files, Path):   # older scripts passed the saved folder
        files = [files / f"unit_{k}.json" for k in range(1, len(units) + 1)]
    failed = failed or {}
    table, meta, ref, who = None, [], None, {}
    for k, unit in enumerate(units, start=1):
        if k in failed or not files[k - 1].exists():
            for x in failed.get(k, []):
                who[x["term"]] = x
                meta.append({"_term": x["term"], "keyword": x["keyword"], "category": x["category"], "searched_as": "", "topic_type": "", "topic_id": "",
                             "how_matched": "", "request": k, "scale_factor": "", "status": x["error"], "fetched_at": ""})
            continue
        got = json.loads(files[k - 1].read_text())
        part = _pd.DataFrame(got["rows"])
        if not part.empty and DATE not in part:
            part = part.rename(columns={"date": DATE})   # saved by an older LASDA
        factor = 1.0
        if comparable and not part.empty and anchor in part:
            level = part[anchor].astype(float).mean()
            if ref is None:
                ref = level
            factor = ref / level if level else float("nan")
        cols = [t for t in unit if t in part]
        for x in got["info"]:
            if x["term"] == anchor and comparable:
                if not kept or kept in who:
                    continue
                x = {**x, "term": kept}
                if anchor in part:
                    part = part.assign(**{kept: part[anchor]})
                    cols = [kept] + cols
            status = x.get("error") or ("ok" if not part.empty and x["term"] in part else "no data")   # (the terms file keeps "no data")
            who[x["term"]] = x
            meta.append({"_term": x["term"], "keyword": x.get("keyword", x["term"]), "category": x.get("category", ""), "searched_as": x["searched_as"],
                         "topic_type": x["topic_type"], "topic_id": x["topic_id"], "how_matched": x.get("how", ""), "request": k,
                         "scale_factor": round(factor, 4) if comparable else "", "status": status, "fetched_at": got["fetched_at"]})
        if part.empty:
            continue
        keep = part[[DATE] + cols].copy()
        for t in cols:
            keep[t] = (keep[t].astype(float) * factor).round(2) if comparable else keep[t]
        table = keep if table is None else table.merge(keep, on=DATE, how="outer")
    if table is None and failed:
        raise RuntimeError("Google did not answer any of the requests (it may be down for a while). Nothing is saved as "
                           "\"no data\": run it again later.")
    rank = {t: i for i, t in enumerate(order or [])}
    used = lambda x: who[x].get("searched_as") or who[x].get("keyword", x)   # noqa: E731
    kind = lambda x: SEARCH_TERM if (who[x].get("topic_type") or "exact words") == "exact words" else who[x]["topic_type"]   # noqa: E731
    cols = ["keyword", "category", "search_term_used_by_google", "category_used_by_google", "date", "score", "result"]
    parts = []
    if table is not None:
        table = _every(table.sort_values(DATE), every, start)
        terms = [c for c in table.columns if c != DATE]
        long = table.melt(id_vars=DATE, value_vars=terms, var_name="__term__", value_name="__score__").dropna(subset=["__score__"])
        t = long["__term__"]
        parts.append(_pd.DataFrame({"keyword": t.map(lambda x: who[x].get("keyword", x)), "category": t.map(lambda x: who[x].get("category", "")),
                                    "search_term_used_by_google": t.map(used), "category_used_by_google": t.map(kind),
                                    "date": long[DATE], "score": long["__score__"], "result": "data found", "_t": t}))
    # Checked, and Google has nothing (or did not answer): one row each, so the file shows every keyword and why
    empty = [m for m in meta if m["status"] != "ok" and (table is None or m["_term"] not in table.columns)]
    if empty:
        parts.append(_pd.DataFrame([{"keyword": m["keyword"], "category": m["category"],
                                     "search_term_used_by_google": used(m["_term"]) if m["searched_as"] else m["keyword"],
                                     "category_used_by_google": kind(m["_term"]) if m["searched_as"] else "",
                                     "date": None, "score": None, "_t": m["_term"],
                                     "result": NO_DATA if m["status"] == "no data" else f"not received: {m['status']} (run it again later)"}
                                    for m in empty]))
    long = _pd.concat(parts, ignore_index=True)
    long["_o"] = long["_t"].map(lambda x: rank.get(x, len(rank)))
    long = long.sort_values(["_o", "date"], kind="stable", na_position="first")[cols]
    long.to_csv(out, index=False)
    meta.sort(key=lambda m: rank.get(m["_term"], len(rank)))
    _pd.DataFrame(meta).drop(columns="_term").to_csv(OUT / f"{name}_terms.csv", index=False)
    note = " Scores are on one scale, relative to the anchor." if comparable else " Each keyword has its own 0-100 scale."
    per = {"week": " Each date is a week.", "month": " Each date is a month (the average of Google's values in it).",
           "year": " Each date is a year (the average of Google's values in it)."}
    found = long[long["result"] == "data found"]
    nodata = [f"{m['keyword']} ({m['category']})" if m["category"] else m["keyword"] for m in empty]
    _say(f"Saved {out.name}: {len(found)} rows of data ({found['keyword'].nunique()} keywords x "
         f"{table.shape[0] if table is not None else 0} dates).{note if len(found) else ''}{per.get(every, '') if len(found) else ''}"
         + (f" No data from Google Trends for {len(nodata)}, listed in the file with the reason: {', '.join(nodata)}." if nodata else ""))
