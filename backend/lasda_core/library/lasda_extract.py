# LASDA extraction library for Python (written and tested by LASDA; do not change).
#
# lasda_trends(...) downloads Google Trends interest over time for a list of search terms or topics. It is slow on purpose:
# Google Trends has no official open API (pytrends reads the public website), and it answers fast requests with
# "429 Too Many Requests". So LASDA waits between requests, waits much longer after a 429, saves every finished term at once,
# and a stopped run goes on where it ended. It never rotates IP addresses, proxies or browser identities to get round
# Google's limits.
import json
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as _pd

COMPANY = r"\b(company|corporation|business|organization|manufacturer|retailer|brand)\b"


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
        t = self.make()
        t.build_payload(kw_list=list(terms), timeframe=timeframe, geo=geo)
        df = t.interest_over_time()
        if df is None or df.empty:
            return _pd.DataFrame()
        return df.drop(columns=[c for c in ("isPartial",) if c in df.columns]).reset_index().rename(columns={df.index.name or "index": "date"})


def _topic(conn, term, prefer):
    """The Google Trends topic for a term ("Bed Bath & Beyond", Online retail company, /m/07z_r3). Google lists the most
    searched first: without a kind asked for, that one; with a kind ("company", "disease", "person"), the first of that kind
    (an exact name can be a rare entity). Returns (what to search, title, type, topic id)."""
    found = conn.suggestions(term) or []
    if str(prefer or "").strip():
        pattern = re.compile(COMPANY if prefer.strip().lower() in ("company", "companies", "firm", "firms") else re.escape(prefer.strip()), re.I)
        for s in found:
            if s.get("mid") and pattern.search(str(s.get("type", ""))):
                return s["mid"], s.get("title", term), s.get("type", ""), s["mid"]
    if found and found[0].get("mid"):
        miss = " (no topic of the kind asked for: Google's first)" if str(prefer or "").strip() else ""
        return found[0]["mid"], found[0].get("title", term), found[0].get("type", "") + miss, found[0]["mid"]
    return term, term, "no topic found: searched as the exact term", ""


def lasda_trends(terms, geo="", start="2021-01-01", end="2024-12-31", search="term", prefer="", comparable=False, anchor="",
                 batch=4, pace=(60, 120), slowest=(360, 720), cooldown=(1800, 43200), name="google_trends", hl="en-US", tz=360,
                 timeout=(20, 60), every="auto"):
    """Google Trends interest over time (0-100) for each term.

    search: "term" sends each term exactly as written; "topic" first finds Google's topic for it (the thing rather than the
    word: the company, the disease, the person) and searches that. prefer: the kind of topic to prefer, e.g. "company" or
    "disease" (empty: the topic Google lists first, the most searched).
    comparable: False gives each term its own 0-100 scale (100 = its own busiest week). True puts the terms on one scale:
    they are sent in groups of `batch` together with `anchor`, and each group is rescaled so that the anchor matches.
    every: "auto" (as Google gives it: days up to about 9 months, weeks up to 5 years, months beyond), or "day", "week",
    "month", "year". Months and years are the average of Google's days or weeks in them; days need a period of 269 days or less,
    weeks one of 5 years or less (Google gives nothing finer for longer periods).
    pace: seconds to wait between requests (at random within the range). After a 429 or a failed request the pause doubles,
    up to `slowest`, and stays so for the rest of the run, also after a restart.
    Saves <name>.csv (one row per date, one column per term) and <name>_terms.csv (what was searched for each term, and how
    it went) in OUT. Finished requests are kept in <name>_lasda/saved/, so a stopped run goes on from there."""
    every = _check_every(every, start, end)
    terms = list(dict.fromkeys(str(t).strip() for t in terms if str(t).strip()))
    if not terms:
        raise ValueError("No search terms were given.")
    if comparable and not str(anchor).strip():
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
    if comparable:   # the anchor goes into every group by itself
        terms = [t for t in terms if t.lower() != str(anchor).strip().lower()]
    units = [terms[i:i + batch] for i in range(0, len(terms), batch)] if comparable else [[t] for t in terms]
    done = [k for k in range(1, len(units) + 1) if (saved / f"unit_{k}.json").exists()]
    left = len(units) - len(done)
    _say(f"Google Trends: {len(terms)} term(s), {geo or 'worldwide'}, {timeframe}, "
         f"{'one scale with the anchor ' + repr(anchor) if comparable else 'each term on its own 0-100 scale'}. "
         f"{len(done)} of {len(units)} request(s) already saved.")
    asked, spent = 0, []
    _eta(len(done), len(units), pace, spent, search, batch if comparable else 1)
    for k, unit in enumerate(units, start=1):
        file = saved / f"unit_{k}.json"
        if file.exists():
            continue
        if pause_file.exists():   # Google refused recently: wait out the cooldown first, also after a restart
            until = datetime.fromisoformat(json.loads(pause_file.read_text())["until"])
            if until > _now():
                _wait((until - _now()).total_seconds(), "Google asked LASDA to slow down earlier")
        if asked:
            _wait(random.uniform(*pace), "Pause between requests, so Google does not block this computer")
        asked += 1
        _say(f"Request {k} of {len(units)}: {', '.join(unit)}")
        info, strikes, tries, began = [], 0, 0, time.time()
        while True:
            try:
                info = []
                for term in unit + ([anchor] if comparable else []):
                    if search == "topic":
                        query, title, kind, mid = _topic(conn, term, prefer)
                        time.sleep(random.uniform(2, 5))
                    else:
                        query, title, kind, mid = term, term, "exact term", ""
                    info.append({"term": term, "searched_as": title, "topic_type": kind, "topic_id": mid, "query": query})
                frame = conn.interest([x["query"] for x in info], timeframe, geo)
                break
            except Exception as exc:   # noqa: BLE001  one failed request must not end the run
                if _is_429(exc):
                    strikes += 1
                    slower()
                    wait = min(cooldown[0] * 2 ** (strikes - 1), cooldown[1])
                    if strikes > 4:
                        raise RuntimeError("Google Trends keeps refusing requests from this computer (429 Too Many Requests). "
                                           f"{k - 1} of {len(units)} request(s) are saved. Run it again later: it goes on from there.")
                    pause_file.write_text(json.dumps({"until": (_now() + timedelta(seconds=wait)).isoformat()}))
                    _wait(wait, "Google answered 429 Too Many Requests")
                    continue
                tries += 1
                if tries == 1:
                    slower()
                if tries >= 3:
                    frame = None
                    info = [{"term": t, "searched_as": "", "topic_type": "", "topic_id": "", "query": "", "error": str(exc)[:300]} for t in unit]
                    _say(f"  Could not get {', '.join(unit)}: {exc}")
                    break
                _wait(30 * tries, f"Request failed ({str(exc)[:120]})")
        pause_file.unlink(missing_ok=True)
        rows = []
        if frame is not None and not frame.empty:
            frame = frame.rename(columns={x["query"]: x["term"] for x in info})
            rows = frame.assign(date=frame["date"].astype(str)).to_dict("records")
        file.write_text(json.dumps({"unit": unit, "info": info, "rows": rows, "fetched_at": _now().isoformat()}, ensure_ascii=False))
        _say(f"  saved ({len(rows)} dates)" if rows else "  no data (Google Trends has too few searches for this term)")
        spent.append(time.time() - began)
        _eta(len([x for x in saved.glob("unit_*.json")]), len(units), pace, spent, search, batch if comparable else 1)
    _combine(units, saved, out, name, comparable, anchor, every)


def estimate(requests, pace=(60, 120), search="term", per_request=None, terms_per_request=1):
    """Seconds a run of this many requests takes: the pauses between them, and the requests themselves."""
    each = per_request if per_request is not None else 4 + (6 * terms_per_request if search == "topic" else 0)
    return max(0, requests - 1) * sum(pace) / 2 + requests * each


def _eta(done, total, pace, spent, search, per):
    """The time left, after each request (the page shows it); measured once requests have been made."""
    left = total - done
    seconds = estimate(left, pace, search, sum(spent) / len(spent) if spent else None, per) if left else 0
    print(f"LASDA_PROGRESS {done} {total} {int(seconds)}", flush=True)
    if left:
        _say(f"  {done} of {total} done; about {_words(seconds)} left")


def _words(seconds):
    h, m = divmod(int(seconds // 60), 60)
    return (f"{h} h {m} min" if h else f"{m} min") if seconds >= 60 else "less than a minute"


GOOGLE_EVERY = "Google gives days for periods up to about 9 months (269 days), weeks up to 5 years, months beyond."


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


def _every(table, every):
    """Google's dates as they come, or averaged to months or years (the score is relative, so the average is the summary)."""
    if every in ("auto", "day", "week"):
        return table
    dates = _pd.to_datetime(table["date"])
    key = dates.dt.to_period("M" if every == "month" else "Y").dt.start_time.dt.strftime("%Y-%m-%d")
    terms = [c for c in table.columns if c != "date"]
    return table[terms].apply(_pd.to_numeric, errors="coerce").groupby(key).mean().round(2).rename_axis("date").reset_index()


def _combine(units, saved, out, name, comparable, anchor, every="auto"):
    """One table from the saved requests: a date column and one column per term (with comparable scores, rescaled to the
    anchor of the first group)."""
    table, meta, ref = None, [], None
    for k, unit in enumerate(units, start=1):
        got = json.loads((saved / f"unit_{k}.json").read_text())
        part = _pd.DataFrame(got["rows"])
        factor = 1.0
        if comparable and not part.empty:
            level = part[anchor].astype(float).mean()
            if ref is None:
                ref = level
            factor = ref / level if level else float("nan")
        for x in got["info"]:
            if x["term"] == anchor and comparable:
                continue
            status = x.get("error") or ("ok" if not part.empty and x["term"] in part else "no data")
            meta.append({"term": x["term"], "searched_as": x["searched_as"], "topic_type": x["topic_type"], "topic_id": x["topic_id"],
                         "request": k, "scale_factor": round(factor, 4) if comparable else "", "status": status, "fetched_at": got["fetched_at"]})
        if part.empty:
            continue
        keep = part[["date"] + [t for t in unit if t in part]].copy()
        for t in unit:
            if t in keep:
                keep[t] = (keep[t].astype(float) * factor).round(2) if comparable else keep[t]
        table = keep if table is None else table.merge(keep, on="date", how="outer")
    if table is None:
        raise RuntimeError("Google Trends returned no data for any of the terms.")
    table = _every(table.sort_values("date"), every)
    table.to_csv(out, index=False)
    _pd.DataFrame(meta).to_csv(OUT / f"{name}_terms.csv", index=False)
    note = " Scores are on one scale, relative to the anchor." if comparable else " Each term has its own 0-100 scale."
    per = {"month": " Each row is a month (the average of Google's values in it).", "year": " Each row is a year (the average of Google's values in it)."}
    _say(f"Saved {out.name}: {len(table)} dates x {table.shape[1] - 1} terms.{note}{per.get(every, '')}")
