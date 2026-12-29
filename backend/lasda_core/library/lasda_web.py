"""LASDA's web page reader (Step 2: data from web pages), loaded by the extraction script LASDA writes.

LASDA fetches every page itself; the code model's extract() only reads a page LASDA already has. So the rules hold whatever
the model writes:
- public pages only: no logins, no CAPTCHA, no way around a block (a site that blocks automated reading is left alone);
- each site's robots.txt is followed, and LASDA waits between pages of one site (longer when the site asks for it);
- LASDA says who it is: its user agent names LASDA and its web page;
- every page read is kept in <name>_lasda/pages/, so running the script again gives the same data (fresh=True reads the
  pages again from the web).
Pages that fill in their content in the browser are read in LASDA's browser (Playwright's Chromium, downloaded once into
LASDA's own folder)."""
import csv
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

HERE = Path(__file__).resolve().parent      # <folder>/<name>_lasda: the script, this library, the saved pages
OUT = HERE.parent                           # the folder the researcher chose: the data file goes here
AGENT = "LASDA-research/1.0 (+https://siva-insights.github.io/lasda/)"
PAUSE = (3, 6)                              # seconds between two pages of one site (more if its robots.txt asks)
TIMEOUT = 30
MAX_BYTES = 20_000_000
# What a "you have been stopped" page says (looked for only when the page has little text)
BLOCK_WORDS = re.compile(r"captcha|are you a robot|not a robot|verify (that )?you are (a )?human|unusual traffic|access denied|"
                         r"checking if the site connection is secure|enable javascript and cookies to continue|request blocked|"
                         r"pardon our interruption|bot detection", re.I)
# The markup of bot checks that run in the browser before a site shows anything (Cloudflare, AWS WAF, Imperva, PerimeterX,
# DataDome): reading such a page in a browser would be getting around the check, so it counts as a block
BLOCK_MARKUP = re.compile(r'id="challenge-(container|form|running)"|challenge-platform|cf[-_]chl|awswaf|aws-waf-token|_incapsula_|'
                          r'px-captcha|perimeterx|captcha-delivery|datadome|challenges\.cloudflare\.com', re.I)
SKIP = {"script", "style", "noscript", "svg", "iframe", "template", "link", "meta", "head", "path", "picture", "source"}
CHROME = {"header", "footer", "nav", "aside"}   # the site's own menus: left out of the outline


class Refused(Exception):
    """LASDA does not read this page (robots.txt, a login)."""


class Blocked(Exception):
    """The site blocks automated reading: LASDA leaves the whole site alone."""


class PageFailed(Exception):
    """The page could not be read (not found, a server error, no connection)."""


# ---------- small helpers for the extraction code ----------

def text(el):
    """The text of an element (or a string), with spaces cleaned; "" for None."""
    if el is None:
        return ""
    s = el if isinstance(el, str) else el.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", s).strip()


def number(s):
    """The first number in a text (or an element), or None: "8,5" and "1,234" are read as 8.5 and 1234."""
    s = text(s) if not isinstance(s, (int, float)) else s
    if isinstance(s, (int, float)):
        return s
    m = re.search(r"-?\d[\d,.\s]*", s.replace("\u00a0", " "))
    if not m:
        return None
    v = m.group(0).strip().replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", v):
        v = v.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", v):
        v = v.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d+,\d+", v):
        v = v.replace(",", ".")
    v = v.rstrip(".,")
    try:
        f = float(v)
    except ValueError:
        return None
    return int(f) if f.is_integer() and "." not in v else f


def _soup(html):
    from bs4 import BeautifulSoup
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:   # lxml missing: Python's own parser
        return BeautifulSoup(html, "html.parser")


class Page:
    """One page LASDA has read. extract(page) and next_page(page) get this."""

    def __init__(self, url, html, link=None, number=1):
        self.url, self.html, self.link, self.number = url, html, link, number
        self.soup = _soup(html)

    def select(self, css):
        return self.soup.select(css)

    def select_one(self, css):
        return self.soup.select_one(css)

    def absolute(self, href):
        return urllib.parse.urljoin(self.url, href) if href else None

    def tables(self):
        """The page's <table>s as pandas DataFrames."""
        import pandas as pd
        try:
            return pd.read_html(StringIO(self.html))
        except (ValueError, ImportError):
            return []

    def jsonld(self):
        """The page's structured data (schema.org JSON-LD) as a list of dicts."""
        found = []
        for s in self.soup.select('script[type="application/ld+json"]'):
            try:
                d = json.loads(s.string or s.get_text() or "")
            except ValueError:
                continue
            for x in (d if isinstance(d, list) else [d]):
                if isinstance(x, dict) and isinstance(x.get("@graph"), list):
                    found.extend(g for g in x["@graph"] if isinstance(g, dict))
                elif isinstance(x, dict):
                    found.append(x)
        return found

    def text(self):
        return visible_text(self.html)


def visible_text(html):
    soup = _soup(html)
    for t in soup(["script", "style", "noscript", "template", "svg"]):
        t.decompose()
    return text(soup.get_text(" ", strip=True))


def looks_empty(html):
    """True when a page arrives (almost) empty and fills itself in later in the browser."""
    soup = _soup(html)
    said = " ".join(t.get_text(" ", strip=True) for t in soup("noscript"))
    for t in soup(["script", "style", "noscript", "template", "svg"]):
        t.decompose()
    n = len(text(soup.get_text(" ", strip=True)))
    return n < 600 or (n < 3000 and bool(re.search(r"enable javascript|javascript is (disabled|required)|requires? javascript", said, re.I)))


# ---------- reading pages: robots.txt, pauses, saved copies ----------

_ROBOTS, _LAST, _PW = {}, {}, {}


def _site(url):
    p = urllib.parse.urlsplit(url)
    return f"{p.scheme}://{p.netloc}"


def _robots(url):
    site = _site(url)
    if site not in _ROBOTS:
        rp = urllib.robotparser.RobotFileParser()
        try:
            req = urllib.request.Request(site + "/robots.txt", headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                rp.parse(r.read(2_000_000).decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                rp.disallow_all = True    # the rules are hidden: read as "no"
            elif e.code >= 500:
                rp.disallow_all = True    # the site could not say: wait for it rather than guess
            else:
                rp.allow_all = True       # no robots.txt: no rules
        except (urllib.error.URLError, OSError, ValueError):
            rp.allow_all = True           # no answer at all: the page itself will fail with a clear reason
        rp.modified()
        _ROBOTS[site] = rp
    return _ROBOTS[site]


def _wait(url, rp):
    site = _site(url)
    asked = rp.crawl_delay(AGENT) or 0
    delay = max(random.uniform(*PAUSE), float(asked))
    last = _LAST.get(site)
    if last:
        time.sleep(max(0.0, last + delay - time.time()))


def _decode(raw, charset):
    if not charset:
        m = re.search(rb'<meta[^>]+charset=["\']?([\w-]+)', raw[:4000], re.I)
        charset = m.group(1).decode() if m else "utf-8"
    try:
        return raw.decode(charset, "replace")
    except LookupError:
        return raw.decode("utf-8", "replace")


def _plain(url):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                                               "Accept-Language": "en"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.status, _decode(r.read(MAX_BYTES), r.headers.get_content_charset()), r.geturl(), r.headers.get("Retry-After")
    except urllib.error.HTTPError as e:
        return e.code, _decode(e.read(200_000), None), url, e.headers.get("Retry-After") if e.headers else None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise PageFailed(f"no connection to the site ({getattr(e, 'reason', e)})")


def _browser(url):
    if "page" not in _PW:
        if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):   # LASDA's own copy of the browser
            home = Path(os.environ.get("LASDA_HOME") or Path.home() / ".lasda")
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(home / "browser")
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise RuntimeError("LASDA's browser is not installed. In Step 2 click Download the browser (once), then run again.")
        pw = sync_playwright().start()
        b = pw.chromium.launch(headless=True)
        first = b.new_page()
        ua = first.evaluate("navigator.userAgent") + " " + AGENT   # the browser's own name, and LASDA's
        first.close()
        ctx = b.new_context(user_agent=ua, locale="en-US")
        _PW.update(pw=pw, browser=b, page=ctx.new_page())
    page = _PW["page"]
    try:
        resp = page.goto(url, wait_until="domcontentloaded", timeout=45000)
    except Exception as e:
        raise PageFailed(f"the page did not open in the browser ({str(e).splitlines()[0][:160]})")
    for wait in (15000, 5000):
        try:
            page.wait_for_load_state("networkidle", timeout=wait)
        except Exception:
            pass   # some pages never go quiet: what is there is read
        if wait == 15000:
            for _ in range(4):   # lists that load as you scroll
                page.mouse.wheel(0, 2500)
                page.wait_for_timeout(700)
    return (resp.status if resp else 200), page.content(), page.url, (resp.headers.get("retry-after") if resp else None)


def _close_browser():
    if _PW:
        try:
            _PW["browser"].close()
            _PW["pw"].stop()
        except Exception:
            pass
        _PW.clear()


def _index():
    f = HERE / "pages" / "pages.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _keep(url, html, final, how, status):
    pages = HERE / "pages"
    pages.mkdir(exist_ok=True)
    name = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16] + ".html"
    (pages / name).write_text(html, encoding="utf-8")
    idx = _index()
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    idx[url] = {"file": name, "url": final, "how": how, "status": status, "read_at": when}
    (pages / "pages.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return when


def get(url, browser=False, fresh=False):
    """(html, the address it ended at, how: "plain"/"browser", or "saved plain"/"saved browser" for a saved copy, when it was
    read). Saved copies are used unless fresh."""
    idx = _index().get(url)
    if idx and not fresh and (idx["how"] == "browser" or not browser) and (HERE / "pages" / idx["file"]).exists():
        return (HERE / "pages" / idx["file"]).read_text(encoding="utf-8"), idx["url"], "saved " + idx["how"], idx["read_at"]
    if not re.match(r"https?://", url, re.I):
        raise PageFailed("this is not a web address (it must start with http:// or https://)")
    rp = _robots(url)
    if not rp.can_fetch(AGENT, url):
        raise Refused("the site's robots.txt asks automated readers not to open this page, so LASDA does not")
    for attempt in (1, 2):
        _wait(url, rp)
        try:
            status, html, final, retry = (_browser if browser else _plain)(url)
        finally:
            _LAST[_site(url)] = time.time()
        if status == 429 and attempt == 1:   # asked to slow down: wait as asked (at most 5 minutes), then once more
            delay = int(retry) if str(retry or "").isdigit() else 60
            print(f"The site asked LASDA to slow down: waiting {min(delay, 300)} s", flush=True)
            time.sleep(min(delay, 300))
            continue
        break
    if status in (401, 407):
        raise Refused("the page needs a login; LASDA reads only public pages")
    seen = visible_text(html) if status < 400 else ""
    checked = status < 400 and len(seen) < 2500 and (BLOCK_WORDS.search(seen) or BLOCK_MARKUP.search(html[:300_000]))
    if status in (403, 429, 451) or checked:
        raise Blocked("the site blocks automated reading (it answered "
                      + (f"{status}" if status >= 400 else "with a robot check") + "); LASDA leaves it alone and does not get around a block")
    if status in (404, 410):
        raise PageFailed(f"the page was not found ({status})")
    if status >= 400:
        raise PageFailed(f"the site answered with an error ({status})")
    return html, final, "browser" if browser else "plain", _keep(url, html, final, "browser" if browser else "plain", status)


# ---------- the links ----------

def lasda_links(src, column=None):
    """The links to read: a list of addresses, or a file in the data folder (CSV or Excel) and its column of links.
    A file's other columns are kept: they go into every row of that link."""
    if isinstance(src, (list, tuple)):
        items = []
        for x in src:
            if isinstance(x, dict) and "link" in x:
                items.append({"link": str(x["link"]).strip(), "keep": x.get("keep") or {}})
            elif str(x).strip():
                items.append({"link": str(x).strip(), "keep": {"link": str(x).strip()}})
        return items
    import pandas as pd
    path = OUT / src
    t = pd.read_excel(path, dtype=object) if path.suffix.lower() in (".xlsx", ".xls", ".xlsm") else \
        pd.read_csv(path, dtype=object, sep=None, engine="python", encoding="utf-8-sig")
    if (column is not None and column not in t.columns) or (len(t.columns) == 1 and ":" in str(t.columns[0])):
        t = pd.read_csv(path, dtype=object, encoding="utf-8-sig")   # one column of addresses: their ':' and '/' are no separator
    if column is None:
        column = next((c for c in t.columns if t[c].astype(str).str.match(r"https?://").mean() > 0.5), t.columns[0])
    items = []
    for _, r in t.iterrows():
        link = str(r[column]).strip() if r[column] is not None and str(r[column]) != "nan" else ""
        if link:
            items.append({"link": link, "keep": {c: (None if str(r[c]) == "nan" else r[c]) for c in t.columns}})
    return items


def _rows(got):
    if got is None:
        return []
    if hasattr(got, "to_dict") and hasattr(got, "columns"):   # a DataFrame
        return got.to_dict("records")
    if isinstance(got, dict):
        return [got]
    return [r for r in got if isinstance(r, dict)]


def _words(sec):
    sec = int(sec)
    if sec < 60:
        return "less than a minute"
    h, m = divmod(round(sec / 60), 60)
    return f"{h} h {m} min" if h else f"{m} min"


# ---------- the run ----------

def lasda_web(links, extract, next_page=None, pages=1, browser=False, name="web_data", fresh=False):
    """Read each link (and up to `pages` pages from it, following next_page), run extract() on each page, and save one
    table: the link's own columns, what extract() found, the page's address and when it was read.

    Saved: <name>.csv in the data folder, <name>_failed.csv (the pages that could not be read, and why), and in
    <name>_lasda/ a summary and the pages themselves. With LASDA_WEB_TRY=n (LASDA's "Try" button) only the first n links
    and at most 2 pages each are read, a mistake in extract() stops the run, and the rows go to try.json instead."""
    try_n = int(os.environ.get("LASDA_WEB_TRY") or 0)
    items = lasda_links(links)
    pages = max(1, int(pages or 1))
    if try_n:
        items, pages = items[:try_n], min(pages, 2)
    rows, failed, per_link, empty, blocked = [], [], [], [], {}
    start = time.time()
    print(f"LASDA_PROGRESS 0 {len(items)} {round(len(items) * pages * sum(PAUSE) / 2)}", flush=True)
    try:
        for k, it in enumerate(items, 1):
            url, n, got, seen = it["link"], 0, 0, set()
            while url and n < pages and url not in seen:
                seen.add(url)
                n += 1
                site = _site(url)
                if site in blocked:
                    failed.append({"link": it["link"], "page": url, "reason": blocked[site]})
                    break
                try:
                    html, final, how, when = get(url, browser, fresh)
                except Blocked as e:
                    blocked[site] = str(e)
                    failed.append({"link": it["link"], "page": url, "reason": str(e)})
                    print(f"{site}: {e}", flush=True)
                    break
                except (Refused, PageFailed) as e:
                    failed.append({"link": it["link"], "page": url, "reason": str(e)})
                    print(f"{url}: {e}", flush=True)
                    break
                page = Page(final, html, it["link"], n)
                if try_n:
                    found = _rows(extract(page))   # a mistake stops the try: LASDA shows it to the code model
                else:
                    try:
                        found = _rows(extract(page))
                    except Exception as e:
                        failed.append({"link": it["link"], "page": url, "reason": f"the extraction code stopped on this page ({type(e).__name__}: {e})"})
                        print(f"{url}: the extraction code stopped ({type(e).__name__}: {e})", flush=True)
                        break
                if not found and not browser and looks_empty(html):
                    empty.append(url)
                for r in found:
                    row = dict(it["keep"])
                    for key, v in r.items():
                        if key in ("page_url", "read_at") or (key == "link" and row.get("link") == v):
                            continue   # LASDA adds these itself
                        if isinstance(v, (list, tuple, set)):   # e.g. a quote's tags: one cell, "a; b; c"
                            v = "; ".join(text(str(x)) for x in v)
                        elif isinstance(v, dict):
                            v = json.dumps(v, ensure_ascii=False, default=str)
                        row[key if key not in row else f"{key}_page"] = v
                    row["page_url"], row["read_at"] = final, when
                    rows.append(row)
                got += len(found)
                print(f"{url}: {len(found)} row{'' if len(found) == 1 else 's'} ({'saved copy' if how.startswith('saved') else 'read now'})", flush=True)
                url = None
                if next_page and n < pages:
                    nxt = next_page(page)
                    url = page.absolute(nxt) if nxt else None
            per_link.append({"link": it["link"], "pages": n, "rows": got})
            per = (time.time() - start) / k
            print(f"LASDA_PROGRESS {k} {len(items)} {round(per * (len(items) - k))}", flush=True)
    finally:
        _close_browser()
    columns = list(dict.fromkeys(c for r in rows for c in r))
    summary = {"rows": len(rows), "links": len(items), "per_link": per_link, "failed": failed, "empty": empty,
               "browser": bool(browser), "columns": columns}
    if try_n:
        summary["sample"] = [[r.get(c) for c in columns] for r in rows[:100]]
        (HERE / "try.json").write_text(json.dumps(summary, default=str, indent=1), encoding="utf-8")
        return summary
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in columns])
    bad = OUT / f"{name}_failed.csv"
    if failed:
        with open(bad, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["link", "page", "reason"])
            w.writeheader()
            w.writerows(failed)
    elif bad.exists():
        bad.unlink()
    (HERE / "summary.json").write_text(json.dumps(summary, default=str, indent=1), encoding="utf-8")
    print(f"Saved {len(rows)} rows from {len(items)} link(s) to {name}.csv" + (f"; {len(failed)} page(s) could not be read" if failed else ""))
    return summary


# ---------- what the code model sees of a page ----------

def _sig(el, ids=True):
    s = el.name
    if ids and el.get("id"):
        s += "#" + str(el["id"])[:40]
    cls = el.get("class") or []
    if cls:
        s += "." + ".".join(cls[:3])
    for a in ("itemprop", "data-testid", "data-test", "aria-label", "role", "rel", "datetime", "type"):
        v = el.get(a)
        if v and (ids or a in ("itemprop", "data-testid", "data-test")):
            v = " ".join(v) if isinstance(v, list) else str(v)
            s += f'[{a}="{v[:40]}"]'
    if ids and el.name == "a" and el.get("href"):
        s += f' href="{str(el["href"])[:80]}"'
    for a in ("title", "alt", "content", "value"):   # values that are often wanted, and not in the text
        if ids and el.get(a) and str(el.get(a)).strip():
            s += f' {a}="{str(el[a])[:60]}"'
    return s


def _own(el):
    from bs4 import NavigableString
    t = " ".join(str(c) for c in el.children if isinstance(c, NavigableString) and type(c).__name__ == "NavigableString")
    t = text(t)
    return t[:80] + ("…" if len(t) > 80 else "")


def _kids(el):
    from bs4 import Tag
    return [c for c in el.children if isinstance(c, Tag) and c.name not in SKIP and c.name not in CHROME and c.get("role") != "navigation"]


def _walk(el, depth, lines, groups, path, budget):
    kids = _kids(el)
    own = _own(el)
    plain = not el.attrs and not own and len(kids) == 1
    if not plain:
        if budget[0] > 0:
            line = " " * min(depth, 16) + _sig(el) + (f' "{own}"' if own else "")
            lines.append(line)
            budget[0] -= len(line) + 1
        depth += 1
        path = path + [_sig(el, ids=False)]
    i = 0
    while i < len(kids):
        j = i
        while j + 1 < len(kids) and _sig(kids[j + 1], False) == _sig(kids[i], False):
            j += 1
        run = j - i + 1
        if run >= 3:
            groups.append((run, path, kids[i]))
        for kid in kids[i:i + (2 if run > 2 else run)]:
            _walk(kid, depth, lines, groups, path, budget)
        for kid in kids[i + 2:j + 1] if run > 2 else []:   # not shown, but lists inside them still count
            _walk(kid, depth, [], groups, path, [0])
        if run > 2 and budget[0] > 0:
            lines.append(" " * min(depth, 16) + f"… {run - 2} more {_sig(kids[i], False)} like these")
        i = j + 1


def outline(html, limit=12000):
    """A short view of a page for the code model: its repeated items first (often the rows wanted), then the page's
    structure (tags with their id, classes and the start of their text; the site's menus left out)."""
    soup = _soup(html)
    lines, groups = [], []
    _walk(soup.body or soup, 0, lines, groups, [], [int(limit * 0.6)])
    best = {}   # the same list inside every item (e.g. the stars of each review) counts once
    for run, path, first in groups:
        if len(text(first)) < 3:   # icons and other items without text
            continue
        key = (tuple(x.split(".")[0].split("[")[0] for x in path[-4:]), _sig(first, False))
        if key not in best or run > best[key][0]:
            best[key] = (run, path, first)
    groups = sorted(best.values(), key=lambda g: -g[0] * min(len(g[2].get_text(" ", strip=True)), 400))
    rep, used = [], 0
    for run, path, first in groups[:8]:
        sub = []
        _walk(first, 1, sub, [], [], [1500])
        block = f"{run} × {_sig(first, False)} inside {' > '.join(path[-4:]) or 'the page'}; the first one:\n" + "\n".join(sub)
        if used + len(block) > limit * 0.4:
            break
        rep.append(block)
        used += len(block)
    page = "\n".join(lines)
    if len(page) >= int(limit * 0.6) - 200:
        page += "\n… (the rest of the page is not shown)"
    return ("## Repeated items on the page\n" + "\n\n".join(rep) + "\n\n" if rep else "") + "## The page\n" + page


def lasda_probe(link, browser=False, limit=12000):
    """LASDA's first look at a page: can it be read, does it fill in later, and its outline for the code model."""
    out = {"link": link, "browser": bool(browser)}
    try:
        html, final, how, when = get(link, browser)
    except (Blocked, Refused, PageFailed) as e:
        out.update(problem=str(e), kind=type(e).__name__)
    else:
        page = Page(final, html, link)
        tabs = []
        for t in page.tables()[:6]:
            tabs.append({"rows": int(t.shape[0]), "columns": [str(c) for c in t.columns][:15]})
        ld = page.jsonld()
        out.update(url=final, how=how, read_with=how.split()[-1], read_at=when, empty=looks_empty(html), title=text(page.soup.title),
                   offers=offers(html, final),
                   text_chars=len(page.text()), tables=tabs, jsonld=json.dumps(ld, default=str)[:3000] if ld else "",
                   outline=outline(html, limit))
    finally:
        _close_browser()
    (HERE / "probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ---------- data a site offers directly, its sitemap, saving a data file ----------

DATA_FILES = (".csv", ".tsv", ".xlsx", ".xls", ".json", ".geojson", ".parquet", ".zip", ".sav", ".dta", ".rds")
_DATA_WORDS = re.compile(r"\b(api|apis|developers?|open[- ]?data|data ?sets?|data ?downloads?|download (?:the )?data|bulk data|"
                         r"data export|export data|data feeds?|data portal)\b", re.I)
_DATA_SEGMENT = re.compile(r"^(api|apis|developers?|open-?data|datasets?|data-?downloads?|bulk-?data|data)$", re.I)
_FILE_IN = re.compile(r"\.(" + "|".join(x.lstrip(".") for x in DATA_FILES) + r")(?:$|[&#?;])", re.I)
_CONTACT = re.compile(r"\b(contact(?: us)?|permissions?|licens(?:e|ing)|terms of (?:use|service)|data requests?)\b", re.I)


def _same_site(a, b):
    """The same site, subdomains included (developer.example.com belongs to www.example.com)."""
    host = lambda u: urllib.parse.urlsplit(u).netloc.lower().split(":")[0]  # noqa: E731
    root = lambda h: ".".join(h.split(".")[-3:] if len(h.split(".")[-1]) == 2 and len(h.split(".")) > 2 else h.split(".")[-2:])  # noqa: E731
    return root(host(a)) == root(host(b))


def _file_name(url):
    """The file's own name: the last part of the address, or the file named in its query (/file?uri=.../tables.xlsx)."""
    parts = urllib.parse.urlsplit(url)
    last = urllib.parse.unquote(parts.path.rsplit("/", 1)[-1])
    if last.lower().endswith(DATA_FILES):
        return last
    m = re.search(r"([^/=&?]+\.(?:" + "|".join(x.lstrip(".") for x in DATA_FILES) + r"))(?:$|[&#?;])", urllib.parse.unquote(parts.query), re.I)
    return m.group(1) if m else last


def offers(html, url):
    """What a page shows of the data its site offers directly (found in a page LASDA already read, no request): data files to
    download, data feeds (RSS, Atom, JSON), pages about its API or open data, and its terms or contact page. Data a site
    publishes itself is usually cleaner than data taken from its pages, and comes with clear terms."""
    soup = _soup(html)
    found = {"files": [], "feeds": [], "api": [], "terms": []}
    seen = set()

    def add(kind, href, label):
        u = urllib.parse.urljoin(url, href.strip())
        if not re.match(r"https?://", u, re.I) or u in seen:
            return
        seen.add(u)
        found[kind].append({"url": u, "label": re.sub(r"\s+", " ", label or "").strip()[:80] or u})
    for el in soup.select("link[rel][href]"):
        rel, kind = " ".join(el.get("rel") or []).lower(), (el.get("type") or "").lower()
        if "alternate" in rel and any(t in kind for t in ("rss", "atom", "json")):
            add("feeds", el["href"], el.get("title") or kind.split("/")[-1].replace("+xml", "").upper() + " feed")
    here = url.split("#")[0]
    for a in soup.select("a[href]"):
        href, label = a["href"], text(a) or a.get("title") or ""
        u = urllib.parse.urljoin(url, href)
        if u.split("#")[0] == here:   # a jump within this page
            continue
        parts = urllib.parse.urlsplit(u)
        path, segs = parts.path.lower(), [x for x in parts.path.lower().split("/") if x]
        if path.endswith(DATA_FILES) or _FILE_IN.search(parts.query):   # also /file?uri=...xlsx
            name = _file_name(u)
            add("files", href, name if not label or label.lower() in name.lower() else f"{name} · {label}")
        elif not _same_site(u, url):
            continue
        elif _DATA_WORDS.search(label) or (segs and (_DATA_SEGMENT.match(segs[0]) and len(segs) <= 2 or _DATA_SEGMENT.match(segs[-1]))):
            add("api", href, label)
        elif _CONTACT.search(label):
            add("terms", href, label)
    return {k: v[:8] for k, v in found.items()}


def _raw(url):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.status, r.read(MAX_BYTES * 5), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, b"", ""
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise PageFailed(f"no connection to the site ({getattr(e, 'reason', e)})")


def _polite(url):
    """One request with LASDA's rules: robots.txt, the pause between requests to one site, a block is left alone."""
    rp = _robots(url)
    if not rp.can_fetch(AGENT, url):
        raise Refused("the site's robots.txt asks automated readers not to open this address")
    _wait(url, rp)
    try:
        status, body, kind = _raw(url)
    finally:
        _LAST[_site(url)] = time.time()
    if status in (401, 407):
        raise Refused("it needs a login; LASDA reads only public pages")
    if status in (403, 429, 451):
        raise Blocked(f"the site blocks automated reading (it answered {status}); LASDA leaves it alone")
    if status >= 400:
        raise PageFailed(f"not found or not available ({status})")
    head = body[:300_000].decode("utf-8", "replace")
    if re.match(r"\s*(<!doctype html|<html)", head, re.I) and (BLOCK_MARKUP.search(head) or BLOCK_WORDS.search(visible_text(head)[:2500])):
        raise Blocked("the site blocks automated reading (it answered with a robot check); LASDA leaves it alone")
    return body, kind


def lasda_sitemap(site, contains="", name="web_links"):
    """Every page address the site lists in its sitemap: the sitemaps its robots.txt names, else /sitemap.xml (and
    /sitemap_index.xml). A sitemap of sitemaps is followed. contains: keep only the addresses with this text (e.g. /hotel/;
    several, separated by commas: any of them). Saves <name>.csv (one column: link) in the folder, also while it runs, so
    stopping keeps what was found, and sitemap.json (how many, from which sitemaps)."""
    import gzip
    site = site.strip()
    base = _site(site if re.match(r"https?://", site, re.I) else "https://" + site.lstrip("/"))
    rp = _robots(base)
    named = list(rp.site_maps() or [])
    todo = list(named) or [base + "/sitemap.xml", base + "/sitemap_index.xml"]
    wanted = [w.strip().lower() for w in str(contains or "").split(",") if w.strip()]
    seen, links, kept, problems, read = set(), [], set(), [], 0
    out = OUT / f"{name}.csv"

    def save():
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["link"])
            w.writerows([x] for x in links)
    while todo:
        u = todo.pop(0)
        if u in seen:
            continue
        seen.add(u)
        try:
            body, kind = _polite(u)
        except (Blocked, Refused, PageFailed) as e:
            problems.append(f"{u}: {e}")
            if isinstance(e, Blocked):
                break
            continue
        if body[:2] == b"\x1f\x8b":
            body = gzip.decompress(body)
        xml = body.decode("utf-8", "replace")
        read += 1
        locs = [x.replace("&amp;", "&") for x in re.findall(r"<loc>\s*(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?\s*</loc>", xml, re.S | re.I)]
        if re.search(r"<sitemapindex", xml[:3000], re.I):
            todo += [x for x in locs if x not in seen]
        else:
            for x in locs:
                if x not in kept and (not wanted or any(w in x.lower() for w in wanted)):
                    kept.add(x)
                    links.append(x)
            save()
        print(f"LASDA_PROGRESS {read} {read + len(todo)} {len(links)}", flush=True)
        print(f"  {u}: {len(locs)} addresses; {len(links)} kept so far", flush=True)
    save()
    summary = {"site": base, "sitemaps_named": named, "sitemaps_read": read, "links": len(links), "contains": wanted,
               "file": out.name, "examples": links[:8], "problems": problems[:20]}
    (HERE / "sitemap.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def lasda_save_file(url):
    """Save a data file the site offers (CSV, Excel, JSON, ...) into the folder, with LASDA's rules. Returns its name."""
    body, kind = _polite(url)
    name = re.sub(r"[^\w.\-]+", "_", _file_name(url)) or "data"
    if "." not in name:
        name += ".json" if "json" in kind else ".csv" if "csv" in kind else ".dat"
    target, n = OUT / name, 1
    while target.exists():
        n += 1
        target = OUT / f"{Path(name).stem}_{n}{Path(name).suffix}"
    target.write_bytes(body)
    (HERE / "saved_file.json").write_text(json.dumps({"url": url, "file": target.name, "bytes": len(body)}), encoding="utf-8")
    return target.name
