"""Step 2, web pages: LASDA's library (library/lasda_web.py) against a small local website; no request leaves this computer."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from lasda_core import web

LIB = Path(__file__).resolve().parents[1] / "lasda_core" / "library" / "lasda_web.py"

REVIEWS = """<html><head><title>Hotel Lumen</title>
<script type="application/ld+json">{{"@type": "Hotel", "name": "Hotel Lumen", "starRating": {{"ratingValue": 4}}}}</script></head>
<body><header><nav><a href="/">Home</a><a href="/deals">Deals</a></nav></header>
<h1 id="hotel-name">Hotel Lumen</h1><p>{intro}</p>
<ul class="reviews">{items}</ul>
{next}
<footer>Contact us</footer></body></html>"""
ITEM = '<li class="review" data-testid="review"><span class="date">2026-0{m}-1{d}</span><span class="score">Scored {s}</span><p class="text">{t}</p></li>'
FILLER = "A quiet hotel by the river with a garden, a library and a breakfast room that opens at seven. " * 12


def review_page(n):
    items = "".join(ITEM.format(m=n, d=i, s=f"{7 + i},5", t=f"Review {i} on page {n}") for i in range(3))
    nxt = f'<a rel="next" href="/hotel?page={n + 1}">Next</a>' if n < 3 else ""
    return REVIEWS.format(intro=FILLER, items=items, next=nxt)


class Site(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        Site.seen.append((self.path, self.headers.get("User-Agent")))
        path, _, query = self.path.partition("?")
        if path == "/robots.txt":
            host = self.headers.get("Host")
            return self._send(200, f"User-agent: *\nDisallow: /private\nSitemap: http://{host}/sm/index.xml\n", "text/plain")
        if path.startswith("/sm/"):   # a sitemap of sitemaps, one of them gzipped
            host = f"http://{self.headers.get('Host')}"
            urls = lambda xs: '<?xml version="1.0"?><urlset>' + "".join(f"<url><loc>{host}{x}</loc></url>" for x in xs) + "</urlset>"  # noqa: E731
            if path == "/sm/index.xml":
                return self._send(200, f'<?xml version="1.0"?><sitemapindex><sitemap><loc>{host}/sm/a.xml</loc></sitemap>'
                                       f'<sitemap><loc>{host}/sm/b.xml.gz</loc></sitemap></sitemapindex>', "application/xml")
            if path == "/sm/a.xml":
                return self._send(200, urls(["/hotel?page=1&amp;lang=en", "/hotel?page=2", "/about"]), "application/xml")
            if path == "/sm/b.xml.gz":
                import gzip
                raw = gzip.compress(urls(["/hotel?page=3", "/table"]).encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                return self.wfile.write(raw)
        if path == "/data":   # a page that shows the data its site offers
            return self._send(200, '<html><head><link rel="alternate" type="application/rss+xml" title="News" href="/feed.xml"></head><body>'
                                   '<a href="/files/prices.csv">Prices (CSV)</a> <a href="/developers">Developer API</a> <a href="#top">Top</a>'
                                   '<a href="/file?uri=/stats/tables2025.xlsx">xlsx (1.2 MB)</a> <a href="/data/hotels/list">More hotels</a>'
                                   '<a href="https://other.org/x.xlsx">Their file</a> <a href="https://other.org/api">Not this site</a>'
                                   f'<a href="/terms">Terms of use</a> <a href="/hotel">Hotels</a><p>{FILLER}</p></body></html>')
        if path == "/file":
            return self._send(200, "a,b\n1,2\n", "application/octet-stream")
        if path == "/files/prices.csv":
            return self._send(200, "item,price\ntea,2.5\n", "text/csv")
        if path == "/hotel":
            n = int(query.split("=")[1]) if query else 1
            return self._send(200, review_page(n))
        if path == "/later":   # a page that fills in its content in the browser
            return self._send(200, '<html><body><div id="root"></div><noscript>You need to enable JavaScript to run this app.</noscript>'
                                   '<script src="/app.js"></script></body></html>')
        if path == "/blocked":
            return self._send(403, "<html><body>Access denied</body></html>")
        if path == "/robot-check":
            return self._send(200, "<html><body><h1>Are you a robot?</h1><p>Please complete the CAPTCHA.</p></body></html>")
        if path == "/challenge":   # a bot check that runs in the browser (here as AWS WAF writes it)
            return self._send(202, '<html><head><script src="https://x.awswaf.com/challenge.js"></script></head>'
                                   '<body><div id="challenge-container"></div></body></html>')
        if path == "/table":
            rows = "".join(f"<tr><td>{c}</td><td>{p:,}</td></tr>" for c, p in [("Lyon", 522250), ("Nice", 348085)])
            return self._send(200, f"<html><body><p>{FILLER}</p><table><tr><th>City</th><th>Population</th></tr>{rows}</table></body></html>")
        return self._send(404, "<html><body>Not found</body></html>")

    def _send(self, code, body, kind="text/html; charset=utf-8"):
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """The library as a script sees it: loaded into a script that sits in <folder>/<name>_lasda/."""
    monkeypatch.delenv("LASDA_WEB_TRY", raising=False)
    work = tmp_path / "web_test_lasda"
    work.mkdir()
    space = {"__file__": str(work / "extract_web.py")}
    exec(LIB.read_text(encoding="utf-8"), space)
    space["PAUSE"] = (0, 0)
    space["_wait"].__globals__["PAUSE"] = (0, 0)
    Site.seen.clear()
    return space


text = number = None   # in a script these are the library's helpers; run() puts them here


def extract(page):
    hotel = text(page.select_one("#hotel-name"))
    return [{"hotel": hotel, "date": text(r.select_one(".date")), "score": number(r.select_one(".score"))}
            for r in page.select('[data-testid="review"]')]


def next_page(page):
    a = page.select_one('a[rel="next"]')
    return a["href"] if a else None


def run(lib, *args, **kw):
    for f in (extract, next_page):   # the model's functions live in the script, next to the library's helpers
        f.__globals__.update({k: lib[k] for k in ("text", "number")})
    return lib["lasda_web"](*args, **kw)


def test_helpers(lib):
    assert lib["number"]("Scored 8,5") == 8.5 and lib["number"]("1,234 reviews") == 1234 and lib["number"]("9.2") == 9.2
    assert lib["number"]("1.234,5") == 1234.5 and lib["number"](None) is None and lib["number"]("none") is None
    assert lib["text"](None) == "" and lib["text"]("  a \n b ") == "a b"


def test_reads_pages_follows_next_and_keeps_columns(lib, site, tmp_path):
    (tmp_path / "hotels.csv").write_text(f"hotel_id,url,stars\n7,{site}/hotel,4\n", encoding="utf-8")
    s = run(lib, lib["lasda_links"]("hotels.csv", column="url"), extract, next_page, pages=2, name="reviews")
    assert s["rows"] == 6 and s["per_link"] == [{"link": f"{site}/hotel", "pages": 2, "rows": 6}] and not s["failed"]
    lines = (tmp_path / "reviews.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "hotel_id,url,stars,hotel,date,score,page_url,read_at"
    assert lines[1].startswith(f"7,{site}/hotel,4,Hotel Lumen,2026-01-10,7.5,{site}/hotel,")
    assert f"{site}/hotel?page=2" in lines[6]
    # LASDA said who it is, read robots.txt once, and kept each page
    agents = {a for p, a in Site.seen}
    assert agents == {lib["AGENT"]} and [p for p, _ in Site.seen].count("/robots.txt") == 1
    idx = json.loads((tmp_path / "web_test_lasda" / "pages" / "pages.json").read_text())
    assert set(idx) == {f"{site}/hotel", f"{site}/hotel?page=2"} and all(v["how"] == "plain" for v in idx.values())


def test_running_again_uses_the_saved_pages(lib, site, tmp_path):
    run(lib, [f"{site}/hotel"], extract, None, name="once")
    Site.seen.clear()
    s = run(lib, [f"{site}/hotel"], extract, None, name="twice")
    assert s["rows"] == 3 and Site.seen == []
    run(lib, [f"{site}/hotel"], extract, None, name="fresh", fresh=True)
    assert [p for p, _ in Site.seen] == ["/hotel"]


def test_robots_blocks_logins_and_missing_pages(lib, site, tmp_path):
    links = [f"{site}/private/list", f"{site}/blocked", f"{site}/hotel", f"{site}/nothing-here"]
    s = run(lib, links, extract, None, name="mixed")
    why = {f["page"]: f["reason"] for f in s["failed"]}
    assert "robots.txt" in why[f"{site}/private/list"]
    assert "blocks automated reading" in why[f"{site}/blocked"]
    # a blocked site is left alone: the next pages of that site are not asked for
    assert why[f"{site}/hotel"] == why[f"{site}/blocked"] and why[f"{site}/nothing-here"] == why[f"{site}/blocked"]
    assert "/private/list" not in [p for p, _ in Site.seen] and "/hotel" not in [p for p, _ in Site.seen]
    failed = (tmp_path / "mixed_failed.csv").read_text(encoding="utf-8").splitlines()
    assert failed[0] == "link,page,reason" and len(failed) == 5


def test_robot_check_page_counts_as_a_block(lib, site):
    s = run(lib, [f"{site}/robot-check"], extract, None, name="check")
    assert s["rows"] == 0 and "robot check" in s["failed"][0]["reason"]


def test_a_bot_check_that_runs_in_the_browser_is_a_block_not_a_page_for_the_browser(lib, site):
    s = run(lib, [f"{site}/challenge"], extract, None, name="challenge")
    assert s["rows"] == 0 and s["empty"] == [] and "blocks automated reading" in s["failed"][0]["reason"]
    assert lib["lasda_probe"](f"{site}/challenge")["kind"] == "Blocked"


def test_saved_copies_remember_how_they_were_read_and_lists_become_one_cell(lib, site, tmp_path):
    lib["get"](f"{site}/hotel")
    assert lib["get"](f"{site}/hotel")[2] == "saved plain"

    def tags(page):
        return [{"tags": ["a", "b c"], "info": {"x": 1}}]
    s = run(lib, [f"{site}/hotel"], tags, None, name="tags")
    assert s["rows"] == 1
    assert (tmp_path / "tags.csv").read_text(encoding="utf-8").splitlines()[1].startswith(f'{site}/hotel,a; b c,"{{""x"": 1}}"')


def test_a_page_that_fills_in_later_is_noticed(lib, site):
    later = lib["get"](f"{site}/later")[0]
    assert lib["looks_empty"](later) and not lib["looks_empty"](review_page(1))
    s = run(lib, [f"{site}/later"], extract, None, name="later")
    assert s["rows"] == 0 and s["empty"] == [f"{site}/later"]


def test_try_mode_reads_the_first_links_and_stops_on_a_mistake(lib, site, tmp_path, monkeypatch):
    monkeypatch.setenv("LASDA_WEB_TRY", "1")
    s = run(lib, [f"{site}/hotel", f"{site}/table"], extract, next_page, pages=5, name="t")
    assert s["links"] == 1 and s["per_link"][0]["pages"] == 2 and len(s["sample"]) == 6
    assert json.loads((tmp_path / "web_test_lasda" / "try.json").read_text())["rows"] == 6
    assert not (tmp_path / "t.csv").exists()

    def broken(page):
        return [{"x": page.select_one(".missing").text}]
    with pytest.raises(AttributeError):   # the try shows a mistake to the code model ...
        run(lib, [f"{site}/hotel"], broken, None, name="t")
    monkeypatch.delenv("LASDA_WEB_TRY")
    s = run(lib, [f"{site}/hotel"], broken, None, name="t")   # ... the full run notes it and goes on
    assert s["rows"] == 0 and "extraction code stopped" in s["failed"][0]["reason"]


def test_outline_and_probe(lib, site, tmp_path):
    out = lib["outline"](review_page(1))
    assert "## Repeated items on the page" in out and '3 × li.review[data-testid="review"]' in out
    assert "h1#hotel-name" in out and "Home" not in out and "Contact us" not in out   # the site's menus are left out
    p = lib["lasda_probe"](f"{site}/table")
    assert p["tables"] == [{"rows": 2, "columns": ["City", "Population"]}] and not p["empty"]
    p = lib["lasda_probe"](f"{site}/hotel")
    assert p["title"] == "Hotel Lumen" and '"starRating"' in p["jsonld"]
    assert json.loads((tmp_path / "web_test_lasda" / "probe.json").read_text())["url"] == f"{site}/hotel"


def test_script_compose_and_checks(tmp_path):
    body = "def extract(page):\n    return [{'name': text(page.select_one('h1'))}]"
    s = web.compose("web_x", ["https://example.org/a"], "", "", 2, False, "the name\nof each page", body)
    assert web.model_part(s) == body and web.LOADER in s and "PAGES = 2" in s and "#   of each page" in s
    s2 = web.compose("web_x", [], "list.csv", "url", 1, True, "x", body)
    assert 'lasda_links("list.csv", column="url")' in s2 and "BROWSER = True" in s2
    with pytest.raises(RuntimeError, match="not a web address"):
        web.links_of(tmp_path, ["example.org/a"])
    assert web.sites(["https://www.a.org/1", "http://a.org/2", "https://b.org"]) == 2
    with pytest.raises(RuntimeError, match="requests"):   # the model's code may not go online by itself ...
        web.run(None, tmp_path, "web_x", s.replace("return [", "import requests\n    return ["))
    web.run.__globals__["folder_ok"](tmp_path)   # ... while your own words in the comments may say anything


def test_a_sitemap_gives_the_links(lib, site, tmp_path):
    """2.3 Find pages from the site's sitemap: the sitemaps robots.txt names, a sitemap of sitemaps, a gzipped one."""
    got = lib["lasda_sitemap"](site, contains="/hotel", name="links")
    assert got["links"] == 3 and got["sitemaps_read"] == 3 and got["sitemaps_named"] == [f"{site}/sm/index.xml"]
    lines = (tmp_path / "links.csv").read_text(encoding="utf-8").splitlines()
    assert lines == ["link", f"{site}/hotel?page=1&lang=en", f"{site}/hotel?page=2", f"{site}/hotel?page=3"]
    assert lib["lasda_sitemap"](site, name="all")["links"] == 5
    assert all(ua.startswith("LASDA-research") for _, ua in Site.seen)
    assert lib["lasda_links"]("links.csv", column="link")[0]["link"] == f"{site}/hotel?page=1&lang=en"


def test_the_data_a_site_offers_and_saving_a_file(lib, site, tmp_path):
    html, final, _, _ = lib["get"](f"{site}/data")
    o = lib["offers"](html, final)
    assert [x["url"] for x in o["files"]] == [f"{site}/files/prices.csv", f"{site}/file?uri=/stats/tables2025.xlsx", "https://other.org/x.xlsx"]
    assert [x["label"] for x in o["files"]] == ["prices.csv · Prices (CSV)", "tables2025.xlsx · xlsx (1.2 MB)", "x.xlsx · Their file"]
    assert o["feeds"] == [{"url": f"{site}/feed.xml", "label": "News"}] and [x["label"] for x in o["api"]] == ["Developer API"]
    assert [x["label"] for x in o["terms"]] == ["Terms of use"]
    assert lib["lasda_probe"](f"{site}/data")["offers"]["files"][0]["label"] == "prices.csv · Prices (CSV)"
    name = lib["lasda_save_file"](f"{site}/files/prices.csv")
    assert name == "prices.csv" and (tmp_path / "prices.csv").read_text() == "item,price\ntea,2.5\n"
    assert lib["lasda_save_file"](f"{site}/files/prices.csv") == "prices_2.csv"          # never over a file of the researcher
    assert lib["lasda_save_file"](f"{site}/file?uri=/stats/tables2025.xlsx") == "tables2025.xlsx"   # its own name, not "file"
    with pytest.raises(lib["Refused"]):
        lib["lasda_save_file"](f"{site}/private/data.csv")
    with pytest.raises(lib["Blocked"]):
        lib["lasda_save_file"](f"{site}/blocked")


def test_a_blocked_site_gets_what_to_do_instead():
    h = web.blocked_help("https://www.booking.com/hotel/x.html", "the site blocks automated reading (it answered 403)")
    assert h["site"] == "booking.com" and h["title"] == "booking.com does not allow automated reading" and not h["robots"]
    assert [len(x["links"]) for x in h["steps"]] == [2, 1, 1] and "API" in h["steps"][0]["text"]
    r = web.blocked_help("https://example.org/p", "the site's robots.txt asks automated readers not to open this page", "Refused")
    assert r["robots"] and r["steps"][-1]["links"][0]["url"] == "https://example.org/robots.txt"
    failed = [{"page": "https://a.org/1", "reason": "the site blocks automated reading (it answered 429)"},
              {"page": "https://a.org/2", "reason": "the site blocks automated reading (it answered 429)"},
              {"page": "https://b.org/1", "reason": "the page was not found (404)"}]
    assert [x["site"] for x in web._blocked_sites(failed)] == ["a.org"]
