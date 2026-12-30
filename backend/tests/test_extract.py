"""Step 2, extracting data: Google Trends (LASDA's library, tested here against a stand-in for Google; no request leaves)."""
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

LIB = Path(__file__).resolve().parents[1] / "lasda_core" / "library" / "lasda_extract.py"


class FakeTrends:
    """Answers like pytrends: interest_over_time for a payload, suggestions for a term. `script` says what goes wrong when."""
    calls, script, waits = [], {}, []

    def __init__(self, **kw):
        assert kw.get("retries") == 0          # pytrends' own retries break with newer urllib3: LASDA retries itself

    def build_payload(self, kw_list, timeframe, geo):
        FakeTrends.calls.append(("payload", tuple(kw_list), timeframe, geo))
        self.kw = kw_list
        trouble = FakeTrends.script.get(len([c for c in FakeTrends.calls if c[0] == "payload"]))
        if trouble:
            raise Exception(trouble)

    def interest_over_time(self):
        if "Nobody searches this" in self.kw:
            return pd.DataFrame()
        dates = pd.date_range("2021-01-03", periods=4, freq="W", name="date")
        level = {"Costco": 50, "/m/07z_r3": 80}
        data = {k: [level.get(k, 10 * (i + 1)) * (1 + j / 10) for j in range(4)] for i, k in enumerate(self.kw)}
        return pd.DataFrame({**data, "isPartial": [False] * 4}, index=dates)

    def suggestions(self, keyword):
        FakeTrends.calls.append(("suggest", keyword))
        return [{"mid": "/m/x1", "title": keyword + " (film)", "type": "Film"},
                {"mid": "/m/07z_r3", "title": "Bed Bath & Beyond", "type": "Online retail company"}] if "BED BATH" in keyword else \
               [{"mid": "/m/05b5c", "title": "Nokia", "type": "Telecommunications company"},           # the one people search for
                {"mid": "/g/11nr3k8dyz", "title": "Nokia Corp", "type": "Company"}] if "NOKIA CORP" in keyword else \
               [{"mid": "/m/05z1_", "title": "Python", "type": "Programming language"},
                {"mid": "/m/0hmyfsv", "title": "Python Software Foundation", "type": "Organization"},
                {"mid": "/m/05tb5", "title": "Python", "type": "Snake"}] if keyword == "Python" else []


COLUMNS = ["keyword", "category", "search_term_used_by_google", "category_used_by_google", "date", "score", "result"]


def wide(path):
    """The long table (keyword, category, search_term_used_by_google, category_used_by_google, date, score, result) as one
    column per keyword with data."""
    t = pd.read_csv(path)
    assert list(t.columns) == COLUMNS
    t = t[t["result"] == "data found"]
    order = list(dict.fromkeys(t["keyword"]))
    w = t.pivot_table(index="date", columns="keyword", values="score", aggfunc="first")[order].reset_index()
    w.columns.name = None
    return w


@pytest.fixture
def lib(tmp_path, monkeypatch):
    mod = types.ModuleType("pytrends.request")
    mod.TrendReq = FakeTrends
    monkeypatch.setitem(sys.modules, "pytrends", types.ModuleType("pytrends"))
    monkeypatch.setitem(sys.modules, "pytrends.request", mod)
    FakeTrends.calls, FakeTrends.script, FakeTrends.waits = [], {}, []
    space = {"OUT": tmp_path}
    exec(LIB.read_text(), space)
    monkeypatch.setattr(space["time"], "sleep", lambda s: FakeTrends.waits.append(s))
    return space, tmp_path


def test_each_term_its_own_scale_with_pauses_and_a_429(lib):
    space, out = lib
    FakeTrends.script = {2: "The request failed: Google returned a response with code 429"}
    space["lasda_trends"](["Apple", "Nokia", "Nobody searches this"], geo="US", pace=(180, 360), cooldown=(1800, 43200))
    table = wide(out / "google_trends.csv")
    assert list(table.columns) == ["date", "Apple", "Nokia"] and len(table) == 4
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("keyword")
    assert terms.loc["Nobody searches this", "status"] == "no data" and terms.loc["Apple", "status"] == "ok"
    # Siva (30 Dec 2026): a keyword Google has no data for stays in the file, one row saying so (checked, nothing there)
    t = pd.read_csv(out / "google_trends.csv")
    none = t[t["keyword"] == "Nobody searches this"]
    assert len(none) == 1 and pd.isna(none.iloc[0]["date"]) and pd.isna(none.iloc[0]["score"])
    assert none.iloc[0]["result"] == "no data: Google Trends has too few searches for this"
    assert none.iloc[0]["category_used_by_google"] == "Search term" and t["keyword"].tolist()[-1] == "Nobody searches this"
    payloads = [c for c in FakeTrends.calls if c[0] == "payload"]
    assert [c[1] for c in payloads] == [("Apple",), ("Nokia",), ("Nokia",), ("Nobody searches this",)]   # Nokia asked again after the 429
    assert payloads[0][2:] == ("2021-01-01 2024-12-31", "US")
    assert sum(FakeTrends.waits) >= 1800 + 2 * 180 and not (out / "google_trends_lasda" / "saved" / "cooldown.json").exists()
    assert json.loads((out / "google_trends_lasda" / "saved" / "pace.json").read_text())["pace"] == [360, 720]   # slower after the 429


def test_a_stopped_run_goes_on_where_it_ended(lib):
    space, out = lib
    space["lasda_trends"](["Apple"], pace=(0, 0))
    FakeTrends.calls.clear()
    space["lasda_trends"](["Apple", "Nokia"], pace=(0, 0))       # Apple is saved: only Nokia is asked
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("Nokia",)]
    assert list(wide(out / "google_trends.csv").columns) == ["date", "Apple", "Nokia"]


def test_google_keeps_refusing(lib):
    space, out = lib
    FakeTrends.script = {n: "429 Too Many Requests" for n in range(1, 20)}
    with pytest.raises(RuntimeError, match="keeps refusing"):
        space["lasda_trends"](["Apple"], pace=(0, 0), cooldown=(1800, 43200))
    assert json.loads((out / "google_trends_lasda" / "saved" / "cooldown.json").read_text())["until"]   # a rerun waits it out first


def test_topics_prefer_companies(lib):
    space, out = lib
    space["lasda_trends"](["BED BATH & BEYOND INC", "Nokia"], search="topic", prefer="company", pace=(0, 0))
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("keyword")
    assert terms.loc["BED BATH & BEYOND INC", "searched_as"] == "Bed Bath & Beyond" and terms.loc["BED BATH & BEYOND INC", "topic_id"] == "/m/07z_r3"
    assert terms.loc["Nokia", "how_matched"].startswith("no Google topic found") and "BED BATH & BEYOND INC" in wide(out / "google_trends.csv")
    space["lasda_trends"](["NOKIA CORP"], search="topic", prefer="company", pace=(0, 0), name="nokia")
    assert pd.read_csv(out / "nokia_terms.csv").loc[0, "topic_id"] == "/m/05b5c"     # not the rare "Nokia Corp" that matches the name exactly


def test_comparable_scores_with_an_anchor(lib):
    space, out = lib
    space["lasda_trends"]([f"Firm {i}" for i in range(6)] + ["Costco"], comparable=True, anchor="Costco", batch=4, pace=(0, 0))
    payloads = [c[1] for c in FakeTrends.calls if c[0] == "payload"]
    assert payloads == [("Firm 0", "Firm 1", "Firm 2", "Firm 3", "Costco"), ("Firm 4", "Firm 5", "Costco")]
    table = wide(out / "google_trends.csv")
    assert list(table.columns)[1:] == [f"Firm {i}" for i in range(6)] + ["Costco"]   # the anchor is one of the keywords: kept
    assert table["Costco"].tolist() == [50.0, 55.0, 60.0, 65.0]
    terms = pd.read_csv(out / "google_trends_terms.csv")
    assert terms["scale_factor"].tolist() == [1.0] * 7        # the stand-in's anchor is the same in both groups
    with pytest.raises(ValueError, match="anchor"):
        space["lasda_trends"](["A"], comparable=True)


def test_pauses_start_short_and_grow_after_trouble(lib, capsys):
    space, out = lib
    space["lasda_trends"](["A", "B", "C"], pace=(60, 120))
    first = [w for w in FakeTrends.waits if w >= 60]
    assert first and all(60 <= w <= 120 for w in first)                 # 1-2 minutes when all goes well
    FakeTrends.waits.clear()
    FakeTrends.script = {4: "429 Too Many Requests"}
    space["lasda_trends"](["A", "B", "C", "D", "E"], pace=(60, 120))   # A-C saved; D gets a 429, so E waits longer
    # a continued run makes no pause before its first request
    assert sum(FakeTrends.waits) >= 1800 + 120 and min(w for w in FakeTrends.waits[-3:]) >= 120 and json.loads((out / "google_trends_lasda" / "saved" / "pace.json").read_text())["pace"] == [120, 240]
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("LASDA_PROGRESS") and x.split()[2] == "5"]   # the second run
    assert lines[0].split()[1:3] == ["3", "5"] and lines[-1].split()[1:] == ["5", "5", "0"]


def test_estimated_time():
    space = {"OUT": Path(".")}
    exec(LIB.read_text(), space)
    assert space["estimate"](300, (60, 120), "term") == 299 * 90 + 300 * 4           # about 7.8 hours for 300 terms
    assert space["estimate"](1, (60, 120), "term") == 4 and space["_words"](28110) == "7 h 48 min"



# ---------- the step around it: settings from the researcher's words, the script, the run ----------

from lasda_core import extract  # noqa: E402


@pytest.mark.parametrize("words,raw,want", [
    ("weekly data for the US from 2021 to 2024, as companies, on one scale with anchor Costco", {},
     {"geo": "US", "start": "2021-01-01", "end": "2024-12-31", "search": "topic", "prefer": "company", "comparable": True, "anchor": "Costco"}),
    ("the exact keywords, India, 2019 to 2020", {"search": "topic", "geo": "US"},
     {"geo": "IN", "start": "2019-01-01", "end": "2020-12-31", "search": "term", "comparable": False}),
    ("worldwide since 2022", {"geo": "", "start": "2022-01-01", "end": "2024-06-30", "anchor": "Pizza", "comparable": True},   # an anchor nobody named
     {"geo": "", "start": "2022-01-01", "comparable": False, "anchor": ""}),
    ("compare them on one scale", {}, {"comparable": False}),                                     # no anchor named: own scales, with a note
    ("from 1999 to 2010", {}, {"start": "2004-01-01", "end": "2010-12-31"}),
])
def test_settings_from_the_researchers_words(words, raw, want):
    s, notes = extract.settle(raw, words, ["Apple"])
    assert {k: s[k] for k in want} == want
    assert bool(notes) == (words in ("compare them on one scale", "from 1999 to 2010"))


def test_the_script_runs_and_saves_into_the_chosen_folder(tmp_path, monkeypatch):
    s, _ = extract.settle({}, "US 2021 to 2024", ["Apple", "Nokia"])
    text = extract.code(s, ["Apple", "Nokia"], "google_trends_x")
    assert "pace=(60, 120)" in text and "geo='US'" in text and "'Nokia'," in text
    script = extract.write(tmp_path, "google_trends_x", text.replace("lasda_trends(TERMS", "import sys, types\nsys.modules['pytrends'] = types.ModuleType('pytrends')\n"
                                                                     "m = types.ModuleType('pytrends.request'); sys.modules['pytrends.request'] = m\n" + STAND_IN + "\nlasda_trends(TERMS"))
    import subprocess
    r = subprocess.run([sys.executable, script.name], cwd=script.parent, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    table = wide(tmp_path / "google_trends_x.csv")
    assert list(table.columns) == ["date", "Apple", "Nokia"] and (tmp_path / "google_trends_x_terms.csv").exists()
    assert "LASDA_PROGRESS 2 2 0" in r.stdout
    t = extract.timing(s, 300)
    assert t["requests"] == 300 and t["time_words"].startswith("7 h")
    assert extract.timing({**s, "comparable": True}, 300)["requests"] == 75


STAND_IN = """class _T:
    def __init__(self, **k): pass
    def build_payload(self, kw_list, timeframe, geo): self.kw = kw_list
    def interest_over_time(self):
        import pandas as pd
        return pd.DataFrame({k: [1, 2] for k in self.kw}, index=pd.Index(pd.to_datetime(["2021-01-03", "2021-01-10"]), name="date"))
m.TrendReq = _T
import time as _time
_time.sleep = lambda s: None"""


def test_terms_from_a_file_column(tmp_path, monkeypatch):
    from lasda_core import profiler
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    pd.DataFrame({"conm": ["NOKIA CORP", "BLACKBERRY LTD", "NOKIA CORP", None], "gvkey": [1, 2, 1, 3]}).to_csv(tmp_path / "firms.csv", index=False)
    assert extract.terms_from_file(tmp_path, "firms.csv")["columns"] == ["conm", "gvkey"]
    assert extract.terms_from_file(tmp_path, "firms.csv", "conm")["terms"] == ["NOKIA CORP", "BLACKBERRY LTD"]



def test_topics_of_any_kind(lib):
    """Not every study is about companies: without a kind, Google's first (most searched) topic; with one, that kind."""
    space, out = lib
    for prefer, want in (("", "/m/05z1_"), ("snake", "/m/05tb5"), ("company", "/m/0hmyfsv"), ("film", "/m/05z1_")):
        space["lasda_trends"](["Python"], search="topic", prefer=prefer, pace=(0, 0), name=f"p_{prefer or 'none'}")
        row = pd.read_csv(out / f"p_{prefer or 'none'}_terms.csv").iloc[0]   # company covers organizations, as in Siva's notebook
        assert row["topic_id"] == want and (prefer != "film" or "nothing of a related kind" in row["how_matched"])   # none of that kind: said so
    s, _ = extract.settle({"search": "topic", "prefer": "disease"}, "worldwide since 2019, as diseases", ["flu"])
    assert (s["search"], s["prefer"]) == ("topic", "disease")
    s, _ = extract.settle({"search": "topic", "prefer": "company"}, "Google's topics for these words", ["flu"])
    assert s["prefer"] == ""                                                                         # a kind nobody named is not used



def test_how_often(lib):
    space, out = lib
    space["lasda_trends"](["Apple"], pace=(0, 0), every="month", name="m")         # the stand-in gives 4 weeks of January 2021
    m = wide(out / "m.csv")
    assert list(m["date"]) == ["2021-01-01"] and m["Apple"].iloc[0] == round((10 + 11 + 12 + 13) / 4, 2)
    space["lasda_trends"](["Apple"], pace=(0, 0), every="year", name="y")
    assert list(wide(out / "y.csv")["date"]) == ["2021-01-01"]
    with pytest.raises(ValueError, match="269 days"):
        space["lasda_trends"](["Apple"], start="2021-01-01", end="2024-12-31", every="day")
    with pytest.raises(ValueError, match="5 years"):
        space["lasda_trends"](["Apple"], start="2010-01-01", end="2024-12-31", every="week")


@pytest.mark.parametrize("words,want,note", [("monthly, US, 2021 to 2024", "month", False), ("yearly data since 2010", "year", False),
                                             ("daily for 2021 to 2024", "week", True), ("weekly from 2005 to 2024", "month", True),
                                             ("US 2021 to 2024", "auto", False)])
def test_how_often_from_the_words(words, want, note):
    s, notes = extract.settle({}, words, ["Apple"])
    assert s["every"] == want and bool(notes) == note
    assert (f"every={want!r}" in extract.code(s, ["Apple"], "x")) == (want != "auto")


# ---------- keywords with their own category, checked matches, the long table ----------

def test_closest_kind_first_then_the_next_most_related(lib):
    space, _ = lib
    c = space["closeness"]
    assert c("company", "Confectionery company") == 3 and c("companies", "Technology company") == 3
    assert c("company", "Organization") == 2 and c("firm", "Bank") == 2          # a word of the same kind
    assert c("brand", "Online retail company") == 1                              # the next most closely related kind
    assert c("company", "Snake") == 0 and c("compnay", "Software company") == 0.5   # a near spelling still counts a little
    conn = space["_Trends"]("en-US", 360, (20, 60))
    got = space["_match"](conn, "Python", "company")
    assert got["topic_id"] == "/m/0hmyfsv" and got["how"] == "matches the category" and len(got["options"]) == 3
    assert space["_match"](conn, "BED BATH & BEYOND INC", "brand")["topic_id"] == "/m/07z_r3"   # no brand: the company, not the film
    got = space["_match"](conn, "Python", "film")
    assert got["topic_id"] == "/m/05z1_" and got["how"].startswith("nothing of a related kind")
    assert space["_match"](conn, "Python", "")["how"] == "search term (no category)"             # no category: no request at all


def test_each_keyword_its_own_category_and_a_long_table(lib):
    space, out = lib
    space["lasda_trends"](["BED BATH & BEYOND INC | company", "Python | snake", "Nokia"], pace=(0, 0))
    t = pd.read_csv(out / "google_trends.csv")
    assert list(t.columns) == COLUMNS
    assert list(dict.fromkeys(t["keyword"])) == ["BED BATH & BEYOND INC", "Python", "Nokia"] and len(t) == 12
    first = t[t.keyword == "Python"].iloc[0]
    assert (first["category"], first["search_term_used_by_google"], first["category_used_by_google"]) == ("snake", "Python", "Snake")
    assert pd.isna(t[t.keyword == "Nokia"].iloc[0]["category"]) and t[t.keyword == "Nokia"].iloc[0]["category_used_by_google"] == "Search term"
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("keyword")
    assert terms.loc["Python", "topic_id"] == "/m/05tb5" and terms.loc["Nokia", "how_matched"] == "search term (no category)"
    asked = [c[1] for c in FakeTrends.calls if c[0] == "suggest"]
    assert asked[0] == "BED BATH & BEYOND INC" and "Python" in asked and "Python snake" in asked and not any("Nokia" in a for a in asked)   # Nokia: none


def test_matches_checked_first_are_used_as_they_are(lib):
    space, out = lib
    rows = space["lasda_match"]([("Python", "company"), ("Nokia", "")], pace=(0, 0))
    assert [r["topic_id"] for r in rows] == ["/m/0hmyfsv", ""] and rows[1]["how"] == "search term (no category)"
    assert json.loads((out / "google_trends_lasda" / "matches_table.json").read_text())[0]["options"][2]["title"] == "Python"
    FakeTrends.calls.clear()
    space["lasda_match"]([("Python", "company")], pace=(0, 0))
    assert not FakeTrends.calls                                                     # already looked up: kept
    chosen = {"keyword": "Python", "category": "company", "search": "/m/05tb5", "searched_as": "Python", "topic_type": "Snake",
              "topic_id": "/m/05tb5", "how": "chosen by you"}
    space["lasda_trends"]([chosen, {"keyword": "Python", "category": ""}], pace=(0, 0), name="checked")
    assert not [c for c in FakeTrends.calls if c[0] == "suggest"]                  # the researcher's choice, no lookup
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("/m/05tb5",), ("Python",)]
    t = pd.read_csv(out / "checked.csv")
    assert set(t["category"].fillna("")) == {"company", ""} and t["keyword"].eq("Python").all()   # the same keyword twice, told apart
    terms = pd.read_csv(out / "checked_terms.csv")
    assert terms["how_matched"].tolist() == ["chosen by you", "search term (no category)"]


def test_weeks_from_daily_values_without_joining_periods(lib):
    space, _ = lib
    days = pd.DataFrame({"date": pd.date_range("2024-01-07", periods=14).strftime("%Y-%m-%d"), "A": range(14)})
    w = space["_every"](days, "week")
    assert list(w["date"]) == ["2024-01-07", "2024-01-14"] and list(w["A"]) == [3.0, 10.0]   # Sunday weeks, as Google's
    weeks = pd.DataFrame({"date": ["2024-01-07", "2024-01-14"], "A": [1, 2]})
    assert space["_every"](weeks, "week").equals(weeks)                                    # already weeks: as Google gives them
    with pytest.raises(ValueError, match="does not join"):
        space["lasda_trends"](["A"], start="2021-01-01", end="2024-12-31", every="day")


def test_keywords_and_categories_from_a_file(tmp_path, monkeypatch):
    from lasda_core import profiler
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    pd.DataFrame({"conm": ["NOKIA CORP", "flu", "NOKIA CORP", "Bitcoin"], "kind": ["company", "disease", "company", None]}).to_csv(tmp_path / "k.csv", index=False)
    got = extract.keywords_from_file(tmp_path, "k.csv", "conm", "kind")["keywords"]
    assert got == [{"keyword": "NOKIA CORP", "category": "company"}, {"keyword": "flu", "category": "disease"},
                   {"keyword": "Bitcoin", "category": ""}]
    assert extract.keywords_from_file(tmp_path, "k.csv", "conm")["keywords"][1] == {"keyword": "flu", "category": ""}


def test_the_keyword_script_runs_and_writes_the_long_table(tmp_path):
    keywords = extract.clean_keywords([{"keyword": "Apple", "category": "company", "search": "/m/0k8z", "searched_as": "Apple Inc.",
                                        "topic_type": "Technology company", "topic_id": "/m/0k8z"},
                                       "Nokia", {"keyword": "Nokia", "category": ""}, {"keyword": " ", "category": "x"}])
    assert [k["keyword"] for k in keywords] == ["Apple", "Nokia"] and keywords[0]["how"] == "checked by you"
    s = {"geo": "US", "start": "2021-01-01", "end": "2024-12-31", "every": "month", "comparable": False, "anchor": ""}
    text = extract.keyword_code(s, keywords, "google_trends_k")
    assert "every='month'" in text and "'search': '/m/0k8z'" in text and "'keyword': 'Nokia', 'category': ''" in text
    script = extract.write(tmp_path, "google_trends_k", text.replace("lasda_trends(KEYWORDS", "import sys, types\nsys.modules['pytrends'] = types.ModuleType('pytrends')\n"
                                                                     "m = types.ModuleType('pytrends.request'); sys.modules['pytrends.request'] = m\n" + STAND_IN + "\nlasda_trends(KEYWORDS"))
    import subprocess
    r = subprocess.run([sys.executable, script.name], cwd=script.parent, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    t = pd.read_csv(tmp_path / "google_trends_k.csv")
    assert t["keyword"].tolist() == ["Apple", "Nokia"] and t["search_term_used_by_google"].tolist() == ["Apple Inc.", "Nokia"]   # one month each
    assert t["category_used_by_google"].tolist() == ["Technology company", "Search term"]
    assert extract._is_long(tmp_path / "google_trends_k.csv")
    assert extract.keyword_timing(s, keywords)["requests"] == 2
    assert extract.keyword_timing({**s, "comparable": True}, keywords * 4)["requests"] == 2
    brands = [{"keyword": b, "category": ""} for b in ("Starbucks", "Dunkin", "Peet's", "Tim Hortons", "Costa")]
    assert extract.keyword_timing({**s, "comparable": True, "anchor": "Starbucks"}, brands)["requests"] == 1   # the anchor: no extra request
    assert extract.keyword_timing({**s, "comparable": True, "anchor": "Starbucks | company"}, brands)["requests"] == 2


def test_a_related_kind_only_for_the_keywords_own_name(lib):
    """Google has no company topic for Tootsie Roll: not another candy's topic of a related kind, but Tootsie Roll itself."""
    space, _ = lib
    class C:
        def suggestions(self, term):
            return [{"mid": "/m/1", "title": "Tootsie Roll", "type": "Topic"}, {"mid": "/m/2", "title": "Frooties Tootsie", "type": "Candy"},
                    {"mid": "/m/3", "title": "Tootsie Roll", "type": "Candy brand"}][:2 if term.split()[0] == "a" else 3]
    assert space["_match"](C(), "a", "company")["topic_id"] == "/m/1"            # nothing of the name's kind: Google's first
    got = space["_match"](C(), "Tootsie Roll Inc", "company")
    assert got["topic_id"] == "/m/3" and got["how"] == "matches the category"     # a brand of that name: brand is a company word
    assert space["same_name"]("BED BATH & BEYOND INC", "Bed Bath & Beyond") and not space["same_name"]("Tootsie Roll", "Frooties Tootsie")


def test_changed_settings_ask_google_again(lib):
    """A saved answer is used again only for the same keywords, anchor, country and period (Siva's check, 29 Dec 2026)."""
    space, out = lib
    space["lasda_trends"](["Apple", "Nokia"], geo="US", start="2022-01-01", end="2025-12-31", pace=(0, 0))
    FakeTrends.calls.clear()
    space["lasda_trends"](["Apple", "Nokia"], geo="IN", start="2023-01-01", end="2025-12-31", pace=(0, 0))
    assert [(c[1], c[3]) for c in FakeTrends.calls if c[0] == "payload"] == [(("Apple",), "IN"), (("Nokia",), "IN")]
    FakeTrends.calls.clear()
    space["lasda_trends"](["Tesla", "Apple"], geo="IN", start="2023-01-01", end="2025-12-31", pace=(0, 0))
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("Tesla",)]           # Apple in India is saved
    assert list(dict.fromkeys(pd.read_csv(out / "google_trends.csv")["keyword"])) == ["Tesla", "Apple"]
    FakeTrends.calls.clear()
    space["lasda_trends"](["Apple", "Tesla | company"], geo="IN", start="2023-01-01", end="2025-12-31", pace=(0, 0))
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("Tesla",)]           # another category: asked again


def test_a_google_outage_is_not_saved_as_no_data(lib):
    space, out = lib
    FakeTrends.script = {2: "500 Server Error", 3: "500 Server Error", 4: "500 Server Error"}
    space["lasda_trends"](["Apple", "Nokia"], pace=(0, 0))
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("keyword")
    assert terms.loc["Apple", "status"] == "ok" and terms.loc["Nokia", "status"].startswith("Google did not answer")
    FakeTrends.calls.clear()
    space["lasda_trends"](["Apple", "Nokia"], pace=(0, 0))                                 # Google is back: only Nokia is asked
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("Nokia",)]
    assert pd.read_csv(out / "google_trends_terms.csv")["status"].tolist() == ["ok", "ok"]
    FakeTrends.script = {n: "500 Server Error" for n in range(1, 20)}
    with pytest.raises(RuntimeError, match="did not answer any"):
        space["lasda_trends"](["Samsung"], pace=(0, 0), name="down")


def test_the_anchor_keeps_its_place_and_category(lib):
    space, out = lib
    space["lasda_trends"](["Costco", "A", "B"], comparable=True, anchor="Costco", pace=(0, 0), name="first")
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("A", "B", "Costco")]   # one request, not two
    assert list(wide(out / "first.csv").columns) == ["date", "Costco", "A", "B"]
    FakeTrends.calls.clear()
    space["lasda_trends"](["Costco", "A"], comparable=True, anchor="Costco", pace=(0, 0), name="alone")
    space["lasda_trends"](["Costco"], comparable=True, anchor="Costco", pace=(0, 0), name="only")
    assert list(wide(out / "only.csv").columns) == ["date", "Costco"]
    FakeTrends.calls.clear()
    space["lasda_trends"](["Python | snake", "A"], comparable=True, anchor="Python", pace=(0, 0), name="same")
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("A", "/m/05tb5")]     # no category of its own: the keyword's
    assert list(wide(out / "same.csv").columns) == ["date", "Python", "A"]
    FakeTrends.calls.clear()
    space["lasda_trends"](["Python | snake", "A"], comparable=True, anchor="Python | company", pace=(0, 0), name="other")
    assert [c[1] for c in FakeTrends.calls if c[0] == "payload"] == [("/m/05tb5", "A", "/m/0hmyfsv")]   # another kind: both kept
    assert list(wide(out / "other.csv").columns) == ["date", "Python", "A"]


def test_months_start_at_the_start_and_a_keyword_called_date(lib):
    space, out = lib
    class Weeks(FakeTrends):
        def interest_over_time(self):
            dates = pd.date_range("2021-12-26", periods=6, freq="W", name="date")   # Google's first week begins before 2022
            return pd.DataFrame({k: [10.0] * 6 for k in self.kw}, index=dates)
    sys.modules["pytrends.request"].TrendReq = Weeks
    space["lasda_trends"](["date", "Apple"], start="2022-01-01", end="2025-12-31", every="month", pace=(0, 0), name="m")
    t = pd.read_csv(out / "m.csv")
    assert set(t["date"]) == {"2022-01-01"} and list(dict.fromkeys(t["keyword"])) == ["date", "Apple"]
    space["lasda_trends"](["date"], start="2022-01-01", end="2025-12-31", every="year", pace=(0, 0), name="y")
    assert pd.read_csv(out / "y.csv")["date"].tolist() == ["2022-01-01"]
    space["lasda_trends"](["date"], start="2022-01-01", end="2025-12-31", pace=(0, 0), name="w")   # as Google gives it: weeks
    assert pd.read_csv(out / "w.csv")["date"].iloc[0] == "2021-12-26"


def test_a_common_word_is_looked_up_again_with_its_category(lib):
    """Siva (29 Dec 2026): "apple | company" came back as the exact words. Google's topic search gives no topics for some
    single common words when a program asks ("apple", "amazon"), but finds them with the category added."""
    space, _ = lib
    class C:
        asked = []
        def suggestions(self, term):
            C.asked.append(term)
            return [] if term == "apple" else [{"mid": "/m/0k8z", "title": "Apple", "type": "Technology company"},
                                               {"mid": "/m/014j1m", "title": "Apple", "type": "Fruit"}]
    got = space["_match"](C(), "apple", "company")
    assert C.asked == ["apple", "apple company"] and got["topic_id"] == "/m/0k8z" and got["how"] == "matches the category"
    C.asked.clear()
    class D(C):
        def suggestions(self, term):
            C.asked.append(term)
            return [{"mid": "/m/1", "title": "Apple", "type": "Fruit"}] if term != "apple corporation" else \
                   [{"mid": "/m/0k8z", "title": "Apple", "type": "Technology company"}]
    got = space["_match"](D(), "apple", "company")   # no company yet: the category's dictionary words, until one is found
    assert C.asked == ["apple", "apple company", "apple corporation"] and got["topic_id"] == "/m/0k8z"
    assert [o["type"] for o in got["options"]] == ["Technology company", "Fruit"]     # every topic of its name, best fit first
    C.asked.clear()
    class E(C):
        def suggestions(self, term):
            C.asked.append(term)
            return [{"mid": "/m/1", "title": "Apple", "type": "Fruit"}] if term != "apple brand" else \
                   [{"mid": "/m/9", "title": "Apple", "type": "Brand"}]
    got = space["_match"](E(), "apple", "company")   # none in the dictionary words: the related kinds next (brand)
    assert C.asked == ["apple", "apple company", "apple corporation", "apple business", "apple firm", "apple manufacturer",
                       "apple brand"] and got["topic_id"] == "/m/9"
    assert len(got["options"]) == 2                                                  # the researcher can still choose


def test_the_options_put_the_keywords_own_topics_first(lib):
    """Siva (29 Dec 2026): "apple | organisation" listed authors and other companies before Apple itself."""
    space, _ = lib
    found = [{"mid": "/a", "title": "Amelia Thorne", "type": "Author"}, {"mid": "/o", "title": "OpenAI", "type": "Artificial intelligence company"},
             {"mid": "/u", "title": "UNICEF", "type": "Organization"}, {"mid": "/k", "title": "Apple", "type": "Technology company"},
             {"mid": "/f", "title": "Apple", "type": "Fruit"}]
    opts = space["_options"](found, "apple", "organisation")
    assert [o["mid"] for o in opts] == ["/k", "/f", "/u"]          # Apple's own topics, then the category's kind; no author, no OpenAI
    assert space["_group"]("organisation") == "organization" and space["_group"]("companies") == "company"


def test_the_helper_needs_no_pandas_for_its_part():
    """The LASDA Helper app has no pandas (only LASDA's analysis Python has it): the time estimate, the script and the
    progress lines it works out itself must not import pandas (they did once: 'Get the data' failed in the app)."""
    import subprocess
    check = (
        "import sys; sys.modules['pandas'] = None; sys.modules['numpy'] = None\n"
        "from pathlib import Path\n"
        "from lasda_core import extract\n"
        "s, _ = extract.settle({'comparable': False}, '', ['apple', 'nokia', 'flu'])\n"
        "k = extract.clean_keywords(['apple | company', 'nokia | company'])\n"
        "print(extract.keyword_timing(s, k)['requests'], extract.timing(s, 3)['requests'])\n"
        "extract.keyword_code(s, k, 'google_trends_x'); extract.code(s, ['flu'], 'google_trends_x')\n"
        "space = {'OUT': Path('.')}; exec(extract.LIBRARY.read_text(encoding='utf-8'), space); print(space['_words'](90))\n"
    )
    r = subprocess.run([sys.executable, "-c", check], cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[0] == "2 3"


def test_no_keyword_with_data_still_saves_the_file_saying_so(lib):
    """Every keyword checked and none has data: the file lists each with the reason (it used to stop with an error)."""
    space, out = lib
    space["lasda_trends"](["Nobody searches this"], geo="US", pace=(1, 2))
    t = pd.read_csv(out / "google_trends.csv")
    assert list(t.columns) == COLUMNS and len(t) == 1
    assert t.iloc[0]["result"] == "no data: Google Trends has too few searches for this"
