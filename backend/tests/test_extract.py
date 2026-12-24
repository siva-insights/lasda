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
    table = pd.read_csv(out / "google_trends.csv")
    assert list(table.columns) == ["date", "Apple", "Nokia"] and len(table) == 4
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("term")
    assert terms.loc["Nobody searches this", "status"] == "no data" and terms.loc["Apple", "status"] == "ok"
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
    assert list(pd.read_csv(out / "google_trends.csv").columns) == ["date", "Apple", "Nokia"]


def test_google_keeps_refusing(lib):
    space, out = lib
    FakeTrends.script = {n: "429 Too Many Requests" for n in range(1, 20)}
    with pytest.raises(RuntimeError, match="keeps refusing"):
        space["lasda_trends"](["Apple"], pace=(0, 0), cooldown=(1800, 43200))
    assert json.loads((out / "google_trends_lasda" / "saved" / "cooldown.json").read_text())["until"]   # a rerun waits it out first


def test_topics_prefer_companies(lib):
    space, out = lib
    space["lasda_trends"](["BED BATH & BEYOND INC", "Nokia"], search="topic", prefer="company", pace=(0, 0))
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("term")
    assert terms.loc["BED BATH & BEYOND INC", "searched_as"] == "Bed Bath & Beyond" and terms.loc["BED BATH & BEYOND INC", "topic_id"] == "/m/07z_r3"
    assert terms.loc["Nokia", "topic_type"].startswith("no topic found") and "BED BATH & BEYOND INC" in pd.read_csv(out / "google_trends.csv")
    space["lasda_trends"](["NOKIA CORP"], search="topic", prefer="company", pace=(0, 0), name="nokia")
    assert pd.read_csv(out / "nokia_terms.csv").loc[0, "topic_id"] == "/m/05b5c"     # not the rare "Nokia Corp" that matches the name exactly


def test_comparable_scores_with_an_anchor(lib):
    space, out = lib
    space["lasda_trends"]([f"Firm {i}" for i in range(6)] + ["Costco"], comparable=True, anchor="Costco", batch=4, pace=(0, 0))
    payloads = [c[1] for c in FakeTrends.calls if c[0] == "payload"]
    assert payloads == [("Firm 0", "Firm 1", "Firm 2", "Firm 3", "Costco"), ("Firm 4", "Firm 5", "Costco")]
    table = pd.read_csv(out / "google_trends.csv")
    assert "Costco" not in table and list(table.columns)[1:] == [f"Firm {i}" for i in range(6)]
    terms = pd.read_csv(out / "google_trends_terms.csv")
    assert terms["scale_factor"].tolist() == [1.0] * 6        # the stand-in's anchor is the same in both groups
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
    table = pd.read_csv(tmp_path / "google_trends_x.csv")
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
        assert row["topic_id"] == want and (prefer != "film" or "no topic of the kind" in row["topic_type"])   # none of that kind: said so
    s, _ = extract.settle({"search": "topic", "prefer": "disease"}, "worldwide since 2019, as diseases", ["flu"])
    assert (s["search"], s["prefer"]) == ("topic", "disease")
    s, _ = extract.settle({"search": "topic", "prefer": "company"}, "Google's topics for these words", ["flu"])
    assert s["prefer"] == ""                                                                         # a kind nobody named is not used



def test_how_often(lib):
    space, out = lib
    space["lasda_trends"](["Apple"], pace=(0, 0), every="month", name="m")         # the stand-in gives 4 weeks of January 2021
    m = pd.read_csv(out / "m.csv")
    assert list(m["date"]) == ["2021-01-01"] and m["Apple"].iloc[0] == round((10 + 11 + 12 + 13) / 4, 2)
    space["lasda_trends"](["Apple"], pace=(0, 0), every="year", name="y")
    assert list(pd.read_csv(out / "y.csv")["date"]) == ["2021-01-01"]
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
