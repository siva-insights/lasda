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
                {"mid": "/m/07z_r3", "title": "Bed Bath & Beyond", "type": "Online retail company"}] if "BED BATH" in keyword else []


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
    assert sum(FakeTrends.waits) >= 1800 + 2 * 180 and not (out / "google_trends_saved" / "cooldown.json").exists()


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
    assert json.loads((out / "google_trends_saved" / "cooldown.json").read_text())["until"]   # a rerun waits it out first


def test_topics_prefer_companies(lib):
    space, out = lib
    space["lasda_trends"](["BED BATH & BEYOND INC", "Nokia"], search="topic", pace=(0, 0))
    terms = pd.read_csv(out / "google_trends_terms.csv").set_index("term")
    assert terms.loc["BED BATH & BEYOND INC", "searched_as"] == "Bed Bath & Beyond" and terms.loc["BED BATH & BEYOND INC", "topic_id"] == "/m/07z_r3"
    assert terms.loc["Nokia", "topic_type"].startswith("no topic found") and "BED BATH & BEYOND INC" in pd.read_csv(out / "google_trends.csv")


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
