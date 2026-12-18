"""Steps 3 to 5 end to end with a stand-in model: preparation code in one language, analysis in another, the
results index, and the report. The generated code runs with the test interpreter (and R for the R cases)."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lasda_core import engine, profiler
from lasda_core.env_manager import rscript_path
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig


@pytest.fixture(autouse=True)
def test_python(monkeypatch):
    """LASDA's analysis Python is the test interpreter here (it has pandas, statsmodels, matplotlib, openpyxl)."""
    monkeypatch.setattr(engine, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)

PREP_CODE = {
    "python": """# Summary: Keeps customers with a known region and adds the spend per visit.
analysis_data = customers[customers["region"].notna()].copy()
analysis_data["spend_per_visit"] = analysis_data["spend"] / analysis_data["visits"].clip(lower=1)
save_table(pd.DataFrame({"step": ["drop missing region"], "rows_before": [len(customers)],
                         "rows_after": [len(analysis_data)], "note": [""]}), "prep_log")
analysis_data = save_analysis_data(analysis_data)""",
    "r": """# Summary: Keeps customers with a known region and adds the spend per visit.
analysis_data <- customers[!is.na(customers$region) & customers$region != "", ]
analysis_data$spend_per_visit <- analysis_data$spend / pmax(analysis_data$visits, 1)
save_table(data.frame(step = "drop missing region", rows_before = nrow(customers), rows_after = nrow(analysis_data),
                      note = ""), "prep_log")
analysis_data <- save_analysis_data(analysis_data)""",
}


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(3)
    n = 300
    sat = rng.integers(1, 8, n)
    df = pd.DataFrame({"Customer ID": range(1, n + 1), "Satisfaction": sat,
                       "Spend": 20 + 5 * sat + rng.normal(0, 6, n), "Visits": rng.poisson(3, n),
                       "Region": rng.choice(["north", "south", "east"], n),
                       "Signup Date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")})
    df.loc[:4, "Region"] = None
    df.to_csv(tmp_path / "customers.csv", index=False)
    return tmp_path


@pytest.fixture
def fake_llm(monkeypatch):
    calls = {"code": None}

    def chat(cfg, system, user, **k):
        if user == "Reply with OK.":
            return "OK"
        return "```\n" + calls["code"] + "\n```"

    def chat_json(cfg, system, user, **k):
        if "data manager" in system:
            return {"combine": "One file, nothing to combine.", "steps": ["Drop rows without a region"],
                    "new_variables": ["spend_per_visit: spend / visits"], "exclusions": []}, "{}"
        if "review" in system.lower():
            return {"concerns": []}, "{}"
        return {}, "{}"

    monkeypatch.setattr(engine, "chat", chat)
    monkeypatch.setattr(engine, "chat_json", chat_json)
    monkeypatch.setattr(engine, "warm", lambda *a, **k: None)
    return calls


PLAN = {"title": "Spend", "hypotheses": [{"id": "H1", "statement": "More satisfied customers spend more.",
                                          "dependent_variable": "spend", "independent_variables": ["satisfaction"],
                                          "controls": [], "expected_direction": "positive", "model": "ols",
                                          "test": "OLS regression"}],
        "descriptive": [{"id": "D1", "question": "How does spend differ by region?", "variables": ["spend"],
                         "group_by": "region"}]}


def _languages():
    out = [("python", "python")]
    if rscript_path():
        out += [("r", "python"), ("python", "r")]
    return out


@pytest.mark.parametrize("prep_lang,analysis_lang", _languages())
def test_prepare_then_analyse(data_dir, fake_llm, prep_lang, analysis_lang):
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    fake_llm["code"] = PREP_CODE[prep_lang]
    gen = engine.generate_prep_code(Job("t"), cfg, cfg, prof, prep_lang, "Drop rows without a region.", ["types"],
                                    "H1: satisfaction raises spend", 42, info_config={"analysis_name": "Pipe"})
    run_dir = Path(gen["run_dir"])
    assert gen["tested"] and Path(gen["script"]).name.startswith("prepare_data.")
    assert "spend_per_visit" in gen["code"]

    # the researcher edits the code before applying it
    edited = gen["code"].replace("spend_per_visit", "spend_visit")
    applied = engine.apply_prep_code(Job("t"), run_dir, edited)
    assert applied["prepared_rows"] == 295 and applied["raw_rows"] == 300 and applied["code_edited"]
    assert "spend_visit" in applied["preview"]["columns"] and applied["preview"]["n_rows"] == 295
    assert len(applied["prep_log"]) == 2

    plan = engine.normalize_plan(PLAN)
    res = engine.generate_code(Job("t"), cfg, cfg, plan, analysis_lang, 0.05, 42, {"hypotheses": "H1"}, "prompt",
                               [], run_dir=run_dir)
    assert "data_preparation" in res["code"] and "analysis_data" in res["code"]
    assert "lasda_test(" in res["code"] and not res["failed"]

    out = engine.apply_analysis(Job("t"), run_dir, None)
    index = json.loads(Path(out["results_json"]).read_text())
    h1 = next(x for x in index["items"] if x["id"] == "H1")
    assert h1["decision"] == "Supported" and h1["estimate"] > 3 and h1["n"] == 295
    d1 = next(x for x in index["items"] if x["id"] == "D1")
    assert d1["tables"] and d1["decision"] == "Done"
    assert out["results_xlsx"] and Path(out["results_xlsx"]).exists()

    rep = engine.report_from_folder(Job("t"), cfg, run_dir, instructions="Keep it short.")
    assert Path(rep["report"]).exists()
    names = zipfile.ZipFile(rep["replication_zip"]).namelist()
    assert any(n.startswith("data_preparation/prepare_data.") for n in names)
    assert f"analysis/analysis.{'py' if analysis_lang == 'python' else 'R'}" in names
    assert "analysis/output/results.json" in names and "README.md" in names
    assert not any(n.endswith("analysis_data.csv") for n in names)   # never the data


def test_data_as_is(data_dir, fake_llm):
    prof = profiler.profile(data_dir, ["customers.csv"])
    applied = engine.use_data_as_is(Job("t"), prof, "customers.csv", info_config={"analysis_name": "AsIs"})
    assert applied["skipped"] and applied["prepared_rows"] == 300
    assert applied["preview"]["columns"][:2] == ["customer_id", "satisfaction"]


def test_repair(data_dir, fake_llm):
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    fake_llm["code"] = PREP_CODE["python"]
    gen = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "", [], "", 42)
    broken = gen["code"].replace('customers["region"]', 'customers["regionn"]')
    with pytest.raises(RuntimeError, match="stopped with an error"):
        engine.apply_prep_code(Job("t"), gen["run_dir"], broken)
    fake_llm["code"] = gen["code"]   # the model returns the working script
    fixed = engine.repair_code(Job("t"), cfg, gen["run_dir"], "prep", broken, "KeyError: regionn")
    assert 'customers["region"]' in fixed["code"]
