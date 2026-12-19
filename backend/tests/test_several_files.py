"""Several data files in Step 4: each analysis uses its own file, and files are merged only when the researcher's
instruction says so. Also: the sheets of a workbook as files of their own."""
import copy
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lasda_core import combine, dashboard, engine, formats, profiler, spss
from lasda_core.env_manager import rscript_path
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig

CFG = LLMConfig("ollama", "fake")


@pytest.fixture(autouse=True)
def this_python(monkeypatch):
    for m in (engine, profiler, combine):
        monkeypatch.setattr(m, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(engine, "warm", lambda *a, **k: None)
    monkeypatch.setattr(engine, "chat", lambda *a, **k: "OK")


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(5)
    n = 200
    c = pd.DataFrame({"Customer ID": range(1, n + 1), "Plan": rng.choice(["basic", "pro"], n), "Income": rng.normal(50, 9, n).round(2)})
    c["Satisfaction"] = (0.1 * c["Income"] + rng.normal(0, 1, n)).round(2)
    c.to_csv(tmp_path / "customers.csv", index=False)
    ids = np.repeat(np.arange(1, 181), rng.integers(1, 5, 180))   # 20 customers bought nothing
    pd.DataFrame({"customer_id": ids, "amount": (20 + ids % 7 + rng.normal(0, 3, len(ids))).round(2),
                  "channel": rng.choice(["web", "shop"], len(ids))}).to_csv(tmp_path / "purchases.csv", index=False)
    pd.DataFrame({"plan": ["basic", "pro"], "support_hours": [8, 24]}).to_csv(tmp_path / "plans.csv", index=False)
    pd.DataFrame({"colour": ["red", "blue", "red"], "score": [1.5, 2.5, 3.5]}).to_csv(tmp_path / "other.csv", index=False)
    return tmp_path


def H(i, y, *x, **k):
    return {"id": i, "statement": f"{y} and {x}", "dependent_variable": y, "independent_variables": list(x), "controls": [], **k}


def start(folder, files, monkeypatch, plan, **k):
    """Step 2 with these files ticked, 3.1 Ready to analyse, then Refine (4.4) with this plan from the model."""
    monkeypatch.setattr(engine, "chat_json", lambda *a, **kw: (copy.deepcopy(plan), "{}"))
    prof = profiler.profile(folder, files)
    r = engine.use_data_as_is(Job("t"), prof, files, info_config={"analysis_name": "Files"})
    out = engine.make_plan(Job("t"), CFG, r["prepared"], "", "python", 0.05, 42, False, insights=(), own_hypotheses=True,
                           run_dir=r["run_dir"], **k)
    return Path(r["run_dir"]), out


def say(run_dir, out, words=""):
    """The plan checked again with this instruction (4.5 and Approve)."""
    return engine.check_tables(Job("t"), run_dir, engine.normalize_plan(out["plan"]), out["prepared"], words)


BUY = "Merge customers.csv and purchases.csv by customer_id."


PLAN = {"hypotheses": [H("H1", "satisfaction", "income"), H("H2", "satisfaction", "amount")]}


def test_nothing_is_merged_unless_the_researcher_says_so(folder, monkeypatch):
    run_dir, out = start(folder, ["customers.csv", "purchases.csv"], monkeypatch, PLAN)
    h1, h2 = out["plan"]["hypotheses"]
    assert h1["data"] == "customers" and not h1["waiting"] and h1["model"] == "ols"
    assert h2["waiting"] == ["customers+purchases"] and not out["plan"]["combined"]
    note, = out["warnings"]   # what is left out, and the sentence that brings it in
    assert note.startswith("H2 is left out") and "Merge purchases.csv into customers.csv by customer_id." in note
    assert "180 of 200 rows" in note and "amount_mean" in note
    assert combine.asked_for("Merge purchases.csv into customers.csv by customer_id.", out["prepared"]["datasets"])
    assert "merge" not in (run_dir / "data_preparation" / "prepare_data.py").read_text().split("# ---- Data preparation ----")[1]
    assert sorted(f.name for f in (run_dir / "data_preparation" / "output").glob("*.csv")) == ["customers.csv", "purchases.csv"]

    # approved as it is: the analysis that needs the merge is left out, the other one runs
    plan = engine.without_waiting(engine.normalize_plan(out["plan"]))
    gen = engine.generate_code(Job("t"), CFG, CFG, plan, "python", 0.05, 42, {}, "", [], run_dir=run_dir)
    assert "Hypothesis H1" in gen["code"] and "Hypothesis H2" not in gen["code"] and ".merge(" not in gen["code"].split("# ---- Load data")[1]
    res = engine.apply_analysis(Job("t"), run_dir)
    assert [x["id"] for x in res["items"]] == ["H1"]


@pytest.mark.parametrize("language", ["python"] + (["r"] if rscript_path() else []))
def test_a_merge_the_researcher_asks_for_is_made_and_can_be_taken_back(folder, monkeypatch, language):
    run_dir, out = start(folder, ["customers.csv", "purchases.csv"], monkeypatch, PLAN)
    done = say(run_dir, out, BUY)
    h2 = done["plan"]["hypotheses"][1]
    assert h2["data"] == "customers_merged" and h2["independent_variables"] == ["amount_mean"] and not h2["waiting"]
    assert any(c["done"] == "amount_mean" for c in done["plan"]["corrections"])
    saved = pd.read_csv(run_dir / "data_preparation" / "output" / "customers_merged.csv")
    buys = pd.read_csv(folder / "purchases.csv").groupby("customer_id")["amount"].mean()
    assert len(saved) == 200 and saved["amount_mean"].isna().sum() == 20
    assert np.allclose(saved.set_index("customer_id")["amount_mean"].dropna(), buys)

    plan = engine.without_waiting(engine.normalize_plan(done["plan"]))
    gen = engine.generate_code(Job("t"), CFG, CFG, plan, language, 0.05, 42, {}, "", ["robust_se"], run_dir=run_dir)
    assert not gen["failed"] and "customers_merged" in gen["code"]
    assert language == "r" or 'customers.merge(_purchases, on=[\'customer_id\'], how="left"' in gen["code"]
    res = engine.apply_analysis(Job("t"), run_dir)
    x = saved.dropna(subset=["amount_mean"])
    slope = np.polyfit(x["amount_mean"], x["satisfaction"], 1)[0]
    d = {d["id"]: d for d in res["decisions"]}
    assert d["H2"]["n"] == 180 and d["H2"]["estimate"] == pytest.approx(slope, rel=1e-4) and not res["concerns"]
    with zipfile.ZipFile(res["code_zip"]) as z:   # the data itself never goes into the code package
        assert not [n for n in z.namelist() if n.endswith(".csv")]
    assert engine.resume(run_dir)["prep"]["prepared"]["datasets"][2]["dataset"] == "customers_merged"

    back = say(run_dir, done)
    assert back["plan"]["hypotheses"][1]["waiting"] and not (run_dir / "data_preparation" / "output" / "customers_merged.csv").exists()


def test_own_words_count_as_the_decision(folder, monkeypatch):
    _, out = start(folder, ["customers.csv", "purchases.csv"], monkeypatch, PLAN, merge_words=BUY)
    assert not out["warnings"] and out["plan"]["hypotheses"][1]["data"] == "customers_merged"


@pytest.mark.parametrize("text,yes", [
    ("merge the two files on customer_id", True), ("Join customers with purchases", True),
    ("Merged data customers_merged: the rows of customers.csv with purchases.csv, linked by customer_id", True),
    ("Do not merge the files", False), ("H1: satisfaction is linked to amount", False),
    ("Customers who joined early are more satisfied", False), ("Join customers with plans", False), ("", False)])
def test_what_counts_as_asking(text, yes):
    files = [{"dataset": "customers", "file": "customers.csv"}, {"dataset": "purchases", "file": "purchases.csv"}]
    assert combine.asked_for(text, files) is yes


def test_one_row_per_group_total_and_count(folder, monkeypatch):
    plan = {"hypotheses": [H("H1", "satisfaction", "support_hours"), H("H2", "amount_sum", "income"), H("H3", "n_purchases", "plan")]}
    run_dir, out = start(folder, ["customers.csv", "purchases.csv", "plans.csv"], monkeypatch, plan)
    assert len(out["warnings"]) == 2
    one = say(run_dir, out, "Join customers.csv with plans.csv")   # each merge is its own decision
    assert [bool(h["waiting"]) for h in one["plan"]["hypotheses"]] == [False, True, True]
    assert any("only 2 different plan" in w for w in one["warnings"])
    both = say(run_dir, one, "Merge the files.")
    d = pd.read_csv(run_dir / "data_preparation" / "output" / "customers_merged.csv")
    total = pd.read_csv(folder / "purchases.csv")
    assert len(d) == 200 and d["amount_sum"].sum() == pytest.approx(total["amount"].sum()) and d["n_purchases"].sum() == len(total)
    assert set(d.loc[d["plan"] == "pro", "support_hours"]) == {24}
    assert len(both["plan"]["combined"]) == 1 and both["plan"]["hypotheses"][2]["dependent_variable"] == "n_purchases"
    syntax = spss.syntax(both["plan"], both["prepared"])
    assert "DATASET NAME customers_merged" in syntax and "DATASET ACTIVATE customers_merged." in syntax


def test_rows_of_one_customer_are_not_independent(folder, monkeypatch):
    run_dir, out = start(folder, ["purchases.csv", "customers.csv"], monkeypatch, {"hypotheses": [H("H1", "amount", "income")]})
    h = say(run_dir, out, BUY)["plan"]["hypotheses"][0]
    assert h["data"] == "purchases_merged" and h["cluster_variable"] == "customer_id" and h["model"] == "mixed"


def test_the_models_own_ideas_never_bring_up_a_merge(folder, monkeypatch):
    idea = {"id": "E1", "question": "q", "kind": "associations", "variables": ["income", "amount"], "suggested": True}
    _, out = start(folder, ["customers.csv", "purchases.csv"], monkeypatch, {"hypotheses": [H("H1", "satisfaction", "income")], "explore": [idea]})
    assert not out["warnings"] and not out["plan"]["explore"]


def test_files_without_a_link_are_said_and_left_out(folder, monkeypatch):
    _, out = start(folder, ["customers.csv", "other.csv"], monkeypatch, {"hypotheses": [H("H1", "satisfaction", "score")]}, merge_words="merge the files")
    assert out["plan"]["hypotheses"][0]["waiting"]
    assert any("share no column" in w for w in out["warnings"])


def test_two_waves_under_each_other(tmp_path, monkeypatch):
    for w, shift in (("wave_1", 0), ("wave_2", 2)):
        rng = np.random.default_rng(shift)
        pd.DataFrame({"id": range(40), "trust": rng.normal(5 + shift, 1, 40).round(2)}).to_csv(tmp_path / f"{w}.csv", index=False)
    run_dir, out = start(tmp_path, ["wave_1.csv", "wave_2.csv"], monkeypatch, {"hypotheses": [H("H1", "trust", "source_file")]})
    assert out["plan"]["hypotheses"][0]["waiting"] and "Stack the files wave_1.csv and wave_2.csv." in out["warnings"][0]
    done = say(run_dir, out, "Stack the files wave_1.csv and wave_2.csv.")
    assert done["plan"]["hypotheses"][0]["model"] == "ttest" and not done["warnings"]
    engine.generate_code(Job("t"), CFG, CFG, engine.normalize_plan(done["plan"]), "python", 0.05, 42, {}, "", [], run_dir=run_dir)
    d, = engine.apply_analysis(Job("t"), run_dir)["decisions"]
    assert d["n"] == 80 and abs(d["estimate"]) == pytest.approx(2, abs=0.6)


def test_keys_as_text_in_one_file(tmp_path, monkeypatch):
    pd.DataFrame({"code_id": ["1", "2", "x3"], "y": [1.5, 2.5, 9.5]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"code_id": [1, 2, 3], "z": [4.5, 5.5, 6.5]}).to_csv(tmp_path / "b.csv", index=False)
    run_dir, out = start(tmp_path, ["a.csv", "b.csv"], monkeypatch, {"hypotheses": [H("H1", "y", "z")]})
    say(run_dir, out, "Merge the two files")
    d = pd.read_csv(run_dir / "data_preparation" / "output" / "a_merged.csv")
    assert d["z"].tolist()[:2] == [4.5, 5.5] and d["z"].isna().sum() == 1


def test_dashboard_shows_the_chosen_table(folder, monkeypatch):
    run_dir, out = start(folder, ["customers.csv", "purchases.csv"], monkeypatch, PLAN)
    monkeypatch.setattr(dashboard, "chat_json", lambda *a, **k: ({"charts": [{"type": "bar", "x": "channel", "y": "amount", "agg": "sum"}]}, "{}"))
    r = dashboard.make_plan(Job("t"), CFG, run_dir, "", table="purchases")
    assert r["plan"]["data"] == "purchases" and r["plan"]["charts"][0]["y"] == "amount" and "channel" in r["variables"]
    plan, _ = dashboard.check_plan(run_dir, r["plan"])
    assert "purchases.csv" in dashboard.write_code(run_dir, plan).read_text()


def test_a_sheet_is_a_file_of_its_own(tmp_path, monkeypatch):
    with pd.ExcelWriter(tmp_path / "study.xlsx") as x:
        pd.DataFrame({"id": [1, 2, 3], "age": [20, 30, 41]}).to_excel(x, sheet_name="People", index=False)
        pd.DataFrame({"id": [1, 2, 3], "score": [5.5, 6.5, 7.7]}).to_excel(x, sheet_name="Wave 2", index=False)
    with zipfile.ZipFile(tmp_path / "all.zip", "w") as z:
        z.write(tmp_path / "study.xlsx", "in/study.xlsx")
    prof = profiler.profile(tmp_path, ["study.xlsx", "study.xlsx/Wave 2", "all.zip/in/study.xlsx/Wave 2"])
    first, second, packed = prof["datasets"]
    assert first["sheets"] == ["People", "Wave 2"] and [c["name"] for c in first["columns"]] == ["id", "age"]
    assert [c["name"] for c in second["columns"]] == ["id", "score"] == [c["name"] for c in packed["columns"]]
    assert (first["dataset"], second["dataset"]) == ("study", "wave_2")
    assert profiler.rows(tmp_path, "study.xlsx/Wave 2")[0] == ["1", "5.5"]
    assert formats.source("all.zip/in/study.xlsx/Wave 2") == ("all.zip", "in/study.xlsx", ".xlsx", True)
    r = engine.use_data_as_is(Job("t"), prof, ["study.xlsx", "study.xlsx/Wave 2"])
    assert pd.read_csv(Path(r["run_dir"]) / "data_preparation" / "output" / "wave_2.csv")["score"].tolist() == [5.5, 6.5, 7.7]
    assert "no sheet named" in profiler.profile(tmp_path, ["study.xlsx/Nope"])["datasets"][0]["error"]
