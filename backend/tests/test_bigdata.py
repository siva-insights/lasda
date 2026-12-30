"""Large data files: every row is used with DuckDB, memory stays small, and the local model is paused only when a run would
not fit (tested on a small file treated as large; the 5 GB check is in TRACKER.md)."""
import subprocess
import sys

import pandas as pd
import pytest

pytest.importorskip("duckdb")

from lasda_core import ask, bigdata, codegen, engine, profiler, prompts  # noqa: E402


@pytest.fixture
def big(tmp_path, monkeypatch):
    """A 3,000-row file that LASDA treats as large (the size limit set to 1 byte), with -99 codes and Yes/No answers."""
    monkeypatch.setattr(bigdata, "LARGE_BYTES", 1)
    monkeypatch.setattr(bigdata, "cache_dir", lambda: (tmp_path / "cache").mkdir(exist_ok=True) or tmp_path / "cache")
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "_ensure_package", lambda *a: None)
    n = 3000
    df = pd.DataFrame({"Customer ID": range(n), "plan": ["Basic", "Standard", "Premium"] * (n // 3),
                       "spend": [20 + (i % 3) * 15 + (i % 7) for i in range(n)], "age": [-99 if i % 100 == 0 else 20 + i % 50 for i in range(n)],
                       "renewed": ["Yes", "No", "Yes"] * (n // 3), "city": [f"City {i % 120}" for i in range(n)]})
    (tmp_path / "data").mkdir()
    df.to_csv(tmp_path / "data" / "customers.csv", index=False)
    return tmp_path


def test_the_model_is_paused_only_when_a_run_does_not_fit(monkeypatch):
    paused = []
    monkeypatch.setattr(bigdata, "loaded_models", lambda: [("qwen2.5-coder:7b", 5 * bigdata.GB)])
    monkeypatch.setattr(bigdata, "unload", lambda name: paused.append(name) or True)
    monkeypatch.setattr(bigdata, "free_memory", lambda: 10 * bigdata.GB)
    assert bigdata.make_room(None, 2 * bigdata.GB) == [] and not paused             # small data: no wait
    assert bigdata.make_room(None, 9 * bigdata.GB) == ["qwen2.5-coder:7b"]          # does not fit next to the model
    monkeypatch.setattr(bigdata, "loaded_models", lambda: [])
    assert bigdata.make_room(None, 9 * bigdata.GB) == []                            # a cloud model: nothing to pause
    assert bigdata.script_need("x = 1\n# LASDA memory need: 123 bytes   (large data)\n") == 123 and bigdata.script_need("x = 1") == 0
    assert bigdata.step_need('d = sql("SELECT a, b FROM df")\nm = smf.ols("a ~ b", d).fit()', 10_000_000) > 0
    assert bigdata.step_need('display(sql("SELECT plan, avg(spend) FROM df GROUP BY plan"))', 10_000_000) == 0   # SQL summaries never wait


def test_a_large_file_is_profiled_over_every_row(big):
    prof = profiler.profile(big / "data", ["customers.csv"])
    d = prof["datasets"][0]
    assert d["large"] and d["rows"] == 3000 and not d["truncated"]
    cols = {c["name"]: c for c in d["columns"]}
    assert cols["renewed"]["top_values"] == {"Yes": 2000, "No": 1000}               # text as written, not true/false
    assert cols["age"]["issues"][0]["codes"] == {"-99": 30}                          # exact, over every row
    assert 110 <= cols["city"]["n_unique"] <= 130 and sum(cols["plan"]["top_values"].values()) == 3000
    assert profiler.profile(big / "data", ["customers.csv"])["datasets"][0]["rows"] == 3000   # again: from the saved summary


def _run(folder, text):
    script = folder / "prepare_data.py"
    script.write_text(text, encoding="utf-8")
    codegen.install_library(folder, "python")
    r = subprocess.run([sys.executable, script.name], cwd=folder, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]


def test_large_cleaning_runs_in_sql_and_the_analysis_loads_only_the_plans_columns(big):
    prof = profiler.profile(big / "data", ["customers.csv"])
    head = codegen.header("python", prof, "test", 42, 0.05)
    assert "# LASDA memory need:" in head and 'lasda_table("customers"' in head and "pd.read_csv" not in head.split("# ---- Load data")[1]
    body = '''
con.execute("""CREATE VIEW step1 AS SELECT customer_id, plan, spend, NULLIF(age, -99) AS age,
    CASE WHEN renewed = 'Yes' THEN 1 WHEN renewed = 'No' THEN 0 ELSE NULL END AS renewed01, city FROM customers""")
n = con.sql("SELECT count(*) FROM step1").fetchall()[0][0]
save_table(con.sql("SELECT plan, count(*) AS n FROM step1 GROUP BY plan"), "plan_counts")
analysis_data = save_analysis_data(con.sql("SELECT * FROM step1"))
'''
    work = big / "prep"
    work.mkdir()
    _run(work, head + body)
    out = pd.read_csv(work / "output" / "analysis_data.csv")
    assert len(out) == 3000 and out["age"].isna().sum() == 30 and out["renewed01"].sum() == 2000
    r = subprocess.run([sys.executable, "prepare_data.py"], cwd=work, capture_output=True, text=True, timeout=300,
                       env={**__import__("os").environ, "LASDA_TRY_ROWS": "100"})
    assert r.returncode == 0 and len(pd.read_csv(work / "output" / "analysis_data.csv")) == 100   # checking new code: the first rows
    _run(work, head + body)                                                                       # Apply: every row again
    assert (work / "output" / "tables" / "plan_counts.csv").exists()
    # Step 5: the cleaned table is large too; only the plan's columns are loaded, all rows
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "statement": "Spend differs by plan", "dependent_variable": "spend",
                                                  "independent_variables": ["plan"]}],
                                  "descriptive": [{"id": "D1", "question": "How old are the customers (age)?", "variables": []}]})
    prepared = engine._for_large(profiler.profile(work / "output", ["analysis_data.csv"]), plan, "python")
    assert prepared["datasets"][0]["load_columns"] == ["plan", "spend", "age"]       # age: named in D1's question
    head5 = codegen.header("python", prepared, "test", 42, 0.05)
    assert "usecols=['plan', 'spend', 'age']" in head5 and "astype('category')" in head5
    work5 = big / "analysis"
    work5.mkdir()
    _run(work5, head5 + 'print(len(analysis_data), list(analysis_data.columns), str(analysis_data["plan"].dtype))\n'
                        'assert len(analysis_data) == 3000 and list(analysis_data.columns) == ["plan", "spend", "age"]\n')
    with pytest.raises(RuntimeError, match="choose Python"):
        engine._for_large(profiler.profile(work / "output", ["analysis_data.csv"]), plan, "r")
    with pytest.raises(RuntimeError, match="Choose Python"):
        engine._large_prep_ok(prof, "r", big)
    assert "fetchall()[0][0]" in prompts.large_prep_rules(["customers"]) and "ELSE col END" in prompts.large_prep_rules(["customers"])


def test_ask_reads_a_large_file_with_sql(big, monkeypatch):
    monkeypatch.setattr(ask, "analysis_python", lambda: sys.executable)
    v = ask.start(str(big / "data"), ["customers.csv"])
    s = ask.get(v["session"])
    try:
        assert s.large and "LARGE DATA" in ask.large_rules(s) and "def sql(query)" in s.setup
        r = s.run('by_plan = sql("SELECT plan, avg(spend) AS mean_spend, count(*) AS n FROM df GROUP BY plan ORDER BY mean_spend")\n'
                  'print(f"Answer: {by_plan.n.sum()} rows, top {by_plan.plan.iloc[-1]}")', None)
        assert r["error"] is None and "Answer: 3000 rows, top Premium" in r["printed"]
        assert ask._check("sql(\"SELECT * FROM read_csv('x.csv')\")", "python") == ["reading or writing files"]
    finally:
        s.close()
        ask.SESSIONS.clear()
