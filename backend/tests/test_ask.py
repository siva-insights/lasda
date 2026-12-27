"""Ask your data: the session keeps the data and variables, the model's code is run and fixed once, typed numbers
are flagged, and the downloaded script is checked by running it again from the start."""
import json
import sys
import time

import pytest

from lasda_core import ask, llm, profiler
from lasda_core.jobs import start_job


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(ask, "analysis_python", lambda: sys.executable)
    (tmp_path / "sales.csv").write_text("date,region,sales\n2023-01-01,North,10\n2023-01-02,South,5\n2023-02-01,North,20\n2023-02-03,East,7\n")
    (tmp_path / "regions.csv").write_text("region,manager\nNorth,Asha\nSouth,Ben\nEast,Chen\n")
    yield tmp_path
    for s in list(ask.SESSIONS.values()):
        s.close()
    ask.SESSIONS.clear()


def wait(job):
    while job.status == "running":
        time.sleep(0.05)
    assert job.status == "done", (job.status, job.error, job.log[-5:])
    return job.result


def fake_model(monkeypatch, replies):
    """The model's replies in order; the prompts it got are kept."""
    seen = []

    def chat(cfg, system, user, **kw):
        seen.append(user)
        return replies.pop(0)
    monkeypatch.setattr(llm, "chat", chat)
    return seen


CFG = {"provider": "ollama", "model": "test"}


def test_tables_shared_columns_and_setup(data):
    v = ask.start(str(data), ["sales.csv", "regions.csv"])
    assert [t["name"] for t in v["tables"]] == ["sales", "regions"]
    assert v["common"] == [{"tables": ["sales", "regions"], "columns": ["region"]}]
    assert 'sales["date"] = pd.to_datetime' in v["setup"] and "DATA_DIR = Path(" in v["setup"]
    one = ask.start(str(data), ["sales.csv"])
    assert one["tables"][0]["name"] == "df"


def test_question_runs_and_variables_carry_over(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv", "regions.csv"])
    seen = fake_model(monkeypatch, [
        "```python\n# Title: Total by region\ntotals = sales.groupby('region')['sales'].sum()\ndisplay(totals)\n"
        "top = totals.idxmax()\nprint(f\"Answer: {top} has the highest total ({totals.max():,.0f}).\")\n```",
        "```python\n# Title: Share of the top region\nshare = totals.max() / totals.sum()\nprint(f\"Answer: {share:.0%} of sales.\")\n```"])
    s1 = wait(start_job("ask", ask.ask, v["session"], "Which region sells most?", CFG))
    assert s1["status"] == "ok" and s1["n"] == 1 and s1["title"] == "Total by region"
    assert s1["answer"] == "North has the highest total (30)." and s1["unchecked"] == []
    assert s1["outputs"][0]["type"] == "table" and s1["outputs"][0]["rows"][1] == ["North", "30"]
    s2 = wait(start_job("ask", ask.ask, v["session"], "What share is that?", CFG))
    assert s2["status"] == "ok" and s2["answer"] == "71% of sales."   # `totals` from step 1 is still there
    assert "totals (Series)" in seen[1] and "1. Total by region" in seen[1]   # the model is told what exists


def test_failed_code_gets_one_fix_from_the_real_error(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    seen = fake_model(monkeypatch, ["```python\nprint(df['amount'].sum())\n```",
                                    "```python\nprint(f\"Answer: {df['sales'].sum()}\")\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "Total sales?", CFG))
    assert s["status"] == "ok" and s["fixed"] and s["answer"] == "42"
    assert "KeyError" in seen[1] and "amount" in seen[1]


def test_typed_numbers_are_flagged(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    fake_model(monkeypatch, ["```python\nprint('Answer: North sold 1081.38 in total.')\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "How much did North sell?", CFG))
    assert s["unchecked"] == ["1081.38"]
    assert ask.unchecked_numbers("Top 3 regions in 2023", "", [], 'print("Answer: Top 3 regions in 2023")') == []


def test_no_file_reading_or_forbidden_calls(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    fake_model(monkeypatch, ["```python\nimport subprocess\nx = pd.read_csv('other.csv')\n```",
                             "```python\nimport subprocess\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "Load the other file", CFG))
    assert s["status"] == "failed" and "subprocess" in s["error"]


def test_manual_mode_then_run_and_chart(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    fake_model(monkeypatch, ["```python\n# Title: Sales by month\nm = df.groupby(df['date'].dt.month)['sales'].sum()\n"
                             "fig, ax = plt.subplots()\nm.plot(ax=ax)\nax.set_title('Sales by month')\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "Plot sales by month", CFG, "manual"))
    assert s["status"] == "pending" and s["outputs"] == [] and s["n"] is None
    view = wait(start_job("ask", ask.run_code, v["session"], s["id"], s["code"]))
    step = view["steps"][0]
    assert step["status"] == "ok" and step["n"] == 1 and [o["type"] for o in step["outputs"]] == ["image"]


def test_editing_an_earlier_step_reruns_the_later_ones(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    fake_model(monkeypatch, ["```python\nbase = df['sales'].sum()\nprint(base)\n```",
                             "```python\nprint(f\"Answer: {base * 2}\")\n```"])
    s1 = wait(start_job("ask", ask.ask, v["session"], "Base", CFG))
    wait(start_job("ask", ask.ask, v["session"], "Double", CFG))
    view = wait(start_job("ask", ask.run_code, v["session"], s1["id"], "base = 100\nprint(base)"))
    assert [s["status"] for s in view["steps"]] == ["ok", "ok"]
    assert view["steps"][1]["printed"].strip() == "Answer: 200"   # step 2 ran again on the edited value
    view = wait(start_job("ask", ask.delete_step, v["session"], s1["id"]))
    assert view["steps"][0]["status"] == "failed" and "base" in view["steps"][0]["error"]   # it needed step 1


def test_stop_then_a_fresh_session_replays_the_steps(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    fake_model(monkeypatch, ["```python\nkeep = 7\nprint(keep)\n```", "```python\nimport time\ntime.sleep(30)\n```",
                             "```python\nprint(f\"Answer: {keep}\")\n```"])
    wait(start_job("ask", ask.ask, v["session"], "Keep", CFG))
    job = start_job("ask", ask.ask, v["session"], "Slow", CFG)
    time.sleep(1.5)
    job.stop()
    while job.status == "running":
        time.sleep(0.05)
    assert job.status == "stopped"
    s3 = wait(start_job("ask", ask.ask, v["session"], "Still there?", CFG))
    assert s3["answer"] == "7"


def test_download_is_checked_by_a_fresh_run(data, monkeypatch, tmp_path):
    v = ask.start(str(data), ["sales.csv", "regions.csv"])
    fake_model(monkeypatch, ["```python\n# Title: Sales by manager\nm = sales.merge(regions, on='region')\n"
                             "t = m.groupby('manager')['sales'].sum()\ndisplay(t)\nprint(f\"Answer: {t.idxmax()}\")\n```"])
    wait(start_job("ask", ask.ask, v["session"], "Sales by manager", CFG))
    r = wait(start_job("ask", ask.export, v["session"], "py"))
    assert r["checked"] and r["differences"] == [] and r["filename"].endswith(".py")
    assert "# ---- 1. Sales by manager ----" in r["content"] and "# Title:" not in r["content"]
    script = tmp_path / "out.py"
    script.write_text(r["content"])
    import subprocess
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, env={"MPLBACKEND": "Agg", "PATH": ""})
    assert out.returncode == 0 and "Answer: Asha" in out.stdout   # the downloaded script runs on its own
    nb = json.loads(wait(start_job("ask", ask.export, v["session"], "ipynb"))["content"])
    assert nb["nbformat"] == 4 and any("1. Sales by manager" in c["source"] for c in nb["cells"])


def test_a_printed_method_counts_as_an_error(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    seen = fake_model(monkeypatch, ["```python\nt = df.groupby('region')['sales'].sum()\nprint(f\"Answer: {t.idxmax}\")\n```",
                                    "```python\nt = df.groupby('region')['sales'].sum()\nprint(f\"Answer: {t.idxmax()}\")\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "Top region?", CFG))
    assert s["fixed"] and s["answer"] == "North" and "call it with ()" in seen[1]
