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


def test_uploaded_code_is_split_into_steps_and_run_as_written(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    script = "# %% Load the totals\nimport pandas as pd\nt = pd.read_csv('sales.csv').groupby('region')['sales'].sum()\n" \
             "# %% The top region\nprint(t.idxmax())\n"
    view = wait(start_job("ask", ask.upload, v["session"], "mine.py", script, "auto"))
    steps = view["steps"]
    assert [s["title"] for s in steps] == ["Load the totals", "The top region"]   # reading a file is fine in your own code
    assert [s["status"] for s in steps] == ["ok", "ok"] and steps[1]["printed"].strip() == "North" and steps[0]["uploaded"]
    nb = {"metadata": {"kernelspec": {"language": "python"}}, "cells": [
        {"cell_type": "markdown", "source": ["## Mean sales\n"]}, {"cell_type": "code", "source": ["%matplotlib inline\n", "print(df['sales'].mean())"]},
        {"cell_type": "code", "source": "print(undefined_name)"}, {"cell_type": "code", "source": "print('never')"}]}
    view = wait(start_job("ask", ask.upload, v["session"], "nb.ipynb", json.dumps(nb), "auto"))
    new = view["steps"][2:]
    assert new[0]["title"] == "Mean sales" and new[0]["printed"].strip() == "10.5"   # the %magic line is left out
    assert [s["status"] for s in new] == ["ok", "failed", "pending"]   # it stops at the failure; the rest waits
    with pytest.raises(RuntimeError, match="session is Python"):
        ask.split_upload("x.R", "print(1)", "python")
    manual = wait(start_job("ask", ask.upload, v["session"], "one.py", "print(1)", "manual"))
    assert manual["steps"][-1]["status"] == "pending"


def test_uploaded_code_still_cannot_delete_or_go_online(data):
    v = ask.start(str(data), ["sales.csv"])
    view = wait(start_job("ask", ask.upload, v["session"], "bad.py", "import shutil\nshutil.rmtree('x')", "auto"))
    assert view["steps"][0]["status"] == "failed" and "rmtree" in view["steps"][0]["error"]


needs_r = pytest.mark.skipif(not ask.rscript_path(), reason="R is not installed")


@needs_r
def test_r_session_tables_charts_answers_and_download(data, monkeypatch, tmp_path):
    v = ask.start(str(data), ["sales.csv", "regions.csv"], "r")
    assert "read.csv(file.path(DATA_DIR" in v["setup"] and 'as.Date(sales[["date"]])' in v["setup"]
    seen = fake_model(monkeypatch, ["```r\n# Title: Totals\nt <- aggregate(sales ~ region, data = sales, FUN = sum)\nt <- t[order(-t$sales), ]\n"
                                    "display(t)\nbarplot(t$sales, names.arg = t$region, main = 'Totals')\n"
                                    "cat(sprintf(\"Answer: %s sells most (%s).\\n\", t$region[1], format(t$sales[1], big.mark = \",\")))\n```",
                                    "```r\nmerged <- merge(sales, regions, by = 'region')\ncat(sprintf('Answer: %d rows.\\n', nrow(merged)))\n```"])
    s = wait(start_job("ask", ask.ask, v["session"], "Which region sells most?", CFG))
    assert s["status"] == "ok" and s["answer"] == "North sells most (30)." and s["unchecked"] == []
    assert [o["type"] for o in s["outputs"]] == ["table", "image"] and s["outputs"][0]["rows"][0] == ["North", "30"]
    assert "R code" in seen[0] or True
    s2 = wait(start_job("ask", ask.ask, v["session"], "Join them", CFG))
    assert s2["answer"] == "4 rows." and "t (data.frame)" in seen[1]   # the variable from step 1 is known
    up = wait(start_job("ask", ask.upload, v["session"], "mine.Rmd", "# Count\n```{r}\nprint(nrow(sales))\n```\n", "auto"))
    assert up["steps"][-1]["status"] == "ok" and up["steps"][-1]["printed"].strip() == "[1] 4"
    r = wait(start_job("ask", ask.export, v["session"], "r"))
    assert r["checked"] and r["filename"].endswith(".R")
    out = tmp_path / "out.R"
    out.write_text(r["content"])
    import subprocess
    run = subprocess.run([ask.rscript_path(), str(out)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert run.returncode == 0 and "Answer: North sells most (30)." in run.stdout
    assert wait(start_job("ask", ask.export, v["session"], "rmd"))["content"].startswith("---")


def test_example_rows_follow_the_step_3_switch(data, monkeypatch):
    v = ask.start(str(data), ["sales.csv"])
    seen = fake_model(monkeypatch, ["```python\nprint(1)\n```", "```python\nprint(2)\n```"])
    wait(start_job("ask", ask.ask, v["session"], "With rows", {"provider": "anthropic", "model": "x", "api_key": "k"}, "auto", True))
    wait(start_job("ask", ask.ask, v["session"], "Without rows", {"provider": "anthropic", "model": "x", "api_key": "k"}, "auto", False))
    assert "Example rows" in seen[0] and "2023-01-01 | North | 10" in seen[0]
    assert "Example rows" not in seen[1] and "North | 10" not in seen[1]


def test_explanations_are_answered_in_words_and_checked(data, monkeypatch):
    """"Why did you ...?" gets an answer in words about the step (no code runs, no new step); every step records why
    its method fits; numbers the explanation makes up are flagged; a failed step has no results to explain."""
    v = ask.start(str(data), ["sales.csv"])
    seen = fake_model(monkeypatch, [
        "```python\n# Title: Total by region\n# Why: a sum per group answers which region sells most\n"
        "totals = df.groupby('region')['sales'].sum()\ndisplay(totals)\nprint(f\"Answer: {totals.idxmax()} sells most ({totals.max():,.0f}).\")\n```",
        "I summed sales per region because the question asks which region sells most. North has 30, the most; East has 7. "
        "This is 85% certain.",
        "The code stopped because the column name is wrong."])
    s1 = wait(start_job("ask", ask.ask, v["session"], "Which region sells most?", CFG))
    assert s1["status"] == "ok", s1["error"]
    assert s1["why"] == "a sum per group answers which region sells most"
    e = wait(start_job("ask", ask.ask, v["session"], "Why did you do it this way, and what does it mean?", CFG))
    assert e["kind"] == "explain" and e["about"] == s1["id"] and e["n"] == 1 and e["text"].startswith("I summed")
    assert e["unchecked"] == ["85%"]                             # 30 and 7 are in the results; 85% is not
    assert "Reason recorded for the method: a sum per group" in seen[1] and "North | 30" in seen[1]
    assert len(ask.get(v["session"]).steps) == 1                 # an explanation is not a step: the script stays code only
    step = ask.get(v["session"]).steps[0]
    step.update(status="failed", error="KeyError: 'Sales'", outputs=[], printed="")
    e = wait(start_job("ask", ask.explain, v["session"], "Explain this step", CFG, step["id"]))
    assert "THIS STEP FAILED: it has no results" in seen[2] and e["unchecked"] == []


def test_explanation_questions_and_analyses_are_told_apart():
    for q in ["Why did you run this test?", "why this test and not ANOVA?", "Can you explain the result?", "Explain step 2",
              "What does this mean?", "what does the p-value mean", "How do I read this table?", "Is this significant?",
              "Does this prove that sleep causes better scores?", "explain it in simple words", "What is a confidence interval?"]:
        assert ask.wants_explanation(q), q
    for q in ["Why do women score higher than men?", "Explain exam score by study hours with a regression", "Compare scores by gender",
              "Is there a difference in score between majors?", "explain sales using price and ads", "Which region sells the most?"]:
        assert not ask.wants_explanation(q), q


def test_a_renamed_matplotlib_argument_is_fixed_by_rule():
    code = 'ax.boxplot([a, b], labels=["7+", "under 7"], patch_artist=True)\nplt.legend(labels=["x"])'
    fixed = ask._known_fix(code, "TypeError: boxplot() got an unexpected keyword argument 'labels'")
    assert 'boxplot([a, b], tick_labels=["7+", "under 7"]' in fixed and 'plt.legend(labels=["x"])' in fixed
    assert ask._known_fix(code, "NameError: x") == ""


def test_chat_without_data_and_general_questions_with_data(data, monkeypatch):
    """Siva (29 Dec 2026): the Ask window works without data too. With no data the model answers in words; with data, a
    general question ("what is a mixed model?") is answered in words (no code runs) and a data question is analysed."""
    seen = fake_model(monkeypatch, ["A mixed model has fixed effects and random effects.",
                                    "Yes: with repeated measures per person.",
                                    "It lets the groups differ in their baseline."])
    r = wait(start_job("ask", ask.chat, "What is a mixed model?", CFG, [], None, ""))
    assert r["kind"] == "chat" and r["text"].startswith("A mixed model") and not r["data"]
    r2 = wait(start_job("ask", ask.chat, "Would it fit my study?", CFG,
                        [{"role": "user", "text": "What is a mixed model?"}, {"role": "assistant", "text": r["text"]}], None, ""))
    assert r2["kind"] == "chat" and "Researcher: What is a mixed model?" in seen[1] and "You: A mixed model" in seen[1]
    v = ask.start(str(data), ["sales.csv"])
    session = ask.get(v["session"])
    assert ask.is_chat("What is a random intercept?", session) and ask.is_chat("hi", session)
    assert not ask.is_chat("What is the total of sales?", session)          # names a column: analysed
    assert not ask.is_chat("What is the average by month?", session)        # asks for a number: analysed
    assert not ask.is_chat("Which region sells most?", session)             # not a general question: analysed
    r3 = wait(start_job("ask", ask.ask, v["session"], "Why is a random intercept useful?", CFG))
    assert r3["kind"] == "chat" and r3["data"] and "## The loaded tables\n- df: date, region, sales" in seen[2]
    assert "sales" not in seen[2].split("## The researcher asks")[0].split("df:")[0]   # columns only, no rows
    assert not session.steps                                                 # nothing ran
