"""Fixing one error at a time: exact column names, only the failing statement, tries per error, nothing thrown away."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from lasda_core import codegen, engine, profiler, prompts, repair
from lasda_core.env_manager import rscript_path
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig

CFG = LLMConfig("ollama", "fake")
CUT = "perceptions_of_electoral_integri"          # Stata cuts names at 32 letters


@pytest.fixture
def survey(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(engine, "warm", lambda *a, **k: None)
    pd.DataFrame({CUT: range(60), "state": ["a", "b", "c"] * 20, "laws_index": range(60)}).to_csv(tmp_path / "survey.csv", index=False)
    return profiler.profile(tmp_path, ["survey.csv"])


@pytest.fixture
def model(monkeypatch):
    """A stand-in model: gives the queued replies in turn (the last one again and again) and records every prompt."""
    m = {"replies": [], "asked": []}

    def chat(cfg, system, user, **k):
        if user == "OK":
            return "OK"
        m["asked"].append((user, k.get("temperature", 0.2)))
        return "```\n" + (m["replies"].pop(0) if len(m["replies"]) > 1 else m["replies"][0]) + "\n```"
    monkeypatch.setattr(engine, "chat", chat)
    return m


def _generate(prof, steps, tries=4):
    return engine.generate_prep_code(Job("t"), CFG, CFG, prof, "python", "x", [], "", 42, prep={"steps": steps}, max_attempts=tries)


def test_names():
    names = [CUT, "electoral_laws_index", "income_2019", "household_income_b"]
    assert repair.resolve_name("perceptions_of_electoral_integrity", names) == CUT
    assert repair.resolve_name("electoral_law_index", names) == "electoral_laws_index"
    for new in ("electoral_laws_index_outlier", CUT + "_mean", "income_2020", "household_income_a", "state_mean"):
        assert repair.resolve_name(new, names) is None, new     # new variables and look-alikes stay as they are


def test_refine_corrects_names_and_says_so(survey, monkeypatch):
    monkeypatch.setattr(engine, "chat_json", lambda *a, **k: ({
        "steps": ["Convert perceptions_of_electoral_integrity to numeric"],
        "new_variables": ["state_mean: mean of perceptions_of_electoral_integrity by state"]}, "{}"))
    prep = engine.make_prep_plan(Job("t"), CFG, survey, "", "x", [], 1)["prep"]
    assert prep["steps"] == [f"Convert {CUT} to numeric"] and prep["new_variables"] == [f"state_mean: mean of {CUT} by state"]
    assert [(c["asked"], c["done"]) for c in prep["corrections"]] == [("perceptions_of_electoral_integrity", CUT)]


def test_analysis_plan_names_are_corrected(survey):
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "perceptions_of_electoral_integrity",
                                                  "independent_variables": ["laws_index"]}]})
    assert engine.plan_warnings(plan, survey) == []
    assert plan["hypotheses"][0]["dependent_variable"] == CUT and plan["corrections"][0]["done"] == CUT


def test_wrong_name_in_the_code_needs_no_model(survey, model):
    model["replies"] = ["# Summary: x.\nanalysis_data = survey.copy()\n"
                        "analysis_data['perceptions_of_electoral_integrity'] = pd.to_numeric(analysis_data['perceptions_of_electoral_integrity'])\n"
                        "analysis_data = save_analysis_data(analysis_data)"]
    gen = _generate(survey, ["Make the numbers numeric"], tries=1)
    assert not gen["failed"] and CUT in gen["code"] and len(model["asked"]) == 1      # written once, put right by LASDA


BROKEN = ("# Summary: x.\nanalysis_data = survey.copy()\nanalysis_data['one'] = analysis_data['nope_one']\n"
          "kept_line = 1\nanalysis_data['two'] = analysis_data['nope_two']\nanalysis_data = save_analysis_data(analysis_data)")


def test_only_the_failing_statement_is_sent_and_each_error_has_its_own_tries(survey, model):
    model["replies"] = [BROKEN, "analysis_data['one'] = 1", "analysis_data['two'] = 2"]
    gen = _generate(survey, ["Add one and two"], tries=1)                  # one try per error is enough for two errors
    assert not gen["failed"] and "kept_line = 1" in gen["code"] and "nope" not in gen["code"]
    first, second = (u for u, _ in model["asked"][1:])
    assert "analysis_data['one'] = analysis_data['nope_one']" in first and "KeyError: 'nope_one'" in first
    assert "nope_two" not in first and f"survey: {CUT}, state, laws_index" in first
    assert "nope_two" in second and len(first) < 2500                      # short: not the whole script


def test_same_answer_again_is_asked_for_differently_and_not_run_again(survey, model):
    same = "analysis_data['one'] = analysis_data['nope_one']"
    model["replies"] = [BROKEN, same, same, "analysis_data['one'] = 1", "analysis_data['two'] = 2"]
    gen = _generate(survey, ["Add one and two"], tries=6)
    assert not gen["failed"] and gen["attempts"] == 3                      # three runs: the repeated answers were not run
    asked = model["asked"][1:]
    assert "another way" not in asked[0][0] and "another way" in asked[1][0] and asked[1][1] > asked[0][1]


def test_failed_code_is_kept_and_fix_this_error_goes_on_from_there(survey, model):
    model["replies"] = [BROKEN, "analysis_data['one'] = 1", "analysis_data['two'] = analysis_data['still_wrong']"]
    gen = _generate(survey, ["Add one and two"], tries=1)
    assert "still_wrong" in gen["failed"] or "nope_two" in gen["failed"]
    assert "KeyError" in gen["failed"] and "In this line:" in gen["failed"]
    assert "analysis_data['one'] = 1" in gen["code"]                       # the first fix is not lost
    assert engine.resume(gen["run_dir"])["prep_gen"]["failed"] == gen["failed"]
    model["replies"], model["asked"] = ["analysis_data['two'] = 2"], []
    fixed = engine.repair_code(Job("t"), CFG, gen["run_dir"], "prep", gen["code"], max_tries=2)
    assert not fixed["failed"] and len(model["asked"]) == 1 and "kept_line = 1" in fixed["code"]
    assert engine.resume(gen["run_dir"])["prep_gen"]["failed"] == ""
    assert engine.apply_prep_code(Job("t"), gen["run_dir"], fixed["code"])["prepared_rows"] == 60


def test_step_4_keeps_failed_parts_and_fixes_their_error(survey, model):
    run_dir = engine.use_data_as_is(Job("t"), survey, "survey.csv", 42)["run_dir"]
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "statement": "s", "dependent_variable": "laws_index",
                                                  "independent_variables": ["state"], "model": "custom", "test": "mine"}]})
    model["replies"] = ["# Summary: t.\nx = 5\nrecord_result('H1', 'mine', estimate=analysis_data['nope'].mean(), p_value=0.5, n=60)"]
    gen = engine.generate_code(Job("t"), CFG, CFG, plan, "python", 0.05, 42, {}, "p", [], max_attempts=1, run_dir=run_dir)
    part = gen["sections"][0]                                              # every hypothesis failed: still kept, with its code
    assert part["status"] == "failed" and "KeyError: 'nope'" in part["problem"] and "x = 5" in part["failed_code"]
    model["replies"], model["asked"] = ["record_result('H1', 'mine', p_value=0.5, n=60)", "record_result('H1', 'mine', estimate=2.5, p_value=0.5, n=60)"], []
    out = engine.fix_section(Job("t"), CFG, run_dir, "H1", code=gen["code"], max_attempts=1)
    assert "x = 5" in out["code"] and len(model["asked"]) == 2             # it stops no more, then the missing number is asked for
    assert all(u.startswith("One statement of a Python script") for u, _ in model["asked"])
    assert "here estimate= is missing" in model["asked"][1][0]
    state = json.loads((Path(run_dir) / "analysis" / "lasda_log" / "generation.json").read_text())
    assert state["sections"][0]["status"] == "ok" and not state["failed"]


def test_preprocessing_prompt_does_not_offer_what_lasda_rejects(survey):
    p = engine.prep_code_prompt(CFG, CFG, survey, "python", {"steps": ["x"]}, 42)["prompt"]
    rules = p[p.index("## Rules"):]
    assert "record_result" not in rules and "save_table" in rules and "save_analysis_data" in rules


@pytest.mark.skipif(not rscript_path(), reason="R is not installed")
def test_r_failing_statement(tmp_path):
    body = "a <- 1\nb <- data.frame(\n  x = 1:3\n)\nd <- mean(\n  b$x + nope\n)\ne <- 2\n"
    (tmp_path / "analysis.R").write_text(body)
    ok, log = codegen.run_script(Job("t"), "r", tmp_path / "analysis.R", rscript_path(), 60)
    assert not ok and repair.missing_name(log) == "nope"
    assert repair.failing_block("r", body, log, 0, "analysis.R") == (4, 7)
    assert "not found" in repair.error_line(log)


def test_no_tries_wasted_when_the_data_is_missing(survey, model):
    run_dir = Path(engine.use_data_as_is(Job("t"), survey, "survey.csv", 42)["run_dir"])
    (run_dir / "analysis" / "lasda_log").mkdir(parents=True)
    (run_dir / "analysis" / "lasda_log" / "generation.json").write_text('{"language": "python"}')
    (run_dir / "data_preparation" / "output" / "analysis_data.csv").unlink()
    for fix in (lambda: engine.fix_section(Job("t"), CFG, run_dir, "H1"), lambda: engine.repair_code(Job("t"), CFG, run_dir, "analysis", "x = 1")):
        with pytest.raises(RuntimeError, match="preprocessed data is missing"):
            fix()
    assert repair.outside("python", 'File "/x/analysis.py", line 5, in <module>', 9, "analysis.py") and not model["asked"]
    assert "electoral_laws_index" in repair.name_hint("laws_score", [("d", ["laws_discriminated", "electoral_laws_index", "state"])])


def test_splice_trims_repeated_lines():
    body = "# Summary: s.\na = 1\nb = bad\nc = 3\n"
    assert repair.splice(body, (2, 3), "a = 1\nb = 2\nc = 3") == "# Summary: s.\na = 1\nb = 2\nc = 3\n"
    assert repair.splice(body, (2, 3), "# Summary: s.\nnew = 1") == "# Summary: s.\nnew = 1\n"
    assert prompts.statement_repair_prompt("python", [], "", "b = bad", "NameError")


def test_one_window_per_model_and_stop_works_while_waiting(monkeypatch):
    import threading
    import time
    from lasda_core import llm
    from lasda_core.jobs import StopRequested
    monkeypatch.setattr(llm, "memory_gb", lambda: 18)
    monkeypatch.setattr(llm, "_WINDOW", {})
    assert llm.window("m", "OK") == llm.window("m", "word " * 1750) == 16384      # the warm-up loads the window the code prompt needs
    assert llm.window("m", "word " * 9000) == 32768 == llm.window("m", "OK")       # it may grow once, it never shrinks
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: time.sleep(5))       # Ollama does not answer
    job, t = Job("t"), time.time()
    threading.Timer(0.3, lambda: setattr(job, "stop_flag", True)).start()
    with pytest.raises(StopRequested):
        llm.chat(CFG, "s", "u", job=job)
    assert time.time() - t < 3


def test_an_error_inside_a_header_helper_is_the_calling_line():
    """save_table (defined in LASDA's header, line 41) fails on the model's line 174: that line is the one to repair."""
    log = ('Traceback (most recent call last):\n  File "/x/work/H1/analysis.py", line 174, in <module>\n    save_table(m.summary(), "h1_model")\n'
           '  File "/x/work/H1/analysis.py", line 41, in save_table\n    pd.DataFrame(table).to_csv(OUT / "tables" / f"{name}.csv")\n'
           '  File "/lib/pandas/core/frame.py", line 635, in __init__\nValueError: DataFrame constructor not properly called!')
    body = "m = fit()\nsave_table(m.summary(), 'h1_model')\n"
    assert not repair.outside("python", log, 172, "analysis.py")
    assert repair.failing_block("python", body, log, 172, "analysis.py") == (1, 2)
    assert repair.outside("python", log.replace("line 174", "line 30"), 172, "analysis.py")   # really in the header: no repair helps
    syntax = '  File "/x/analysis.py", line 175\n    x = (\nSyntaxError: unexpected EOF'
    assert repair.failing_block("python", "a = 1\nb = 2\nc = 3\n", syntax, 172, "analysis.py") == (2, 3)
