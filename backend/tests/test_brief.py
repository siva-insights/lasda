"""4.4: the analysis plan gets the researcher's own instruction for the analysis (not the report instructions)."""
from fastapi.testclient import TestClient

import app as helper_app
from lasda_core import analysis_info


def test_preview_uses_analysis_instruction_and_charts_not_report_instructions():
    c = TestClient(helper_app.app)
    d = c.post("/analysis/preview-prompt", json={"hypotheses": "H1: a", "analysis_instructions": "Use age groups.",
                                                 "charts": "Fee by plan", "instructions": "Audience: managers"}).json()
    assert "Use age groups." in d["prompt"] and "- Fee by plan" in d["prompt"]
    assert "Audience: managers" not in d["prompt"]


def test_analysis_settings_prompt():
    s = helper_app.AnalysisSettings(llm={"provider": "ollama", "model": "x"}, profile_id="p", hypotheses="H1: a",
                                    instructions="Audience: managers", analysis_instructions="Keep region as a control.")
    prompt = s.analysis_prompt()
    assert "Keep region as a control." in prompt and "Audience: managers" not in prompt


def test_analysis_info_keeps_analysis_instructions(tmp_path):
    cfg = {"analysis_name": "T", "hypotheses": "H1: a", "instructions": "Short report.", "analysis_instructions": "Use age groups."}
    f = tmp_path / "info.docx"
    analysis_info.build(f, cfg)
    back = analysis_info.parse(f)
    assert back["analysis_instructions"] == "Use age groups." and back["instructions"] == "Short report."


# ---------- Refine: the model checks the request against the data; corrections are kept apart from the instruction

import numpy as np
import pandas as pd
import pytest

from lasda_core import engine, profiler, prompts
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig


@pytest.fixture
def churn_prof(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    rng = np.random.default_rng(1)
    n = 200
    pd.DataFrame({"tickets": rng.poisson(2, n), "churned": rng.integers(0, 2, n), "fee": rng.normal(50, 10, n),
                  "plan": rng.choice(["basic", "pro"], n)}).to_csv(tmp_path / "c.csv", index=False)
    return profiler.profile(tmp_path, ["c.csv"])


def _fake_plan(monkeypatch, reply, seen):
    def chat_json(cfg, system, user, **k):
        seen["user"] = user
        return reply, "{}"
    monkeypatch.setattr(engine, "chat_json", chat_json)


def test_refine_keeps_corrections_notes_and_charts(churn_prof, monkeypatch):
    seen = {}
    _fake_plan(monkeypatch, {
        "hypotheses": [{"id": "H1", "statement": "More tickets, more churn.", "dependent_variable": "churned",
                        "independent_variables": ["tickets"], "test": "ANOVA"}],
        "charts": [{"id": "C1", "question": "Average fee by plan, as bars", "suggested": False}],
        "instruction_notes": ["Keep plan as a control."],
        "corrections": [{"asked": "ANOVA of churn on tickets", "done": "Logistic regression", "why": "churned is yes/no"}]}, seen)
    out = engine.make_plan(Job("t"), LLMConfig("ollama", "x"), churn_prof, "H1: tickets -> churn", "python", 0.05, 1, False)
    plan = out["plan"]
    assert "## Check the researcher's requests" in seen["user"]
    assert plan["notes"] == ["Keep plan as a control."]
    assert plan["charts"][0]["enabled"] and not plan["charts"][0]["suggested"]
    asked = [c["asked"] for c in plan["corrections"]]
    assert "ANOVA of churn on tickets" in asked
    # LASDA's rule overrides ANOVA for a yes/no outcome and says so, apart from the instruction
    assert any(a.startswith("H1: ANOVA") for a in asked)
    assert plan["hypotheses"][0]["model"] != "anova"


def test_refine_from_edited_text_is_authoritative(churn_prof, monkeypatch):
    seen = {}
    _fake_plan(monkeypatch, {"hypotheses": [{"id": "H1", "statement": "s", "dependent_variable": "churned",
                                             "independent_variables": ["tickets"], "suggested": True}],
                             "descriptive": [{"id": "D1", "question": "q", "variables": ["fee"], "suggested": True}]}, seen)
    text = "H1. More tickets, more churn. Logistic regression: outcome churned; explained by tickets."
    prompt = prompts.approved_prompt(text, 0.05, "python")
    plan = engine.make_plan(Job("t"), LLMConfig("ollama", "x"), churn_prof, prompt, "python", 0.05, 1, False,
                            authoritative=True)["plan"]
    assert "is final" in seen["user"] and text in seen["user"]
    assert all(x["enabled"] and not x["suggested"] for x in plan["hypotheses"] + plan["descriptive"])


def test_approved_prompt_is_what_code_follows_and_comes_back():
    import app as helper_app
    s = helper_app.AnalysisSettings(llm={"provider": "ollama", "model": "x"}, profile_id="p", hypotheses="H1: raw words",
                                    analysis_instructions="raw extra", instruction="H1. Clean line.\nSignificance level 0.05.")
    prompt = s.analysis_prompt()
    assert "H1. Clean line." in prompt and "raw extra" not in prompt and "Summary:" in prompt
    assert prompts.approved_instruction_of(prompt) == "H1. Clean line.\nSignificance level 0.05."
    assert prompts.approved_instruction_of("an old template prompt") == ""


def test_prep_refine_keeps_corrections():
    p = engine.normalize_prep({"steps": ["Merge on customer_id"], "corrections": [
        {"asked": "merge on cust_id", "done": "merge on customer_id", "why": "cust_id is not in the files"}]})
    assert p["corrections"][0]["why"] == "cust_id is not in the files"
    assert "cust_id is not in the files" not in prompts.prep_plan_text(p)   # the code prompt never sees the corrections


def test_analysis_info_keeps_refined_instruction(tmp_path):
    f = tmp_path / "i.docx"
    analysis_info.build(f, {"analysis_name": "T", "hypotheses": "H1: a", "instruction": "H1. Clean line."})
    assert analysis_info.parse(f)["instruction"] == "H1. Clean line."


def test_rewording_is_not_a_correction_and_commentary_is_not_an_instruction():
    keep = engine._corrections([{"asked": "do anova of churnd", "done": "Logistic regression of churned", "why": "yes/no"},
                                {"asked": "use mean income", "done": "use median income", "why": "skewed"},
                                {"asked": "bar chart of avrage fee by plan", "done": "Bar chart of the average fee by plan", "why": ""}])
    assert [c["asked"] for c in keep] == ["do anova of churnd", "use mean income"]
    assert engine._notes(["Use age groups instead of age.", "The request for an ANOVA is addressed by a logistic regression.",
                          "Robustness checks are applied to H1 as requested."]) == ["Use age groups instead of age."]


def test_code_prompts_endpoint_needs_prepared_data(tmp_path):
    c = TestClient(helper_app.app)
    r = c.post("/analysis/code-prompts", json={"llm": {"provider": "ollama", "model": "x"}, "profile_id": "p",
                                               "plan": {"hypotheses": []}, "run_dir": str(tmp_path)})
    assert r.status_code == 400
