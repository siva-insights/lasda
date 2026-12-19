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
