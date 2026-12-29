import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LASDA_HOME", tempfile.mkdtemp(prefix="lasda_test_home_"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from lasda_core import codegen, engine, env_manager, profiler  # noqa: E402
from lasda_core.names import clean_names, dataset_name  # noqa: E402
from lasda_core.report import unverified_numbers  # noqa: E402


def test_clean_names():
    got = clean_names(["Respondent ID", "Age (years)", "Annual Income ($k)", "if", "2nd wave", "", "Age (Years)",
                       "Unnamed: 7", "x" * 40])
    assert got[:3] == ["respondent_id", "age_years", "annual_income_k"]
    assert got[3] == "if_var"          # reserved in R, Python and Stata
    assert got[4] == "v_2nd_wave"      # cannot start with a digit
    assert got[5] == "var6"
    assert got[6] == "age_years_2"     # duplicates get a suffix
    assert got[7] == "var8"
    assert len(got[8]) <= 32
    assert len(set(got)) == len(got)


def test_dataset_name():
    taken = set()
    assert dataset_name("Customer Survey 2024.csv", taken) == "customer_survey_2024"
    assert dataset_name("customer-survey-2024.xlsx", taken) == "customer_survey_2024_2"
    assert dataset_name("2024.csv", taken) == "d_2024"


def _plan(direction="positive"):
    return engine.normalize_plan({"hypotheses": [{"id": "H1", "statement": "x raises y", "dependent_variable": "y",
                                                  "independent_variables": "x, z", "controls": "z, w", "test": "OLS",
                                                  "expected_direction": direction,
                                                  "assumption_checks": "['Normality', 'Linearity']"}]})


def test_normalize_plan():
    p = _plan()
    h = p["hypotheses"][0]
    assert h["independent_variables"] == ["x", "z"]
    assert h["controls"] == ["w"]   # z is already a predictor
    assert h["assumption_checks"] == "Normality; Linearity"


@pytest.mark.parametrize("direction,est,p,want", [
    ("positive", 0.3, 0.01, "Supported"),
    ("positive", -0.3, 0.01, "Not supported (significant, opposite direction)"),
    ("negative", -0.3, 0.01, "Supported"),
    ("difference", -0.3, 0.01, "Supported"),
    ("positive", 0.3, 0.2, "Not supported"),
    ("none", 0.3, 0.01, "Significant"),
    ("none", 0.3, 0.3, "Not significant"),
    ("positive", 0.3, None, "Inconclusive (no p-value)"),
])
def test_decide(direction, est, p, want):
    rows = [{"hypothesis_id": "H1", "test": "OLS", "estimate": est, "p_value": p}]
    assert engine.decide(_plan(direction), rows, 0.05)[0]["decision"] == want


def test_decide_failed_hypothesis():
    assert engine.decide(_plan(), [], 0.05, {"H1": "error"})[0]["decision"].startswith("Not analysed")


def test_unverified_numbers():
    allowed = {0.027101701, 385.0, 0.000123, 1523.0}
    text = "The estimate was 0.027 (n = 385, 1,523 rows), p < 0.001, in 2024, across 3 groups; the mean was 4.45."
    assert unverified_numbers(text, allowed | {0.001}) == ["4.45"]
    assert unverified_numbers("Counts were 119, 189 and 211.", {119.0, 189.0, 211.0}) == []
    assert unverified_numbers("p = 5.61e-67 and p = 3.2e-5", {5.6089e-67}) == ["3.2e-5"]


def test_plan_warnings_fix_case_and_flag_unknown():
    prof = {"datasets": [{"columns": [{"name": "y"}, {"name": "x"}]}]}
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "Y",
                                                  "independent_variables": ["x", "ghost"]}]})
    warnings = engine.plan_warnings(plan, prof)
    assert plan["hypotheses"][0]["dependent_variable"] == "y"
    assert len(warnings) == 1 and "ghost" in warnings[0]


def test_forbidden_and_swallowed():
    assert codegen.forbidden_calls("python", "import subprocess\nsubprocess.run(['ls'])")
    assert codegen.forbidden_calls("r", 'system("rm -rf x")')
    assert codegen.forbidden_calls("stata", "shell rm x")
    assert not codegen.forbidden_calls("python", "m = smf.ols('y ~ x', data=d).fit()")
    assert codegen.swallowed_errors("python", "try:\n    x = 1\nexcept Exception:\n    pass")
    assert codegen.swallowed_errors("r", "tryCatch(f(), error = function(e) NULL)")
    assert not codegen.swallowed_errors("python", "x = 1")


def test_excel_letters():
    assert codegen._excel_letters(28)[-3:] == ["Z", "AA", "AB"]


@pytest.fixture()
def data_folder(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pd.DataFrame({"Respondent ID": range(1, 41), "Annual Income ($k)": [float(i % 9 + 30) for i in range(40)],
                  "Satisfaction Score": [i % 7 + 1 for i in range(40)],
                  "Gender": ["F", "M"] * 20}).to_csv(tmp_path / "My Survey.csv", index=False)
    # The tests use the current interpreter (which has pandas) as LASDA's analysis Python
    monkeypatch.setattr(env_manager, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    return tmp_path


def test_scan_and_profile(data_folder):
    scan = profiler.scan_folder(str(data_folder))
    assert [f["file"] for f in scan["files"]] == ["My Survey.csv"]
    prof = profiler.profile(str(data_folder), ["My Survey.csv"])
    d = prof["datasets"][0]
    assert d["dataset"] == "my_survey" and d["rows"] == 40
    assert [c["name"] for c in d["columns"]] == ["respondent_id", "annual_income_k", "satisfaction_score", "gender"]
    text = profiler.profile_for_prompt(prof, include_samples=True)
    assert "`annual_income_k`" in text and 'original name "Annual Income ($k)"' in text


def _run(job_lang, prof, body, tool, tmp_path):
    rep = tmp_path / "rep"
    rep.mkdir()
    codegen.install_library(rep, job_lang)
    script = rep / f"analysis.{codegen.EXT[job_lang]}"
    script.write_text(codegen.header(job_lang, prof, "test model", 42, 0.05) + body, encoding="utf-8")

    class Job:
        procs = set()
        stop_flag = False
        def check_stop(self): pass
        def say(self, line): pass
    ok, log = codegen.run_script(Job(), job_lang, script, tool, 120)
    return ok, log, rep


def test_python_header_runs(data_folder, tmp_path):
    prof = profiler.profile(str(data_folder), ["My Survey.csv"])
    body = ('save_table(describe_vars(my_survey, ["annual_income_k", "gender"]), "descriptives")\n'
            'import statsmodels.formula.api as smf\n'
            'm = smf.ols("satisfaction_score ~ annual_income_k", data=my_survey).fit()\n'
            'record_result("H1", "OLS", estimate=m.params["annual_income_k"], p_value=m.pvalues["annual_income_k"], n=m.nobs)\n')
    pytest.importorskip("statsmodels")
    ok, log, rep = _run("python", prof, body, sys.executable, tmp_path)
    assert ok, log
    res = codegen.read_results(rep)
    assert res[0]["hypothesis_id"] == "H1" and res[0]["n"] == 40.0
    assert (rep / "output" / "tables" / "descriptives.csv").exists()


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_r_header_runs(data_folder, tmp_path):
    prof = profiler.profile(str(data_folder), ["My Survey.csv"])
    body = ('save_table(describe_vars(my_survey, c("annual_income_k", "gender")), "descriptives")\n'
            'm <- lm(satisfaction_score ~ annual_income_k, data = my_survey); s <- summary(m)$coefficients\n'
            'record_result("H1", "OLS", estimate = s["annual_income_k", 1], p_value = s["annual_income_k", 4], n = nobs(m))\n')
    ok, log, rep = _run("r", prof, body, env_manager.rscript_path(), tmp_path)
    assert ok, log
    res = codegen.read_results(rep)
    assert res[0]["hypothesis_id"] == "H1" and res[0]["n"] == 40.0


def test_stata_header_text(data_folder):
    prof = profiler.profile(str(data_folder), ["My Survey.csv"])
    h = codegen.header("stata", prof, "m", 42, 0.05)
    assert 'import delimited using "$DATA_DIR/My Survey.csv"' in h
    assert "rename (v1 v2 v3 v4) (respondent_id annual_income_k satisfaction_score gender)" in h
    assert "program define lasda_result" in h


def test_api_health_and_origin():
    from fastapi.testclient import TestClient
    import app as helper_app
    c = TestClient(helper_app.app)
    assert c.get("/health").json()["helper_running"] is True
    assert c.get("/ollama/models", headers={"origin": "https://evil.example"}).status_code == 403
    assert c.post("/open", json={"path": "/etc/passwd"}).status_code == 400   # only this session's outputs


def test_autofix_python_indentation():
    body = ("import math\nfig = 1\nfor i in range(2):\n    x = i\nplt_like = [1,\n              2]\n"
            "y = 2\n print(y)\n z = 3\n")
    fixed, did = codegen.autofix_python(body)
    assert did and "\nprint(y)\nz = 3" in fixed and "              2]" in fixed
    good = "x = 1\n"
    assert codegen.autofix_python(good) == (good, False)
    bad_syntax = "x = (\n"
    assert codegen.autofix_python(bad_syntax) == (bad_syntax, False)


def test_report_quotes_brief_verbatim(tmp_path):
    from docx import Document
    from lasda_core.report import build_report
    hyp = "H1: Income ↑ → satisfaction ↑ (β > 0)\n\n  H2: Women & men differ in \"loyalty\";  two  spaces kept\t+tab"
    ins = "Audience: managers.\nUse robust SEs — HC3.\n"
    plan = _plan()
    meta = {"model": "m", "language": "Python", "attempts": 1, "alpha": 0.05, "seed": 42, "versions": "",
            "lasda_version": "0", "date": "d", "folder": "f", "script": "analysis.py", "local": True,
            "include_samples": False, "brief": {"hypotheses": hyp, "instructions": ins, "approved_at": "2026-12-18T05:01:00.000Z"}}
    decisions = engine.decide(plan, [{"hypothesis_id": "H1", "estimate": 0.3, "p_value": 0.01}], 0.05)
    out = tmp_path / "r.docx"
    build_report(out, plan, {"datasets": []}, decisions, [], [], {}, meta, set())
    texts = [p.text for p in Document(out).paragraphs]
    assert hyp in texts and ins in texts
    assert any("approved the analysis plan on 2026-12-18 05:01 UTC" in t for t in texts)
    assert any(t.startswith("Appendix A: Analysis plan approved") for t in texts)


def test_analysis_info_round_trip(tmp_path):
    from lasda_core import analysis_info
    cfg = {"analysis_name": "Customer Loyalty 2026!", "mode": "cloud", "provider": "anthropic", "model": "claude-opus-5-5",
           "language": "r", "stata_path": "", "folder": "/data/study", "files": ["a.csv", "b c.xlsx"],
           "include_samples": False, "alpha": 0.01, "seed": 7, "max_attempts": 5,
           "hypotheses": "H1: x ↑ y\n\n  H2: \"quoted\"", "instructions": "Line one.\nLine two — dash.",
           "plan": _plan(), "approved_at": "2026-12-18T05:01:00.000Z", "api_key": "sk-secret"}
    path = tmp_path / "info.docx"
    analysis_info.build(path, cfg)
    got = analysis_info.parse(path)
    for k in ("analysis_name", "provider", "model", "language", "folder", "files", "include_samples", "alpha", "seed",
              "max_attempts", "hypotheses", "instructions", "approved_at"):
        assert got[k] == cfg[k], k
    assert got["mode"] == "cloud"
    h = got["plan"]["hypotheses"][0]
    assert h["id"] == "H1" and h["independent_variables"] == ["x", "z"] and h["expected_direction"] == "positive"
    from docx import Document
    assert "sk-secret" not in "\n".join(p.text for p in Document(path).paragraphs)
    names = analysis_info.file_names("Customer Loyalty 2026!")
    assert names["report"].startswith("LASDA_Customer_Loyalty_2026_Analysis_") and names["report"].endswith(".docx")


def test_config_keeps_everything_entered_and_nothing_else(tmp_path):
    from docx import Document
    from lasda_core import analysis_info, engine
    few = tmp_path / "few.docx"
    analysis_info.build(few, {"analysis_name": "Early", "hypotheses": "", "folder": "/d", "files": ["a.csv"]})
    heads = [p.text for p in Document(few).paragraphs if p.style.name.startswith("Heading")]
    assert heads == ["Analysis", "LLM setup", "Data", "Settings"] and analysis_info.parse(few)["files"] == ["a.csv"]

    plan = engine.normalize_plan({**_plan(), "notes": ["Use age groups."], "explore": [
        {"id": "E1", "question": "What goes together?", "variables": ["x", "y"], "suggested": True, "data": "customers"}]})
    plan["hypotheses"][0].update(moderator="plan", cluster_variable="school", data="customers_merged")
    prompt = "You write one section.\n\n```\nimport pandas as pd\n    indented = 1\n```\n\n## Rules\n- a: b"
    cfg = {"analysis_name": "All", "hypotheses": "H1: a", "data_ready": "prep", "code_think": False, "writer_think": "high",
           "prep_instructions": "Merge them.", "prep_instruction": "Combine the files: a with b.\nStandard cleaning: types.",
           "prep_corrections": [{"asked": "mode", "done": "median", "why": "a number"}],
           "analysis_instructions": "Bar chart.", "instruction": "H1. Clean line.\nAlso: more.", "corrections": [{"asked": "ANOVA", "done": "logit", "why": ""}],
           "edited_prompts": {"prepare": {"system": "S0", "prompt": prompt}, "H1_robust": {"system": "S1", "prompt": "P1"}},
           "instructions": "For managers.", "report_template": {"file": "t.docx", "title": "T", "sections": [
               {"heading": "Methods: how", "level": 2, "guidance": "Say how."}, {"heading": "End", "level": 1, "guidance": ""}]},
           "dash_instruction": "Sales by region", "dash_plan": {"title": "D", "description": "d", "data": "customers", "filters": ["region"],
               "kpis": [{"label": "Mean spend", "agg": "mean", "column": "spend"}, {"label": "Rows", "agg": "count", "column": ""}],
               "charts": [{"title": "C", "type": "bar", "x": "region", "y": "spend", "color": "", "agg": "sum", "description": ""}]},
           "plan": plan}
    full = tmp_path / "full.docx"
    analysis_info.build(full, cfg)
    got = analysis_info.parse(full)
    for k in cfg:
        if k != "plan":
            assert got[k] == cfg[k], k
    back = engine.normalize_plan(got["plan"])
    h, e = back["hypotheses"][0], back["explore"][0]
    assert (h["moderator"], h["cluster_variable"], h["data"]) == ("plan", "school", "customers_merged")
    assert e["suggested"] and not e["enabled"] and e["data"] == "customers" and back["notes"] == ["Use age groups."]


def test_fill_template():
    from lasda_core import prompts
    filled = prompts.fill_template(None, "H1: x raises y", "Audience: managers.", ["robust_se"], 0.01, "r")
    assert "H1: x raises y" in filled and "Audience: managers." in filled and "0.01" in filled and "(R)" in filled
    assert "Robust (HC3) standard errors" in filled and "{{" not in filled
    custom = prompts.fill_template("Test: {{HYPOTHESES}} | {{UNKNOWN}}", "", "", [], 0.05, "python")
    assert custom.startswith("Test: (No hypotheses given") and "{{UNKNOWN}}" in custom


def test_robustness_and_holm():
    plan = engine.normalize_plan({"hypotheses": [
        {"id": "H1", "statement": "a", "dependent_variable": "y", "expected_direction": "positive"},
        {"id": "H2", "statement": "b", "dependent_variable": "y", "expected_direction": "positive"}]})
    rows = [{"hypothesis_id": "H1", "test": "OLS", "estimate": 0.3, "p_value": 0.01},
            {"hypothesis_id": "H1", "test": "Robustness: HC3", "estimate": 0.29, "p_value": 0.02},
            {"hypothesis_id": "H1", "test": "Robustness: no controls", "estimate": -0.1, "p_value": 0.03},
            {"hypothesis_id": "H1", "test": "Robustness: outliers", "estimate": 0.2, "p_value": 0.2},
            {"hypothesis_id": "H2", "test": "OLS", "estimate": 0.5, "p_value": 0.04}]
    d1, d2 = engine.decide(plan, rows, 0.05, holm=True)
    assert d1["decision"] == "Supported" and d1["estimate"] == 0.3          # robustness rows never become the main test
    assert [c["agrees"] for c in d1["robustness"]] == [True, False, False]  # sign flip, and significance lost
    assert (d1["robust_holds"], d1["robust_total"]) == (1, 3)
    assert abs(d1["holm_p"] - 0.02) < 1e-12 and abs(d2["holm_p"] - 0.04) < 1e-12   # Holm: 2*0.01, max(0.02, 1*0.04)
    assert d2["holm_decision"] == "Supported"


def test_unverified_numbers_ignore_infinite_values():
    assert unverified_numbers("The estimate was 0.27.", {float("inf"), float("nan"), 0.27}) == []



def test_model_rules():
    from lasda_core import selection
    prof = {"datasets": [{"rows": 400, "columns": [
        {"name": "spend", "kind": "numeric", "n_unique": 380, "mean": 50, "sd": 10, "min": 10, "max": 90, "integer": False},
        {"name": "satisfaction", "kind": "integer (few values)", "n_unique": 7, "mean": 4, "sd": 1, "min": 1, "max": 7, "integer": True},
        {"name": "rating3", "kind": "integer (few values)", "n_unique": 3, "mean": 2, "sd": 1, "min": 1, "max": 3, "integer": True},
        {"name": "gender", "kind": "categorical", "n_unique": 2},
        {"name": "region", "kind": "categorical", "n_unique": 4},
        {"name": "bought", "kind": "binary", "n_unique": 2, "mean": 0.3, "sd": 0.4, "min": 0, "max": 1, "integer": True},
        {"name": "visits", "kind": "numeric", "n_unique": 25, "mean": 3, "sd": 4, "min": 0, "max": 30, "integer": True},
        {"name": "school_id", "kind": "numeric", "n_unique": 20, "mean": 10, "sd": 5, "min": 1, "max": 20, "integer": True},
        {"name": "trust", "kind": "numeric", "n_unique": 300, "mean": 3, "sd": 1, "min": 1, "max": 5, "integer": False}]}]}
    facts = selection.variable_facts(prof)
    assert facts["school_id"]["type"] == "repeated_id" and facts["visits"]["type"] == "count" and facts["visits"]["overdispersed"]

    def pick(**h):
        base = {"dependent_variable": "", "independent_variables": [], "controls": []}
        return selection.choose({**base, **h}, facts)["model"]
    assert pick(dependent_variable="spend", independent_variables=["gender"]) == "ttest"
    assert pick(dependent_variable="spend", independent_variables=["region"]) == "anova"
    assert pick(dependent_variable="spend", independent_variables=["trust"], controls=["gender"]) == "ols"
    assert pick(dependent_variable="spend", independent_variables=["trust"], moderator="gender") == "process"   # PROCESS model 1
    assert pick(dependent_variable="visits", independent_variables=["trust"], moderator="gender") == "negbin"   # a count keeps its model
    assert pick(dependent_variable="satisfaction", independent_variables=["trust"]) == "ols"      # 7-point scale
    assert pick(dependent_variable="rating3", independent_variables=["trust"]) == "ordinal"       # 3-point scale
    assert pick(dependent_variable="bought", independent_variables=["trust"]) == "logit"
    assert pick(dependent_variable="bought", independent_variables=["gender"]) == "chisq"
    assert pick(dependent_variable="visits", independent_variables=["trust"]) == "negbin"
    assert pick(dependent_variable="spend", independent_variables=["trust"], cluster_variable="school_id") == "mixed"
    assert pick(dependent_variable="spend", independent_variables=["trust"], mediator="satisfaction") == "process"   # PROCESS model 4
    assert pick(dependent_variable="ghost", independent_variables=["trust"]) == "custom"
    plan = {"hypotheses": [{"id": "H1", "dependent_variable": "bought", "independent_variables": ["trust"], "controls": [],
                            "test": "OLS regression", "rationale": "simple"}]}
    selection.apply(plan, prof)
    h = plan["hypotheses"][0]
    assert h["model"] == "logit" and "OLS regression" in h["model_flag"] and h["llm_test"] == "OLS regression"



def test_loop_detection():
    from lasda_core.llm import looping
    assert looping("Some text. " + "The results show a clear effect. " * 5)
    assert looping('{"executive_summary": "ok"' + " " * 400)
    assert not looping("A normal paragraph that explains the regression result and its confidence interval clearly. " * 1
                       + "Then a different sentence about the robustness checks follows here.")
    assert not looping("x = 1\ny = 2\nz = 3\n")



def test_allowed_numbers_read_text_cells():
    vals = engine._allowed_numbers([], [{"name": "d1_table1", "rows": [["variable", "overall"], ["spend", "469.17 (60.20); 470.00 [420.68, 522.87]"]]}],
                                   {"datasets": []}, 0.05, 42)
    assert {469.17, 420.68, 522.87} <= vals


def test_predictive_plan_rules():
    prof = {"datasets": [{"columns": [{"name": n} for n in ("churned", "tenure", "tickets", "churned_flag", "customer_id")]}]}
    raw = {"hypotheses": [{"id": "H1", "statement": "s", "dependent_variable": "churned", "independent_variables": ["tickets"]}],
           "explore": [{"id": "E1", "question": "The pattern to look for, in plain words", "kind": "drivers", "outcome": "churned",
                        "variables": ["tenure"]}],
           "predictive": [{"id": "P1", "question": "What to predict for new cases, in plain words", "outcome": "churned",
                           "predictors": ["tenure", "tickets", "churned_flag", "churned"]}]}
    plan = engine._ensure_insights(engine.normalize_plan(raw), prof, ["diagnostic", "predictive"])
    e1, p1 = plan["explore"][0], plan["predictive"][0]
    assert e1["suggested"] and not e1["enabled"]                 # explore was not asked for: only a suggestion
    assert p1["enabled"] and not p1["suggested"]
    assert p1["question"] == "How well can churned be predicted for new cases?"   # copied placeholder replaced
    assert e1["question"] == "What drives churned?"
    w = engine.plan_warnings(plan, prof)
    assert "churned" not in p1["variables"]                      # the outcome itself is never a predictor
    assert any("churned_flag" in x and "leakage" in x for x in w)


def test_predictive_default_item():
    prof = {"datasets": [{"columns": [{"name": n} for n in ("spend", "age", "visits", "customer_id")]}]}
    raw = {"hypotheses": [{"id": "H1", "statement": "s", "dependent_variable": "spend", "independent_variables": ["age"]}]}
    plan = engine._ensure_insights(engine.normalize_plan(raw), prof, ["diagnostic", "predictive"])
    p = plan["predictive"][0]
    assert p["outcome"] == "spend" and set(p["variables"]) == {"age", "visits"}   # IDs left out
    assert "lasda_predict(\"P1\", analysis_data, 'spend', ['age', 'visits'], time_var=None)" in engine._item_body("predictive", p, "python")


def test_spss_syntax():
    from lasda_core import spss
    prof = {"datasets": [{"columns": [
        {"name": "spend", "kind": "numeric"}, {"name": "sat", "kind": "numeric"}, {"name": "visits", "kind": "numeric"},
        {"name": "gender", "kind": "categorical", "top_values": {"Female": 60, "Male": 40}},
        {"name": "region", "kind": "categorical", "top_values": {"north": 30, "south": 30}},
        {"name": "store", "kind": "categorical"}]}]}
    hyp = lambda i, m, y, x, **k: {"id": i, "statement": "s", "model": m, "dependent_variable": y,  # noqa: E731
                                   "independent_variables": x, "controls": k.get("c", []), **k}
    plan = {"descriptive": [{"id": "D1", "question": "q", "variables": ["spend", "gender"], "group_by": "region"}],
            "hypotheses": [hyp("H1", "ols", "spend", ["sat"], c=["gender"], moderator="region"),
                           hyp("H2", "ttest", "spend", ["gender"]), hyp("H3", "poisson", "visits", ["sat"]),
                           hyp("H4", "mixed", "spend", ["sat"], cluster_variable="store"),
                           hyp("H5", "mediation", "spend", ["gender"], mediator="sat"),
                           hyp("H6", "logit", "gender", ["spend"], enabled=False)],
            "predictive": [{"id": "P1", "outcome": "spend", "variables": ["sat"]}]}
    sps = spss.syntax(plan, prof)
    assert "GET DATA /TYPE=TXT" in sps and "    gender A255" in sps and "    spend F12.4" in sps
    assert "UNIANOVA spend BY gender region WITH sat" in sps and "/DESIGN=sat gender region sat*region." in sps
    assert "T-TEST GROUPS=gender('Female' 'Male')" in sps
    assert "DISTRIBUTION=POISSON LINK=LOG" in sps
    assert "/RANDOM=INTERCEPT | SUBJECT(store)" in sps
    assert "PROCESS y=spend /x=gender /m=sat" in sps
    assert "LOGISTIC REGRESSION" not in sps                          # H6 is not included
    assert "MEANS TABLES=spend BY region" in sps
    assert "P1: exploratory, predictive and prescriptive" in sps


def test_forecast_item():
    raw = {"hypotheses": [], "predictive": [{"id": "P1", "kind": "forecast", "outcome": "sales", "time_var": "date",
                                             "horizon": "6", "agg": "sum", "predictors": ["x"]}]}
    p = engine.normalize_plan(raw)["predictive"][0]
    assert p["kind"] == "forecast" and p["horizon"] == 6 and p["variables"] == []
    assert "lasda_forecast(\"P1\", analysis_data, 'sales', 'date', horizon=6, agg='sum')" in engine._item_body("predictive", p, "python")
    assert 'lasda_forecast("P1", analysis_data, "sales", "date", horizon = 6, agg = "sum")' in engine._item_body("predictive", p, "r")
    p.pop("time_var")
    assert any("date or time variable" in w for w in engine.plan_warnings({"hypotheses": [], "predictive": [{**p, "time_var": ""}]},
                                                                          {"datasets": [{"columns": [{"name": "sales"}]}]}))


def test_collapsed_variable_flagged():
    raw = {"datasets": [{"columns": [{"name": "churned", "n_unique": 2}, {"name": "age", "n_unique": 40}]}]}
    prepared = {"datasets": [{"columns": [{"name": "churned", "n_unique": 1}, {"name": "age", "n_unique": 40}]}]}
    flags = engine._collapsed_flags(raw, prepared)
    assert len(flags) == 1 and flags[0].startswith("churned: had 2 different values")
    assert engine.normalize_plan({"predictive": [{"kind": "forecast", "horizon": ""}]})["predictive"][0]["horizon"] is None


def test_plan_text_from_objects():
    plan = engine.normalize_plan({"descriptives": [{"id": "D1", "question": "Overview", "variables": ["a", "b"], "why": ""}]})
    assert plan["descriptives"] == "1. Overview (a, b)"


def test_no_kind_of_insight_chosen():
    """2.3 starts empty: hypotheses the researcher wrote are tested and so is what their words ask for; a model that marks its
    own ideas as asked for does not get them in."""
    from lasda_core import engine, prompts
    prof = {"datasets": [{"columns": [{"name": "spend"}, {"name": "visits"}, {"name": "region"}]}]}
    d = lambda i, q, v, **k: {"id": i, "question": q, "variables": v, "suggested": False, **k}   # noqa: E731
    raw = {"hypotheses": [{"id": "H1", "statement": "More visits, more spend.", "dependent_variable": "spend", "independent_variables": ["visits"]}],
           "descriptive": [d("D1", "How does spend differ by region?", ["spend"], group_by="region"), d("D2", "Overview of visits", ["visits"])],
           "explore": [d("E1", "Which variables go together?", ["spend", "visits"], kind="associations")],
           "charts": [d("C1", "Bar chart of average spend by region", ["spend", "region"])]}
    runs = lambda words, insights=(), own=True: [x["id"] for p in [engine.normalize_plan(raw)] if engine._ensure_insights(p, prof, list(insights), own, words) or True   # noqa: E731
                                                 for x in p["hypotheses"] + engine.plan_items(p) if x["enabled"]]
    h1 = "H1: Customers with more visits have higher spend."
    assert runs(h1 + "\ndo anova of spnd on vists. bar chart of spend by region") == ["H1", "C1"]      # the real case: the extra ideas are suggestions
    assert runs(h1 + "\nQ1: How does spending differ by region?") == ["H1", "D1", "C1"]
    assert runs(h1, ["explore"]) == ["H1", "E1", "C1"]
    assert runs("", ["descriptive"], own=False) == ["D1", "D2", "C1"]                                  # the model's own hypothesis: suggested
    text = prompts.plan_prompt("d", "p", "python", 0.05, [])
    assert "(none chosen)" in text and "- Diagnostic" not in text


def test_thinking_setting(monkeypatch):
    from lasda_core import llm
    sent = []

    class R:
        status_code = 200
        def __init__(self, data): self.data = data
        def json(self): return self.data
        def iter_lines(self): return [b'{"message": {"thinking": "hm"}}', b'{"message": {"content": "OK"}, "done": true}']
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def post(url, json=None, **k):
        if url.endswith("/api/show"):
            return R({"capabilities": ["completion", "thinking"], "thinking": {"values": ["low", "medium", "high"], "default": "medium"}}
                     if json["model"] == "levels" else {"capabilities": ["thinking"]} if json["model"] == "onoff" else {"capabilities": ["completion"]})
        sent.append(json.get("think", "not sent"))
        return R({})
    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm, "_THINKING", {})
    assert llm.thinking("ollama", "levels") == {"values": ["low", "medium", "high"], "default": "medium"}
    assert llm.thinking("ollama", "onoff")["values"] == [False, True] and llm.thinking("ollama", "plain")["values"] == []
    assert llm.thinking("anthropic", "claude-opus-5-5")["default"] == "high" and llm.thinking("openai", "x")["values"] == []
    ask = lambda model, think, **k: llm.chat(llm.LLMConfig("ollama", model, think=think), "s", "u", **k)   # noqa: E731
    assert ask("onoff", False) == "OK"
    ask("levels", "high"); ask("plain", True); ask("onoff", None); ask("onoff", True, quick=True); ask("levels", True)
    assert sent == [False, "high", "not sent", "not sent", False, "not sent"]      # only what the model offers is ever sent


def test_cleaning_that_blanks_good_values_or_keeps_missing_codes_is_flagged(tmp_path, monkeypatch):
    """Siva's check (29 Dec 2026): gender recoded from F/M/NB only blanked most rows, other region spellings became blank,
    and -99 / 99 stayed in. LASDA shows every value of a category to the model and flags what still went wrong."""
    import numpy as np
    import pandas as pd
    from lasda_core import repair
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    rng = np.random.default_rng(1)
    n = 420
    raw = pd.DataFrame({"gender": rng.choice(["F", "M", "NB", "Female", "female", "Male", "male ", "Non-binary"], n),
                        "region": rng.choice(["North", "north", "N.", "South", "East", "West", "west"], n),
                        "age": rng.integers(18, 70, n), "satisfaction": rng.integers(1, 6, n)})
    raw.loc[:11, "age"], raw.loc[20:28, "satisfaction"] = -99, 99
    (tmp_path / "raw").mkdir()
    raw.to_csv(tmp_path / "raw" / "customers.csv", index=False)
    prof = profiler.profile(tmp_path / "raw", ["customers.csv"])
    text = profiler.profile_for_prompt(prof, include_samples=False)
    assert "Non-binary" in text and "male " in text and "values: " in text          # every value of a category, not 5
    model = ("df['gender'] = df['gender'].map({'F': 'Female', 'M': 'Male', 'NB': 'Non-binary'})\n"
             "df['region'] = df['region'].map({'North': 'North', 'South': 'South', 'East': 'East', 'West': 'West'})\n"
             "df['age'].replace(-99, np.nan, inplace=True)\n")
    fixed, n_fixed = repair.fix_inplace(model)
    assert n_fixed == 1 and "df['age'] = df['age'].replace(-99, np.nan)\n" in fixed
    df = raw.copy()
    exec(fixed, {"df": df, "np": np})
    assert (df["age"] == -99).sum() == 0                                             # pandas 3: the rewritten line works
    (tmp_path / "out").mkdir()
    df.to_csv(tmp_path / "out" / "analysis_data.csv", index=False)
    prepared = profiler.profile(tmp_path / "out", ["analysis_data.csv"])
    flags = engine._blanked_flags(prof, prepared) + engine._codes_left(prepared)
    names = [f.split(":")[0] for f in flags]
    assert names == ["gender", "region", "satisfaction"], flags                       # age: the -99 codes explain its blanks
    assert "female (" in flags[0] and "Say in the instructions" in flags[0] and "99 (9 rows)" in flags[2]
    assert "ChainedAssignmentError" in codegen.header("python", prof, "m", 1, 0.05)    # any other change on a copy stops the run


def test_a_numbered_question_left_out_of_the_plan_is_named():
    """Siva's check (29 Dec 2026): the plan left out Q1 (spend by plan) and nothing said so."""
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "statement": "Satisfaction differs by region", "dependent_variable": "satisfaction",
                                                  "independent_variables": ["region"]}],
                                  "descriptive": [{"id": "D1", "question": "Plans by region", "variables": ["plan", "region"]}]})
    words = "H1: satisfaction differs by region\nQ1: What is the average monthly spend by plan?\nQ2: How many plans per region?"
    got = engine._unplanned(plan, words)
    assert len(got) == 1 and got[0].startswith('Q1 ("What is the average monthly spend by plan?") is not in the plan')
    plan["descriptive"].append({"id": "D2", "question": "Average monthly spend by plan", "variables": ["monthly_spend", "plan"]})
    assert engine._unplanned(plan, words) == [] and engine._unplanned(plan, "Look at spend by plan.") == []


def test_a_summary_section_holds_no_tables():
    """Siva's check (29 Dec 2026): results tables and figures piled up under the Executive summary's first paragraph."""
    from lasda_core.report import place_tables
    template = {"sections": [{"heading": "Executive summary"}, {"heading": "Method"}, {"heading": "Key findings"},
                             {"heading": "Recommendations"}]}
    written = [{"tables": ["h1_results", "d1_means"], "figures": ["h1_box"]}, {"tables": ["sample"], "figures": []},
               {"tables": ["d1_means", "h2_results"], "figures": []}, {"tables": ["h2_results"], "figures": []}]
    got = place_tables(template, written)
    assert got[0] == {"tables": [], "figures": []} and got[3] == {"tables": [], "figures": []}
    assert got[1]["tables"] == ["sample"] and got[2] == {"tables": ["h1_results", "d1_means", "h2_results"], "figures": ["h1_box"]}
    assert place_tables({"sections": [{"heading": "Summary"}, {"heading": "Discussion"}]}, written[:2])[0]["tables"] == []   # no findings section: after the sections


def _recode_run(tmp_path, language, tool, body):
    import subprocess
    import pandas as pd
    pd.DataFrame({"id": range(12), "gender": ["F", "M", "NB", "Female", "female", "Male", "male ", "Non-binary", None, "f", "Woman", "woman"]}).to_csv(tmp_path / "g.csv", index=False)
    head = codegen.header(language, {"folder": str(tmp_path), "datasets": []}, "test", 42, 0.05)
    work = tmp_path / language
    work.mkdir()
    codegen.install_library(work, language)
    (work / "output").mkdir()
    script = work / f"prepare_data.{codegen.EXT[language]}"
    script.write_text(head + body, encoding="utf-8")
    cmd = [tool, script.name] if language == "python" else [tool, "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return pd.read_csv(work / "output" / "analysis_data.csv", keep_default_na=False)["gender"].tolist(), engine._recode_kept(work)


def test_a_recode_keeps_the_values_it_does_not_name(tmp_path):
    """Siva (29 Dec 2026): the model only lists the values it was shown, and .map() blanks every other one. LASDA rewrites
    .map({...}) to lasda_recode, which keeps them as they were (capitals and spaces do not matter) and lists them."""
    from lasda_core import repair
    model = ("gender_map = {'F': 'Female', 'M': 'Male', 'NB': 'Non-binary'}\n"
             "analysis_data = pd.read_csv(DATA_DIR / 'g.csv')\n"
             "analysis_data['gender'] = analysis_data['gender'].map(gender_map)\n"
             "analysis_data['g2'] = analysis_data.gender.map({'Female': 1, 'Male': 0}).fillna(-1)\n"
             "analysis_data['g3'] = analysis_data['gender'].map(str.upper, na_action='ignore')\n"
             "analysis_data = save_analysis_data(analysis_data)\n")
    body, n = repair.fix_map(model)
    assert n == 2 and "lasda_recode(analysis_data['gender'], gender_map)" in body and ".map(str.upper, na_action='ignore')" in body
    got, flags = _recode_run(tmp_path, "python", sys.executable, engine._clean_body(model, "python"))
    want = ["Female", "Male", "Non-binary", "Female", "Female", "Male", "Male", "Non-binary", "", "Female", "Woman", "woman"]
    assert got == want                                                     # "f" = "F", "male " = "Male"; Woman kept, not blank
    assert flags == ["gender: these values were not in the recoding, so they were kept as they were: Woman (1), woman (1), Non-binary (2). "
                     "Say in the instructions what each should become, or fix the code, and apply again."]   # Non-binary: not in the 1/0 recode


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_the_r_recode_keeps_them_too(tmp_path):
    body = ('analysis_data <- read.csv(file.path(DATA_DIR, "g.csv"), stringsAsFactors = FALSE, na.strings = "")\n'
            'analysis_data$gender <- lasda_recode(analysis_data$gender, c(F = "Female", M = "Male", NB = "Non-binary"))\n'
            'analysis_data <- save_analysis_data(analysis_data)\n')
    got, flags = _recode_run(tmp_path, "r", env_manager.rscript_path(), body)
    assert got == ["Female", "Male", "Non-binary", "Female", "Female", "Male", "Male", "Non-binary", "", "Female", "Woman", "woman"]
    assert len(flags) == 1 and flags[0].startswith("gender: ") and "Woman (1)" in flags[0] and "woman (1)" in flags[0]


def _three_genders(tmp_path):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(3)
    g = np.array(["Female"] * 150 + ["Male"] * 150 + ["Non-binary"] * 40)
    sat = np.where(g == "Female", 3.6, np.where(g == "Male", 3.4, 2.6)) + rng.normal(0, 1, len(g))
    pd.DataFrame({"id": range(len(g)), "gender": g, "satisfaction": sat.round(2)}).to_csv(tmp_path / "s.csv", index=False)
    return pd.read_csv(tmp_path / "s.csv")


def test_the_groups_the_hypothesis_names_are_the_groups_compared(tmp_path, monkeypatch):
    """Siva (29 Dec 2026): "if the user asks for something we need to take that into account". 'Women and men differ in
    satisfaction' compares women and men, not all three groups of gender (the guide's H3: p = .68, not the ANOVA's .58)."""
    import subprocess
    from scipy import stats
    from lasda_core import selection, spss, wording
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    df = _three_genders(tmp_path)
    prof = profiler.profile(tmp_path, ["s.csv"])
    plan = engine.normalize_plan({"hypotheses": [{"id": "H3", "statement": "Women and men differ in satisfaction",
                                                  "dependent_variable": "satisfaction", "independent_variables": ["gender"]}]})
    wording.check(plan, prof, "H3: Women and men differ in satisfaction", fix=True)
    h = plan["hypotheses"][0]
    assert h["only_groups"] == "gender=Female,Male" and plan["corrections"][-1]["why"] == "the hypothesis names these groups"
    selection.apply(plan, prof, fresh=True)
    assert h["model"] == "ttest" and "only the groups Female and Male of gender" in h["model_reason"]
    assert engine.plan_warnings(plan, prof) == []
    call = engine._library_call(h, "python", ())
    assert "only={'gender': ['Female', 'Male']}" in call
    head = codegen.header("python", {"folder": str(tmp_path), "datasets": []}, "test", 42, 0.05)
    work = tmp_path / "py"
    work.mkdir()
    codegen.install_library(work, "python")
    (work / "a.py").write_text(head + 'analysis_data = pd.read_csv(DATA_DIR / "s.csv")\n' + call, encoding="utf-8")
    r = subprocess.run([sys.executable, "a.py"], cwd=work, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    import pandas as pd
    res = pd.read_csv(work / "output" / "hypothesis_results.csv").iloc[0]
    two = df[df.gender != "Non-binary"]
    welch = stats.ttest_ind(two[two.gender == "Female"].satisfaction, two[two.gender == "Male"].satisfaction, equal_var=False)
    assert int(res["n"]) == 300 and abs(res["p_value"] - welch.pvalue) < 1e-6          # the two named groups only
    sps = spss.syntax(plan, prof)
    assert "COMPUTE only_h3 = (gender = 'Female' OR gender = 'Male').\nFILTER BY only_h3." in sps and "T-TEST GROUPS=gender('Female' 'Male')" in sps
    assert "FILTER OFF." in sps
    plan2 = engine.normalize_plan({"hypotheses": [{"id": "H1", "statement": "Satisfaction differs by gender",
                                                   "dependent_variable": "satisfaction", "independent_variables": ["gender"]}]})
    wording.check(plan2, prof, "H1: Satisfaction differs by gender", fix=True)
    assert not plan2["hypotheses"][0]["only_groups"]                                   # no groups named: all of them


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_r_compares_only_the_named_groups_too(tmp_path):
    import subprocess
    import pandas as pd
    _three_genders(tmp_path)
    h = {"id": "H3", "model": "ttest", "dependent_variable": "satisfaction", "independent_variables": ["gender"], "controls": [],
         "only_groups": "gender=Female,Male"}
    call = engine._library_call(h, "r", ())
    assert 'only = list(gender = c("Female", "Male"))' in call
    head = codegen.header("r", {"folder": str(tmp_path), "datasets": []}, "test", 42, 0.05)
    work = tmp_path / "r"
    work.mkdir()
    codegen.install_library(work, "r")
    (work / "a.R").write_text(head + 'analysis_data <- read.csv(file.path(DATA_DIR, "s.csv"), stringsAsFactors = FALSE)\n' + call, encoding="utf-8")
    r = subprocess.run([env_manager.rscript_path(), "--no-save", "-e", "source('a.R')"], cwd=work, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert int(pd.read_csv(work / "output" / "hypothesis_results.csv").iloc[0]["n"]) == 300


def test_explore_other_patterns_in_the_words_is_carried_out():
    """Siva (29 Dec 2026): hypotheses plus "explore other patterns in the data". With qwen2.5-coder:7b the plan had the
    exploration only as an unticked suggestion, narrowed to one pair, and the two-group H1/H3 became regressions (the model
    also set a reference group). Now: exploration asked in words is carried out over every study variable."""
    from lasda_core import selection
    for w, want in (("Explore other patterns in the data.", True), ("Look for any other relationships.", True),
                    ("Is there anything else interesting?", True), ("Use robust standard errors.", False)):
        assert bool(engine.EXPLORE_WORDS.search(w)) == want, w
    prof = {"datasets": [{"columns": [{"name": n} for n in ("customer_id", "region", "plan", "monthly_spend", "satisfaction")]}]}
    plan = {"explore": [{"id": "E1", "kind": "associations", "variables": ["satisfaction", "monthly_spend"]},
                        {"id": "E2", "kind": "segments", "variables": ["satisfaction"]}]}
    engine._whole_data(plan, prof, "Explore other patterns in the data.")
    assert plan["explore"][0]["variables"] == ["region", "plan", "monthly_spend", "satisfaction"]       # not the id
    assert plan["explore"][1]["variables"] == ["satisfaction"]
    plan["explore"][0]["variables"] = ["plan", "region"]
    engine._whole_data(plan, prof, "Explore how plan relates to region.")
    assert plan["explore"][0]["variables"] == ["plan", "region"]                                         # their own variables
    facts = {"satisfaction": {"type": "ordinal", "points": 5}, "plan": {"type": "categorical"}}
    h = {"id": "H1", "dependent_variable": "satisfaction", "independent_variables": ["plan"], "controls": [],
         "reference_group": "plan=Basic", "only_groups": "plan=Basic,Premium"}
    assert selection.choose(h, facts)["model"] == "ttest"
    assert selection.choose({**h, "only_groups": ""}, facts)["model"] == "ols"                           # a reference group: a regression
