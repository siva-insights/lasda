"""Steps 3 to 5 end to end with a stand-in model: preparation code in one language, analysis in another, the
results index, and the report. The generated code runs with the test interpreter (and R for the R cases)."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lasda_core import engine, profiler, prompts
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
        if "Reply with OK." in (system, user):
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
    import openpyxl
    wb = openpyxl.load_workbook(out["results_xlsx"])
    assert "summary" in wb.sheetnames and "figures" in wb.sheetnames
    assert len(wb["figures"]._images) == len(out["figures"]) > 0          # every figure is in the workbook

    # the page reloads: everything is read back from the folder, nothing runs again
    back = engine.resume(run_dir)
    assert back["prep"]["prepared_rows"] == 295 and back["gen"]["code"] == Path(res["script"]).read_text()
    assert {x["id"] for x in back["applied"]["items"]} == {"H1", "D1"} and back["plan"]["hypotheses"][0]["id"] == "H1"

    rep = engine.report_from_folder(Job("t"), cfg, run_dir, instructions="Keep it short.")
    assert Path(rep["report"]).exists()
    import docx
    from docx.oxml.ns import qn
    doc = docx.Document(rep["report"])
    alts = [e.get("descr") for e in doc.element.body.iter(qn("wp:docPr"))]
    assert alts and all(alts)                                          # every picture has alt text
    assert all(t.rows[0]._tr.trPr is not None and t.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None for t in doc.tables)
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
    fixed = engine.repair_code(Job("t"), cfg, gen["run_dir"], "prep", broken)
    assert 'customers["region"]' in fixed["code"]


def test_fix_one_section(data_dir, fake_llm):
    """4.2 Fix this part: one broken section is repaired by the model; the rest of the code stays as it was."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    plan = engine.normalize_plan(PLAN)
    res = engine.generate_code(Job("t"), cfg, cfg, plan, "python", 0.05, 42, {}, "p", [], run_dir=run_dir)
    broken = res["code"].replace('outcome=\'spend\'', 'outcome=\'spendd\'')
    assert broken != res["code"]
    d1_before = [t for n, t in engine._split_sections(broken) if n == "Descriptive D1"][0]
    fake_llm["code"] = ('# Summary: Tests H1 with OLS regression.\n'
                        'lasda_test("H1", "ols", analysis_data, outcome="spend", predictors=["satisfaction"])')
    out = engine.fix_section(Job("t"), cfg, run_dir, "H1", broken, note="The outcome name is misspelled.")
    parts = dict(engine._split_sections(out["code"]))
    assert parts["Descriptive D1"] == d1_before                       # untouched
    assert 'outcome="spend"' in parts["Hypothesis H1"] and "spendd" not in out["code"]
    assert list(parts).count("Hypothesis H1") == 1
    applied = engine.apply_analysis(Job("t"), run_dir, out["code"])
    assert next(x for x in applied["items"] if x["id"] == "H1")["decision"] == "Supported"


def test_data_view_rows(data_dir):
    rows = profiler.rows(data_dir, "customers.csv", 7)
    assert len(rows) == 7 and len(rows[0]) == 6 and rows[0][0] == "1"


def test_fix_keeps_library_call(data_dir, fake_llm, monkeypatch):
    """A fix asked for in plain words keeps LASDA's tested lasda_test call; a rewrite without it is sent back."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    res = engine.generate_code(Job("t"), cfg, cfg, engine.normalize_plan(PLAN), "python", 0.05, 42, {}, "p", [], run_dir=run_dir)
    call = next(ln.strip() for ln in res["code"].splitlines() if ln.strip().startswith('lasda_test("H1"'))
    replies = iter(['# Summary: x\nimport statsmodels.formula.api as smf\nm = smf.ols("spend ~ satisfaction", analysis_data).fit()',
                    f'# Summary: Tests H1 and adds the sample size.\n{call}\nsave_table(pd.DataFrame({{"n": [len(analysis_data)]}}), "h1_n")'])
    monkeypatch.setattr(engine, "chat", lambda cfg, system, user, **k: "OK" if "Reply with OK." in (system, user) else "```\n" + next(replies) + "\n```")
    out = engine.fix_section(Job("t"), cfg, run_dir, "H1", res["code"], note="Also report the sample size.")
    h1 = dict(engine._split_sections(out["code"]))["Hypothesis H1"]
    assert call in h1 and '"h1_n"' in h1 and "smf.ols" not in h1


def test_prep_code_from_an_approved_plan(data_dir, fake_llm, monkeypatch):
    """3.5 -> 3.6: the code is written from the plan the researcher approved; no new plan is drafted."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    monkeypatch.setattr(engine, "chat_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no plan should be drafted")))
    fake_llm["code"] = PREP_CODE["python"]
    plan = {"combine": "One file.", "steps": ["Drop rows without a region (edited by the researcher)"], "new_variables": [], "exclusions": []}
    gen = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "", [], "", 42, prep=plan)
    assert gen["prep"]["steps"] == plan["steps"]
    saved = json.loads((Path(gen["run_dir"]) / "data_preparation" / "data_preparation_plan.json").read_text())
    assert saved["steps"] == plan["steps"]


def test_rerun_overwrite_or_new_folder(data_dir, fake_llm):
    """Overwrite on: running Step 3 again reuses the folder (the old analysis goes). Off: a new generation of the
    analysis code gets its own folder, with a copy of the prepared data; the earlier one stays."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    fake_llm["code"] = PREP_CODE["python"]
    first = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "", [], "", 42)
    run = Path(first["run_dir"])
    engine.apply_prep_code(Job("t"), run)
    engine.generate_code(Job("t"), cfg, cfg, engine.normalize_plan(PLAN), "python", 0.05, 42, {}, "p", [], run_dir=run)
    assert (run / "analysis" / "analysis.py").exists()
    again = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "", [], "", 42, reuse_dir=str(run))
    assert again["run_dir"] == str(run) and not (run / "analysis").exists()          # same folder, stale analysis gone
    engine.apply_prep_code(Job("t"), run)
    a = engine.generate_code(Job("t"), cfg, cfg, engine.normalize_plan(PLAN), "python", 0.05, 42, {}, "p", [], run_dir=run)
    b = engine.generate_code(Job("t"), cfg, cfg, engine.normalize_plan(PLAN), "python", 0.05, 42, {}, "p", [], run_dir=run,
                             new_folder=True)
    assert a["run_dir"] == str(run) and b["run_dir"] != str(run)
    assert (Path(b["run_dir"]) / "data_preparation" / "output" / "analysis_data.csv").exists()
    assert (run / "analysis" / "analysis.py").exists()                                 # the earlier one stays
    out = engine.apply_analysis(Job("t"), b["run_dir"])
    assert out["code_zip"] and Path(out["code_zip"]).exists()


def test_charts_in_the_plan(data_dir, fake_llm):
    """4.4 'Charts you want' -> plan items C1.. -> chart code by the code model -> a figure in the results and report."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    plan = engine.normalize_plan({**PLAN, "charts": [{"id": "C1", "question": "Mean spend by region as bars"}]})
    assert plan["charts"][0]["enabled"] and "charts" in engine.ITEM_KEYS
    fake_llm["code"] = ('# Summary: Draws chart C1.\nm = analysis_data.groupby("region")["spend"].mean()\n'
                        'fig, ax = plt.subplots()\nax.bar(m.index, m.values)\nax.set_ylabel("mean spend")\nsave_figure(fig, "c1_chart")')
    res = engine.generate_code(Job("t"), cfg, cfg, plan, "python", 0.05, 42, {}, "p", [], run_dir=run_dir)
    assert "Chart C1" in res["code"] and not res["failed"]
    out = engine.apply_analysis(Job("t"), run_dir)
    c1 = next(x for x in out["items"] if x["id"] == "C1")
    assert c1["kind"] == "Chart" and c1["figures"] == ["c1_chart"] and c1["decision"] == "Done"
    rep = engine.report_from_folder(Job("t"), cfg, run_dir)
    import docx
    assert any(x.text == "Charts you asked for" for x in docx.Document(rep["report"]).paragraphs)


def test_library_switched_off(data_dir, fake_llm, monkeypatch):
    """4.4 "Use the LASDA library" off: the code model writes every part, the library's own lines are nowhere."""
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    plan = engine.normalize_plan(PLAN)
    asked = []
    real = engine.chat
    monkeypatch.setattr(engine, "chat", lambda c, s, u, **k: (asked.append(u), real(c, s, u, **k))[1])
    fake_llm["code"] = ('# Summary: Written by the code model.\nimport statsmodels.formula.api as smf\n'
                        'm = smf.ols("spend ~ satisfaction", data=analysis_data).fit()\nci = m.conf_int().loc["satisfaction"]\n'
                        'record_result("H1", "OLS regression", estimate=m.params["satisfaction"], std_error=m.bse["satisfaction"], '
                        'p_value=m.pvalues["satisfaction"], ci_lower=ci[0], ci_upper=ci[1], n=int(m.nobs))\n'
                        'save_table(analysis_data.groupby("region")["spend"].describe().reset_index(), "d1_by_region")')
    prompts_shown = engine.analysis_code_prompts(cfg, cfg, plan, "python", run_dir, 0.05, 42, "", [], use_library=False)["sections"]
    assert [x["by"] for x in prompts_shown] == ["model", "model"]
    res = engine.generate_code(Job("t"), cfg, cfg, plan, "python", 0.05, 42, {}, "p", [], run_dir=run_dir, use_library=False)
    assert not res["failed"] and "lasda_test(" not in res["code"] and "lasda_describe(" not in res["code"]
    assert any("Carry out this descriptive analysis" in u for u in asked) and any("Test hypothesis H1" in u for u in asked)
    out = engine.apply_analysis(Job("t"), run_dir)
    assert {x["id"]: x["decision"] for x in out["items"]}["D1"] == "Done" and out["decisions"][0]["estimate"] > 0
    on = engine.analysis_code_prompts(cfg, cfg, plan, "python", run_dir, 0.05, 42, "", [])["sections"]
    assert [x["by"] for x in on] == ["library", "library"]


def test_chart_lines_and_make_plan_rules():
    from lasda_core import prompts
    assert prompts.chart_lines("- Spend by region\n2) Churn over time\n\nC3: Pie of plans") == ["Spend by region", "Churn over time", "Pie of plans"]
    assert "- Spend by region" in prompts.fill_template(None, "H1: x", "", [], 0.05, "python", "Spend by region")


def test_report_follows_a_template(data_dir, fake_llm, monkeypatch, tmp_path):
    """Step 5 with a template: its headings in order, each written about this analysis, figures placed by the model."""
    import docx
    from lasda_core.report import template_outline
    t = docx.Document()
    t.add_heading("Quarterly churn review", level=0)
    t.add_heading("Summary", level=1)
    t.add_paragraph("Two sentences on the main finding.")
    t.add_heading("What drives churn", level=1)
    t.add_paragraph("Figure 1 shows ... Describe the strongest effect.")
    t.save(tmp_path / "template.docx")
    outline = template_outline(tmp_path / "template.docx")
    assert outline["title"] == "Quarterly churn review" and [x["heading"] for x in outline["sections"]] == ["Summary", "What drives churn"]
    assert "Figure 1 shows" in outline["sections"][1]["guidance"]
    md = tmp_path / "t.md"
    md.write_text("# My report\n## Background\nWhy.\n## Findings\nWhat.\n")
    assert [x["heading"] for x in template_outline(md)["sections"]] == ["Background", "Findings"]

    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    engine.generate_code(Job("t"), cfg, cfg, engine.normalize_plan(PLAN), "python", 0.05, 42, {}, "p", [], run_dir=run_dir)
    out = engine.apply_analysis(Job("t"), run_dir)
    fig = out["figures"][0]

    def chat_json(cfg, system, user, **k):
        if "follows the researcher's template" in user:
            head = user.split("## The section heading (from the template)\n", 1)[1].split("\n", 1)[0]
            return ({"text": f"About {head}: satisfaction raised spend.", "figures": [fig] if head.startswith("What") else [],
                     "tables": []}, "{}")
        return ({"concerns": []}, "{}")
    monkeypatch.setattr(engine, "chat_json", chat_json)
    rep = engine.report_from_folder(Job("t"), cfg, run_dir, template=outline)
    d = docx.Document(rep["report"])
    heads = [p.text for p in d.paragraphs if p.style.name.startswith("Heading") or p.style.name == "Title"]
    assert heads[0] == "Quarterly churn review" and heads.index("Summary") < heads.index("What drives churn")
    body = [p.text for p in d.paragraphs]
    i = body.index("What drives churn")
    assert body[i + 1].startswith("About What drives churn") and f"Figure: {fig.replace('_', ' ')}" in body[i + 1:i + 6]
    assert (run_dir / "analysis" / "report_template.json").exists()


def test_dashboard_build(data_dir, monkeypatch):
    """Step 6: a build plan checked against the data -> dashboard.py -> one dashboard.html with the data inside."""
    from lasda_core import dashboard
    monkeypatch.setattr(dashboard, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(dashboard.env_manager, "ensure_dashboard_support", lambda: None)
    prof = profiler.profile(data_dir, ["customers.csv"])
    run_dir = Path(engine.use_data_as_is(Job("t"), prof, "customers.csv")["run_dir"])
    plan, warnings = dashboard.check_plan(run_dir, {
        "title": "Spend", "filters": ["region", "signup_date", "nope"],
        "kpis": [{"label": "Customers", "column": "", "agg": "count"}, {"label": "Mean spend", "column": "spend", "agg": "mean"}],
        "charts": [{"title": "Spend by region", "type": "bar", "x": "region", "y": "spend", "agg": "mean"},
                   {"title": "Spend over time", "type": "line", "x": "signup_date", "y": "spend", "agg": "sum"},
                   {"title": "Wrong", "type": "scatter", "x": "region", "y": "spend"},
                   {"title": "Odd", "type": "radar", "x": "region"}]})
    assert [c["type"] for c in plan["charts"]] == ["bar", "line"] and len(warnings) == 3
    script = dashboard.write_code(run_dir, plan, "for managers")
    assert "CONFIG = {'title': 'Spend'" in script.read_text()
    r = dashboard.build(Job("t"), run_dir)
    html = Path(r["html"]).read_text()
    assert r["charts"] == 2 and r["rows"] == 300 and "Plotly" in html and '"region"' in html
    assert Path(r["zip"]).exists()
    # an edit to dashboard.py (the CONFIG) changes the dashboard when it is built again
    edited = script.read_text().replace("'title': 'Spend'", "'title': 'Spend, edited'")
    r2 = dashboard.build(Job("t"), run_dir, edited)
    assert "Spend, edited" in Path(r2["html"]).read_text()


def test_shown_code_prompts_are_the_ones_sent(data_dir, fake_llm, monkeypatch):
    """3.5 / 4.5 show the exact prompts before any code is written: they must equal what generation sends."""
    sent = []
    real_chat = engine.chat

    def recording_chat(cfg, system, user, **k):
        if user != "OK":
            sent.append((system, user))
        return real_chat(cfg, system, user, **k)
    monkeypatch.setattr(engine, "chat", recording_chat)
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    prep = {"combine": "One file, nothing to combine.", "steps": ["Drop rows without a region",
                                                                 "Standard cleaning: Fix number and date formats."],
            "new_variables": ["spend_per_visit: spend / visits"], "exclusions": []}
    shown = engine.prep_code_prompt(cfg, cfg, prof, "python", prep, 42)
    fake_llm["code"] = PREP_CODE["python"]
    gen = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "x", ["types"], "H1", 42, prep=prep)
    import re
    same = lambda a, b: re.sub(r"\(\d{4}-\d\d-\d\d \d\d:\d\d\)", "", a) == re.sub(r"\(\d{4}-\d\d-\d\d \d\d:\d\d\)", "", b)  # noqa: E731
    assert sent[0][0] == shown["system"] and same(sent[0][1], shown["prompt"]) and "Standard cleaning: Fix number" in shown["prompt"]
    run_dir = Path(gen["run_dir"])
    engine.apply_prep_code(Job("t"), run_dir, gen["code"])

    plan = engine.normalize_plan({**PLAN, "hypotheses": [{**PLAN["hypotheses"][0], "model": "custom", "test": "my test"}],
                                  "charts": [{"id": "C1", "question": "Spend by region, as bars"}]})
    analysis_prompt = prompts.approved_prompt("H1. More satisfied customers spend more.", 0.05, "python")
    shown = engine.analysis_code_prompts(cfg, cfg, plan, "python", run_dir, 0.05, 42, analysis_prompt, [])
    by = {x["key"]: x for x in shown["sections"]}
    assert by["D1"]["by"] == "library" and by["H1"]["by"] == "model" and by["C1"]["by"] == "model"
    sent.clear()
    fake_llm["code"] = 'record_result("H1", "my test", estimate=1.0, p_value=0.01, n=10)'
    engine.generate_code(Job("t"), cfg, cfg, plan, "python", 0.05, 42, {"hypotheses": "H1"}, analysis_prompt, [], run_dir=run_dir)
    first = {}
    for system, user in sent:   # the first prompt of each part (repairs come after)
        key = "H1" if "Hypothesis H1" in user else "C1" if "C1" in user.split("## Your task")[-1][:200] else None
        if key and key not in first:
            first[key] = (system, user)
    assert first["H1"][0] == by["H1"]["system"] and same(first["H1"][1], by["H1"]["prompt"])
    assert first["C1"][0] == by["C1"]["system"] and same(first["C1"][1], by["C1"]["prompt"])
    assert "H1. More satisfied customers spend more." in by["H1"]["prompt"]


def test_edited_full_prompts_are_sent_as_they_are(data_dir, fake_llm, monkeypatch):
    sent = []
    real_chat = engine.chat
    monkeypatch.setattr(engine, "chat", lambda cfg, system, user, **k: (sent.append((system, user)), real_chat(cfg, system, user, **k))[1])
    cfg = LLMConfig("ollama", "fake")
    prof = profiler.profile(data_dir, ["customers.csv"])
    prep = {"steps": ["Drop rows without a region"], "new_variables": ["spend_per_visit: spend / visits"]}
    fake_llm["code"] = PREP_CODE["python"]
    gen = engine.generate_prep_code(Job("t"), cfg, cfg, prof, "python", "x", [], "H1", 42, prep=prep,
                                    prompt_override={"system": "MY SYSTEM", "prompt": "MY PREP PROMPT"})
    assert ("MY SYSTEM", "MY PREP PROMPT") in sent
    run_dir = Path(gen["run_dir"])
    engine.apply_prep_code(Job("t"), run_dir, gen["code"])
    plan = engine.normalize_plan({**PLAN, "charts": [{"id": "C1", "question": "Spend by region, as bars"}]})
    sent.clear()
    fake_llm["code"] = 'fig, ax = plt.subplots()\nax.bar(["a"], [1])\nsave_figure(fig, "c1_spend")'
    engine.generate_code(Job("t"), cfg, cfg, plan, "python", 0.05, 42, {"hypotheses": "H1"}, "prompt", [], run_dir=run_dir,
                         prompt_overrides={"C1": {"system": "", "prompt": "MY CHART PROMPT"}})
    assert (prompts.CODE_SYSTEM, "MY CHART PROMPT") in sent          # an empty system message keeps LASDA's
