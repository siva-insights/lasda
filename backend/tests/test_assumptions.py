"""Assumption checks: a fixed list per method in the plan, every assumption reported after the analysis (Pass, Fail,
Not testable, Not needed), real violations detected the same way in Python and R, and the hidden study switch."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import assumptions, codegen, engine, env_manager, selection  # noqa: E402

LIB = Path(__file__).resolve().parent.parent / "lasda_core" / "library"


def test_every_check_names_a_known_assumption():
    used = set(re.findall(r'aid="(\w+)"', (LIB / "lasda_tests.py").read_text())) | \
        set(re.findall(r'aid = "(\w+)"', (LIB / "lasda_tests.R").read_text())) | {"group_variance", "similar_spread"}
    assert used <= set(assumptions.A), used - set(assumptions.A)
    for model, ids in assumptions.METHODS.items():
        assert set(ids) <= set(assumptions.A), model
    for model in selection.MODELS:   # every library method has a list; a custom analysis has none
        assert bool(assumptions.listing(model)) == (model != "custom"), model


def test_plan_list_is_fixed_and_the_researchers_own_text_is_kept():
    h = {"model": "ols", "assumption_checks": "normality"}            # what the model wrote at drafting
    assert assumptions.fill(dict(h), fresh=True)["assumption_checks"] == assumptions.listing("ols")
    assert assumptions.fill(dict(h))["assumption_checks"] == "normality"   # after drafting: the researcher's text is final
    moved = assumptions.fill({"model": "logit", "assumption_checks": assumptions.listing("ols")})
    assert moved["assumption_checks"] == assumptions.listing("logit")    # LASDA's list follows the method
    assert assumptions.fill({"model": "custom", "assumption_checks": assumptions.listing("ols")})["assumption_checks"] == ""
    assert assumptions.listing("ols").startswith("Each row is a separate, unrelated case; the relationship is a straight line")


def _table(rows):
    head = ["assumption", "check", "statistic", "p_value", "result", "advice"]
    return {"rows": [head] + [[r.get(k, "") for k in head] for r in rows]}


def test_section_words_each_result():
    t = _table([{"assumption": "linearity", "check": "Linearity (RESET)", "statistic": 1.2, "p_value": 0.3, "result": "OK"},
                {"assumption": "equal_variance", "check": "Equal variance", "statistic": 9.1, "p_value": 0.002, "result": "Check"},
                {"assumption": "normality", "check": "Normality of residuals", "statistic": 0.99, "p_value": 0.01, "result": "OK"},
                {"assumption": "influence", "check": "Influential cases", "statistic": 0.04, "result": "OK"}])
    rows = {r["assumption"]: r for r in assumptions.section("ols", t)}
    assert rows["Each row is a separate, unrelated case"]["result"] == "Not testable"
    assert rows["Each row is a separate, unrelated case"]["meaning"].startswith("LASDA cannot see this")
    fail = rows["The errors have equal spread"]
    assert fail["result"] == "Fail" and "p = 0.002" in fail["detail"] and fail["meaning"] and "robust" in fail["fix"]
    assert rows["The errors are roughly normal"]["result"] == "Pass"
    assert "100 or more cases" in rows["The errors are roughly normal"]["detail"]   # large sample: not normal, no harm
    assert rows["The predictors do not overlap too much"]["result"] == "Not needed"   # one predictor
    assert rows["The relationship is a straight line"]["meaning"] == ""             # passed: nothing to explain
    broken = _table([{"assumption": "", "check": "model checks", "result": "not run", "advice": "error"}])
    assert {r["result"] for r in assumptions.section("ols", broken)} == {"Not testable", "Not checked"}
    assert assumptions.section("custom", t) == []


def violations(n=800, seed=11):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x": rng.normal(0, 1, n), "u": rng.uniform(0.5, 4, n), "g": rng.choice(["a", "b", "c"], n)})
    d["y_het"] = 0.5 * d.x + rng.normal(0, 1, n) * np.exp(0.8 * d.x)                 # spread grows with x
    d["y_curve"] = 2 * np.log(d.u) + rng.normal(0, 0.4, n)                          # curved
    d["buy"] = (rng.random(n) < 1 / (1 + np.exp(-(3 * np.log(d.u) - 1.5)))).astype(int)  # curved log-odds
    lat = 0.8 * d.x + rng.logistic(0, 1, n) * np.exp(0.6 * d.x)
    d["rating"] = pd.cut(lat, [-np.inf, -1, 0, 1, np.inf], labels=[1, 2, 3, 4]).astype(int)  # not proportional
    d["visits"] = rng.negative_binomial(1, 1 / (1 + np.exp(0.8 + 0.3 * d.x)))       # overdispersed counts
    d["y_spread"] = rng.normal(0, 1, n) * d.g.map({"a": 0.5, "b": 1.0, "c": 3.0})     # unequal spread across groups
    return d


CASES = [("V1", 'model="ols", outcome="y_het", predictors=["x"]', "ols", "The errors have equal spread"),
         ("V2", 'model="ols", outcome="y_curve", predictors=["u"]', "ols", "The relationship is a straight line"),
         ("V3", 'model="logit", outcome="buy", predictors=["u"]', "logit",
          "Each number predictor has a straight-line link with the log-odds"),
         ("V4", 'model="ordinal", outcome="rating", predictors=["x"]', "ordinal",
          "Each predictor has the same effect at every step of the scale"),
         ("V5", 'model="poisson", outcome="visits", predictors=["x"]', "poisson",
          "The variance of the counts is about equal to their mean"),
         ("V6", 'model="anova", outcome="y_spread", predictors=["g"]', "anova", "The groups have equal spread"),
         ("V7", 'model="correlation", outcome="y_curve", predictors=["u"]', "correlation", "The relationship is a straight line")]


def _run(tmp_path, language, tool):
    violations().to_csv(tmp_path / "v.csv", index=False)
    head = codegen.header(language, {"folder": str(tmp_path), "datasets": []}, "test", 42, 0.05)
    if language == "python":
        body = 'analysis_data = pd.read_csv(DATA_DIR / "v.csv")\n' + "".join(
            f'lasda_test("{i}", data=analysis_data, {c})\n' for i, c, *_ in CASES)
    else:
        body = 'analysis_data <- read.csv(file.path(DATA_DIR, "v.csv"), stringsAsFactors = FALSE)\n' + "".join(
            f'lasda_test("{i}", data = analysis_data, {c.replace("=", " = ").replace("[", "c(").replace("]", ")")})\n'
            for i, c, *_ in CASES)
    work = tmp_path / language
    work.mkdir()
    codegen.install_library(work, language)
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(head + body, encoding="utf-8")
    cmd = [tool, script.name] if language == "python" else [tool, "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    tables = {t["name"]: t for t in engine._read_tables(work)}
    return {i: assumptions.section(m, tables.get(f"{i.lower()}_checks")) for i, _, m, _ in CASES}


def _expect_failures(out):
    for i, _, _, name in CASES:
        row = next(r for r in out[i] if r["assumption"] == name)
        assert row["result"] == "Fail", (i, row)
        assert row["meaning"] and row["fix"]


@pytest.fixture(scope="module")
def python_out(tmp_path_factory):
    pytest.importorskip("statsmodels")
    return _run(tmp_path_factory.mktemp("py"), "python", sys.executable)


def test_python_detects_each_violation(python_out):
    _expect_failures(python_out)


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_r_detects_the_same_and_agrees_with_python(python_out, tmp_path):
    r_out = _run(tmp_path, "r", env_manager.rscript_path())
    _expect_failures(r_out)
    for i in python_out:   # the same result for every assumption, and the same numbers
        assert [(x["assumption"], x["result"]) for x in python_out[i]] == [(x["assumption"], x["result"]) for x in r_out[i]], i
        nums = lambda rows: re.findall(r"value (-?[\d.]+(?:e[-+]?\d+)?)", " ".join(x["detail"] for x in rows))  # noqa: E731
        assert nums(python_out[i]) == nums(r_out[i]), i


def test_hidden_switch_keeps_only_the_analysis_and_result(tmp_path):
    rep = tmp_path / engine.ANALYSIS_DIR
    (rep / "output" / "tables").mkdir(parents=True)
    (rep / "analysis_plan.json").write_text('{"hypotheses": [{"id": "H1", "statement": "x raises y", "dependent_variable": "y",'
                                            ' "independent_variables": ["x"], "model": "ols", "expected_direction": "positive"}]}')
    pd.DataFrame([{"hypothesis_id": "H1", "test": "OLS regression", "estimate": 0.5, "std_error": 0.1, "p_value": 0.001,
                   "ci_lower": 0.3, "ci_upper": 0.7, "n": 100, "role": "main"}]).to_csv(rep / "output" / "hypothesis_results.csv", index=False)
    pd.DataFrame([{"assumption": "equal_variance", "check": "Equal variance", "statistic": 9.0, "p_value": 0.003,
                   "result": "Check", "advice": "unequal variance"}]).to_csv(rep / "output" / "tables" / "h1_checks.csv", index=False)
    on = engine._collect_results(tmp_path, rep, {"show_assumptions": True})
    off = engine._collect_results(tmp_path, rep, {"show_assumptions": False})
    assert any(a["result"] == "Fail" for a in on["items"][0]["assumptions"]) and "h1_checks" in on["items"][0]["tables"]
    assert any(c.get("by") == "LASDA model check" for c in on["concerns"])
    assert off["items"][0]["assumptions"] == [] and "h1_checks" not in off["items"][0]["tables"]
    assert not any(c.get("by") == "LASDA model check" for c in off["concerns"])
    assert off["items"][0]["decision"] == on["items"][0]["decision"]   # the analysis and its result are unchanged
