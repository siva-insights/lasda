"""The second review: Step 3 shows data problems (numbers stored as text, codes such as -99 for missing answers), the
library fits curved effects, a chosen reference group and one group against the rest (Python and R), the plan check
puts tests right that do not match their hypothesis, and the report says how many rows each test used."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import engine, profiler, report, selection, wording  # noqa: E402

LIB = Path(__file__).resolve().parent.parent / "lasda_core" / "library"


# ---------- Step 3: data problems ----------

def _run_checks(df):
    """The profile script's checks, run on a data frame."""
    g = {}
    src = profiler.PROFILE_SCRIPT
    head = src.split("args = json.load")[0]
    body = src.split("THOUSANDS = ", 1)[1].split("out = []")[0]
    exec(head + "THOUSANDS = " + body, g)
    out = {}
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        out[c] = g["missing_codes"](s, None) if numeric else g["text_numbers"](s)
    return out


def test_step3_finds_numbers_stored_as_text_and_missing_codes():
    rng = np.random.default_rng(3)
    n = 200
    df = pd.DataFrame({
        "income": [f"{v:,}" for v in rng.integers(1000, 90000, n)],
        "share": [f"{v}%" for v in rng.integers(1, 99, n)],
        "score": np.where(np.arange(n) % 17 == 0, -99, rng.integers(0, 100, n)),
        "age": np.where(np.arange(n) % 50 == 0, 999, rng.integers(18, 80, n)),
        "rating": np.where(np.arange(n) % 25 == 0, 9, rng.integers(1, 6, n)),
        "change": rng.integers(-10, 11, n),               # real negative values: no code
        "scale10": rng.integers(0, 11, n),                # a 0-10 scale: 9 is a real answer
        "city": rng.choice(["Leeds", "York", "Hull"], n),  # words, not numbers
        "plain": rng.integers(0, 500, n).astype(str),       # plain numbers as text: nothing to strip, no words
    })
    df.loc[3, "plain"] = "unknown"
    found = _run_checks(df)
    assert found["income"]["type"] == "text_numbers" and "," in found["income"]["examples"][0]
    assert found["share"]["type"] == "text_numbers"
    assert found["score"] == {"type": "missing_codes", "codes": {"-99": 12}}
    assert found["age"]["codes"] == {"999": 4} and found["rating"]["codes"] == {"9": 8}
    assert found["change"] is None and found["scale10"] is None and found["city"] is None
    assert found["plain"]["other"] == {"unknown": 1}


def test_problems_reach_the_model_in_the_data_description():
    prof = {"datasets": [{"dataset": "d", "file": "d.csv", "rows": 10, "columns": [
        {"name": "income", "original": "income", "kind": "text", "missing_pct": 0, "n_unique": 10,
         "issues": [{"type": "text_numbers", "examples": ["1,250"], "other": {"n/a": 2}}]},
        {"name": "score", "original": "score", "kind": "numeric", "missing_pct": 0, "n_unique": 9, "mean": 1, "sd": 1, "min": -99, "max": 9,
         "issues": [{"type": "missing_codes", "codes": {"-99": 3}}]}]}]}
    text = profiler.profile_for_prompt(prof, False)
    assert 'check: numbers stored as text (written like "1,250"); values that are not numbers: "n/a" (2)' in text
    assert "check: possible missing-value codes, counted as real values unless treated as missing: -99 (3 rows)" in text


def test_the_page_offers_the_fixes_in_step4_and_changes_nothing_by_itself():
    page = (Path(__file__).resolve().parents[2] / "index.html").read_text()
    assert 'id="dataChecks"' in page and "function dataIssues" in page and "function addFix" in page
    assert "Nothing is changed unless you choose a fix" in page
    assert "renderDataChecks();" in page


# ---------- the library: curved effects, reference group, one group against the rest ----------

def _data():
    rng = np.random.default_rng(1)
    n = 400
    hours = rng.uniform(0, 20, n)
    major = rng.choice(["Arts", "CS", "Biology", "Business"], n)
    score = 40 + 6 * hours - 0.2 * hours ** 2 + np.where(major == "CS", 8, 0) + rng.normal(0, 4, n)
    df = pd.DataFrame({"hours": hours, "major": major, "score": score,
                       "passed": np.where(score + rng.normal(0, 4, n) > 75, "yes", "no")})
    df.loc[:9, "score"] = np.nan
    return df


def _py_lib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rec = []
    g = {"record_result": lambda *a, **k: rec.append({"id": a[0], "test": a[1], **k}),
         "record_robustness": lambda *a, **k: None, "save_table": lambda *a, **k: None,
         "save_figure": lambda *a, **k: None, "plt": plt}
    exec((LIB / "lasda_tests.py").read_text(), g)
    return g, rec


def test_python_library_curved_reference_and_one_vs_rest():
    g, rec = _py_lib()
    df = _data()
    g["lasda_test"]("H1", "ols", df, "score", ["hours"], squared=["hours"], robustness=["robust_se", "nonparametric"])
    h1 = rec[-1]
    assert "I(hours ** 2)" in h1["test"] and h1["estimate"] < 0 and h1["p_value"] < 0.001 and h1["n"] == 390
    assert "turning at hours" in h1["note"]
    g["lasda_test"]("H2", "ols", df, "score", ["major"], reference={"major": "arts"})
    assert "reference='Arts'" in rec[-1]["test"] and "reference group (Arts)" in rec[-1]["note"]
    g["lasda_test"]("H3", "ttest", df, "score", ["major"], versus_rest={"major": "CS"})
    assert "major_CS" in rec[-1]["test"] and rec[-1]["estimate"] > 4 and rec[-1]["p_value"] < 0.05
    g["lasda_test"]("H4", "logit", df, "passed", ["major"], versus_rest={"major": "cs"})
    assert "major_CS" in rec[-1]["test"] and rec[-1]["estimate"] > 0
    with pytest.raises(ValueError, match="no group \"Physics\""):
        g["lasda_test"]("H5", "ols", df, "score", ["major"], reference={"major": "Physics"})


@pytest.mark.skipif(not shutil.which("Rscript"), reason="R is not installed")
def test_r_library_curved_reference_and_one_vs_rest(tmp_path):
    csv = tmp_path / "d.csv"
    _data().to_csv(csv, index=False)
    script = tmp_path / "t.R"
    script.write_text(f'''
LASDA_MODELS <- list(ols = "OLS regression", ttest = "Welch t-test")
record_result <- function(id, test, ...) {{ a <- list(...); cat(id, "|", test, "|", a$estimate, "|", a$p_value, "|", a$n, "|", a$note, "\\n") }}
record_robustness <- function(...) invisible(NULL)
save_table <- function(...) invisible(NULL)
save_figure <- function(name, draw, ...) invisible(NULL)
source("{(LIB / "lasda_tests.R").as_posix()}")
df <- read.csv("{csv.as_posix()}")
lasda_test("H1", "ols", df, "score", c("hours"), squared = c("hours"))
lasda_test("H2", "ols", df, "score", c("major"), reference = list(major = "arts"))
lasda_test("H3", "ttest", df, "score", c("major"), versus_rest = list(major = "CS"))
''')
    out = subprocess.run(["Rscript", str(script)], capture_output=True, text=True, timeout=120)
    rows = [ln.split(" | ") for ln in out.stdout.strip().splitlines()]
    assert len(rows) == 3, out.stderr
    assert "I(hours^2)" in rows[0][1] and float(rows[0][2]) < 0 and int(float(rows[0][4])) == 390 and "turning at hours" in rows[0][5]
    assert "reference group (Arts)" in rows[1][5]
    assert "major_CS" in rows[2][1] and float(rows[2][2]) > 4


def test_model_choice_and_library_call_follow_the_options():
    facts = {"score": {"type": "continuous"}, "major": {"type": "categorical"}, "hours": {"type": "continuous"}}
    h = {"dependent_variable": "score", "independent_variables": ["major"], "controls": [], "one_vs_rest": "major=CS"}
    assert selection.choose(h, facts)["model"] == "ttest"
    h = {"dependent_variable": "score", "independent_variables": ["hours"], "controls": [], "squared": ["hours"]}
    pick = selection.choose(h, facts)
    assert pick["model"] == "ols" and "squared term" in pick["model_reason"]
    h = {"dependent_variable": "score", "independent_variables": ["major"], "controls": [], "reference_group": "Arts"}
    assert selection.choose(h, facts)["model"] == "ols"
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "score", "independent_variables": ["major", "hours"],
                                                  "squared": "hours", "reference_group": "Arts", "one_vs_rest": "none"}]})
    h = {**plan["hypotheses"][0], "model": "ols"}
    assert h["reference_group"] == "major=Arts" and h["one_vs_rest"] == "" and h["squared"] == ["hours"]
    py = engine.library_call(h, "python", [])
    assert "squared=['hours'], reference={'major': 'Arts'})" in py
    r = engine.library_call(h, "r", [])
    assert 'squared = c("hours"), reference = list(major = "Arts"))' in r


# ---------- the plan check: does the test answer the hypothesis? ----------

def _prof():
    return {"datasets": [{"dataset": "analysis_data", "rows": 320, "columns": [
        {"name": "exam_score", "kind": "numeric", "n_unique": 200, "mean": 65, "sd": 10, "min": 20, "max": 100, "n_missing": 12},
        {"name": "study_hours", "kind": "numeric", "n_unique": 100, "mean": 10, "sd": 4, "min": 0, "max": 30, "n_missing": 0},
        {"name": "age", "kind": "numeric", "n_unique": 30, "mean": 21, "sd": 2, "min": 18, "max": 30, "n_missing": 3},
        {"name": "gender", "kind": "categorical", "n_unique": 2, "top_values": {"Female": 170, "Male": 150}},
        {"name": "major", "kind": "categorical", "n_unique": 4, "top_values": {"CS": 90, "Arts": 80, "Biology": 80, "Business": 70}}]}]}


def _h(i, statement, y="exam_score", x=("study_hours",), controls=(), **kw):
    return {"id": f"H{i}", "statement": statement, "dependent_variable": y, "independent_variables": list(x),
            "controls": list(controls), "expected_direction": "positive", "key_quantity": "", "enabled": True, **kw}


def test_plan_check_puts_clear_mismatches_right_and_lists_them():
    plan = {"hypotheses": [
        _h(1, "Study hours raise exam scores, with diminishing returns", controls=["age"]),
        _h(2, "CS students score higher than all other majors", x=["major"], controls=["age"]),
        _h(3, "Each major is compared with Arts", x=["major"]),
        _h(4, "The effect of study hours on exam score is stronger for women"),
    ], "corrections": []}
    hyps = "H1: Study hours raise exam scores with diminishing returns, controlling for age\nH2: CS students score higher than other majors\nH3: majors compared with Arts\nH4: stronger for women"
    warnings = wording.check(plan, _prof(), hyps, "", fix=True)
    h1, h2, h3, h4 = plan["hypotheses"]
    assert h1["squared"] == ["study_hours"] and h1["expected_direction"] == "negative" and h1["controls"] == ["age"]
    assert h2["one_vs_rest"] == "major=CS" and h2["controls"] == []          # age was asked for H1 only
    assert h3["reference_group"] == "major=Arts"
    assert any("H4" in w and "moderator" in w for w in warnings)
    assert len(plan["corrections"]) == 4
    selection.apply(plan, _prof())
    assert h2["model"] == "ttest" and h1["model"] == "ols"


def test_after_the_researcher_edits_only_warnings():
    plan = {"hypotheses": [_h(1, "Study hours have a curved, inverted U effect on exam score"),
                           _h(2, "Exam score depends on age and study hours")], "corrections": []}
    warnings = wording.check(plan, _prof(), fix=False)
    assert plan["hypotheses"][0].get("squared") is None and not plan["corrections"]
    assert any("H1" in w and "curved" in w for w in warnings)
    assert any("H2" in w and "names age" in w for w in warnings)


def test_plan_warnings_name_a_group_that_does_not_exist():
    plan = {"hypotheses": [_h(1, "x", x=["major"], reference_group="major=Physics")], "corrections": [],
            "descriptive": [], "explore": [], "predictive": [], "prescriptive": [], "text": [], "charts": []}
    warnings = engine.plan_warnings(plan, _prof())
    assert any('no group "Physics"' in w for w in warnings)


# ---------- the report: rows used ----------

def test_rows_used_and_left_out_are_stated():
    total, note = engine.rows_used(_h(1, "", controls=["age"]), 305, _prof())
    assert total == 320 and note.startswith("305 of 320 rows were used; 15 were left out because of missing values")
    assert "exam_score 12, age 3" in note
    assert engine.rows_used(_h(1, ""), 320, _prof())[1] == "All 320 rows were used."
    assert engine.rows_used(_h(1, ""), 300, None) == (None, "")
    d = {"n": 305, "rows_total": 320, "rows_note": note}
    assert report._n_of(d) == "305 of 320"
    decisions = engine.decide({"hypotheses": [_h(1, "s", controls=["age"])]},
                              [{"hypothesis_id": "H1", "test": "OLS", "estimate": 1.0, "p_value": 0.01, "n": 305}], 0.05, prof=_prof())
    assert decisions[0]["rows_note"] == note
    assert "rows: 305 of 320 rows were used" in engine._results_text({}, decisions)
