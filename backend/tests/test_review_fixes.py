"""The fixes from the expert-and-student review: whole-number measurements are not counts, a rate on the dashboard is a
share (not a row count), identifiers are left out of LASDA's summaries, and an ID shows as an ID in the report."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import dashboard, report, selection  # noqa: E402


def col(name, mean, n_unique=50, mn=0, mx=100, **kw):
    return {"name": name, "kind": "integer", "n_unique": n_unique, "mean": mean, "sd": 10, "min": mn, "max": mx, "integer": True, **kw}


def test_whole_number_measurements_are_continuous_and_counts_stay_counts():
    prof = {"datasets": [{"rows": 320, "columns": [
        col("exam_score", 64.8), col("age", 41), col("income", 52000, mx=200000), col("study_hours_week", 12, mx=40),
        col("visits", 3.1, n_unique=14, mx=20), col("n_children", 1.4, n_unique=11, mx=12), col("num_orders", 45, mx=300),
        col("x", 6.5, n_unique=25, mx=30)]}]}
    facts = selection.variable_facts(prof)
    assert {k: facts[k]["type"] for k in facts} == {"exam_score": "continuous", "age": "continuous", "income": "continuous",
                                                     "study_hours_week": "continuous", "visits": "count", "n_children": "count",
                                                     "num_orders": "count", "x": "count"}


def _dash_prof():
    return {"datasets": [{"dataset": "analysis_data", "rows": 320, "columns": [
        {"name": "passed", "kind": "categorical", "n_unique": 2, "top_values": {"yes": 250, "no": 70}},
        {"name": "gender", "kind": "categorical", "n_unique": 3, "top_values": {"Female": 166, "Male": 141, "Non-binary": 13}},
        {"name": "exam_score", "kind": "numeric", "n_unique": 60, "mean": 64.8, "sd": 11, "min": 30, "max": 100}]}]}


def test_a_rate_on_the_dashboard_is_a_share_not_a_row_count():
    raw = {"title": "t", "kpis": [{"label": "Overall Pass Rate", "column": "passed", "agg": "count"},
                                  {"label": "Women", "column": "gender", "agg": "share", "value": "female"},
                                  {"label": "Average score", "column": "exam_score", "agg": "mean"}],
           "charts": [{"title": "Pass rate by gender", "type": "bar", "x": "gender", "y": "passed", "agg": "count"},
                      {"title": "Share passing", "type": "bar", "x": "gender", "y": "passed", "agg": "share", "value": "yes"}]}
    plan, _ = dashboard.normalize_plan(raw, _dash_prof())
    assert plan["kpis"][0] == {"label": "Overall Pass Rate", "column": "passed", "agg": "share", "value": "yes"}
    assert plan["kpis"][1]["value"] == "Female" and plan["kpis"][2]["agg"] == "mean"
    assert [(c["y"], c["agg"], c.get("value")) for c in plan["charts"]] == [("passed", "share", "yes"), ("passed", "share", "yes")]
    js = dashboard.BUILDER.read_text()
    assert 'if (how === "share")' in js and "k.value" in js and "c.value" in js


def test_identifiers_are_left_out_of_summaries_unless_kept():
    src = (Path(__file__).resolve().parent.parent / "lasda_core" / "library" / "lasda_tests.py").read_text()
    g = {"save_table": lambda *a, **k: None, "save_figure": lambda *a, **k: None, "plt": None}
    exec(src, g)
    d = pd.DataFrame({"student_id": range(1001, 1101), "Score": range(100), "group": ["a", "b"] * 50})
    assert g["_is_id"](d, "student_id") and not g["_is_id"](d, "Score")
    tables = {}
    g["save_table"] = lambda df, name: tables.setdefault(name, df)
    try:
        g["lasda_describe"]("D1", d, ["student_id", "Score"])
    except Exception:
        pass
    first = next(iter(tables.values()))
    assert "student_id" not in set(first["variable"]) and "Score" in set(first["variable"])
    tables.clear()
    try:
        g["lasda_describe"]("D2", d, ["student_id", "Score"], keep_ids=True)
    except Exception:
        pass
    assert "student_id" in set(next(iter(tables.values()))["variable"])


def test_an_id_shows_as_an_id_in_the_report():
    idc = {"name": "student_id", "kind": "numeric", "missing_pct": 0.0, "mean": 1160.5, "sd": 92.5, "min": 1001, "max": 1320, "n_unique": 320}
    assert report._variable_row(idc, 320) == ["student_id", "ID", "0.0", "", "", "", ""]
    score = dict(idc, name="exam_score", n_unique=60, mean=64.8)
    assert report._variable_row(score, 320)[1] == "numeric"
