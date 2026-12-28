"""Mediation, moderation and moderated mediation (Hayes' PROCESS models) in the LASDA library, Python and R.

The point estimates are checked against pyprocessmacro (an open-source implementation of PROCESS) on the same data:
the reference values below were computed with it. Bootstrap intervals differ by their random draws, so only their
shape is checked. Python and R must give the same estimates."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import engine, process_models, selection, spss, wording  # noqa: E402

LIB = Path(__file__).resolve().parent.parent / "lasda_core" / "library"


def _data():
    rng = np.random.default_rng(7)
    n = 500
    x, w, z, c1 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    m1 = 0.5 * x + 0.3 * w + 0.4 * x * w + 0.2 * c1 + rng.normal(size=n)
    m2 = 0.4 * x + 0.5 * m1 + 0.2 * z + rng.normal(size=n)
    y = 0.3 * x + 0.6 * m1 + 0.4 * m2 + 0.3 * m1 * w + 0.2 * x * z + 0.1 * c1 + rng.normal(size=n)
    return pd.DataFrame(dict(x=x, w=w, z=z, c1=c1, m1=m1, m2=m2, y=y))


def _lib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rec = []
    g = {"plt": plt, "save_figure": lambda *a, **k: None, "save_table": lambda t, name: rec.append(("table", name, t)),
         "record_result": lambda *a, **k: rec.append(("result", a, k)), "record_robustness": lambda *a, **k: rec.append(("rob", a, k)),
         "SEED": 1, "ALPHA": 0.05}
    exec((LIB / "lasda_tests.py").read_text(), g)
    return g, rec


PW, PZ = [-0.95951, -0.01623, 0.92705], [-1.077832, -0.022762, 1.032308]   # pyprocessmacro's probe values (mean +- 1 SD)


def _indirect(r, w="", z=""):
    e = r["effects"]
    e = e[(e.effect == "indirect") & e.W.str.contains(w, regex=False) & e.Z.str.contains(z, regex=False)]
    return e.estimate.values


def test_point_estimates_match_pyprocessmacro():
    g, _ = _lib()
    df = _data()
    run = lambda spec: g["_process"](df, "y", "x", ["c1"], {**spec, "probes": {"W": PW, "Z": PZ}}, boot=200, seed=1)   # noqa: E731
    t = run({"model": 1, "W": "w"})["table"]
    assert t[t.term == "x x w"].estimate.values[0] == pytest.approx(0.483079, abs=1e-6)
    t = run({"model": 3, "W": "w", "Z": "z"})["table"]
    assert t[t.term == "x x w x z"].estimate.values[0] == pytest.approx(0.151282, abs=1e-6)
    assert _indirect(run({"model": 4, "mediators": ["m1", "m2"]})) == pytest.approx([0.332409, 0.292331], abs=1e-6)
    assert _indirect(run({"model": 6, "mediators": ["m1", "m2"]})) == pytest.approx([0.332409, 0.104241, 0.188089], abs=1e-6)
    assert _indirect(run({"model": 7, "mediators": ["m1"], "W": "w"})) == pytest.approx([0.094379, 0.405273, 0.716168], abs=2e-6)
    assert _indirect(run({"model": 14, "mediators": ["m1"], "W": "w"})) == pytest.approx([0.215893, 0.400615, 0.585338], abs=1e-6)
    assert _indirect(run({"model": 21, "mediators": ["m1"], "W": "w", "Z": "z"}), "0.9271", "1.032") == pytest.approx([0.834379], abs=1e-6)
    assert _indirect(run({"model": 58, "mediators": ["m1"], "W": "w"})) == pytest.approx([0.046664, 0.371828, 0.960036], abs=1e-6)
    assert _indirect(run({"model": 59, "mediators": ["m1"], "W": "w"})) == pytest.approx([0.046578, 0.369469, 0.952346], abs=1e-6)
    assert _indirect(run({"model": 75, "mediators": ["m1"], "W": "w", "Z": "z"}), "0.9271", "1.032") == pytest.approx([1.108882], abs=1e-6)


def test_every_model_is_recognised_and_the_two_tables_agree():
    g, _ = _lib()
    assert g["PROCESS_MODELS"] == process_models.PROCESS_MODELS
    r_src = (LIB / "lasda_tests.R").read_text()
    for n in process_models.PROCESS_MODELS:
        assert f'"{n}" = c(' in r_src
    for n, (order, wp, zp, tp) in process_models.PROCESS_MODELS.items():
        meds = ([] if order == "none" else ["m1", "m2", "m3", "m4"] if order == "two_chains" else ["m1", "m2", "m3"]
                if order in ("into_last", "from_first") else ["m1", "m2"] if order == "serial" else ["m1"])
        h = process_models.from_number(n, {"independent_variables": ["x"], "dependent_variable": "y", "mediators": meds,
                                           "moderator": "w" if wp else "", "moderator2": "z" if zp else ""})
        assert process_models.spec(h)["model"] == n
        s = g["_p_spec"]({"model": n, "mediators": meds, "W": "w" if wp else None, "Z": "z" if zp else None}, "x", "y")
        assert s["model"] == n


def test_groups_yes_no_outcome_jn_and_clear_errors():
    g, _ = _lib()
    df = _data()
    rng = np.random.default_rng(3)
    df["grp"] = rng.choice(["A", "B", "C"], len(df))
    df["team"] = rng.choice(["red", "blue"], len(df))
    df["passed"] = np.where(df.y + rng.normal(size=len(df)) > 0.5, "yes", "no")
    r = g["_process"](df, "y", "grp", [], {"mediators": ["m1"], "W": "team", "W_paths": "a"}, boot=100)
    assert r["model_number"] == 7 and "index of moderated mediation (team)" in r["term"] and r["p_value"] is None
    r = g["_process"](df, "y", "x", [], {"W": "grp"}, boot=0)
    assert r["model_number"] == 1 and "Overall test of the 2 interaction terms" in r["note"]
    r = g["_process"](df, "passed", "x", ["c1"], {"model": 14, "mediators": ["m1"], "W": "w"}, boot=200)
    assert r["logit"] and r["draws"] == 200 and r["ci_lower"] < r["estimate"] < r["ci_upper"]
    r = g["_process"](df, "y", "x", [], {"W": "w"}, boot=0)
    assert "Johnson-Neyman" in r["note"]
    r = g["_process"](df, "y", "x", [], {"mediators": ["m1", "m2"], "order": "serial", "W": "w", "W_paths": "X->m2"}, boot=50)
    assert r["model_number"] is None and r["test"].startswith("Mediation and moderation model (own paths)")
    for bad, msg in [({"model": 7, "mediators": ["m1"]}, "needs a moderator"), ({"model": 4}, "needs at least one mediator"),
                     ({"mediators": ["m1"], "W": "w", "W_paths": "m1->m2"}, "cannot moderate"), ({"model": 50, "mediators": ["m1"]}, "not one of")]:
        with pytest.raises(ValueError, match=msg):
            g["_process"](df, "y", "x", [], bad, boot=10)


def test_lasda_test_records_the_decision_effects_and_checks():
    g, rec = _lib()
    df = _data()
    g["lasda_test"]("H1", "process", df, "y", ["x"], controls=["c1"], moderator="w",
                    process={"mediators": ["m1"], "W_paths": "a", "boot": 300}, robustness=["controls", "robust_se"])
    results = [r for r in rec if r[0] == "result"]
    assert results[0][1][1].startswith("PROCESS model 7 (index of moderated mediation")
    assert results[0][2]["p_value"] is None and results[0][2]["ci_lower"] > 0
    assert any("indirect: x -> m1 -> y" in r[1][1] for r in results[1:])
    assert {r[1] for r in rec if r[0] == "table"} >= {"h1_effects", "h1_model", "h1_checks"}
    assert [r[1][1] for r in rec if r[0] == "rob"] == ["Without control variables"]   # HC3 does not change a bootstrap CI
    rec.clear()
    g["lasda_test"]("H2", "mediation", df, "y", ["x"], mediator="m1")   # an analysis script from before still runs
    assert [r for r in rec if r[0] == "result"][0][1][1].startswith("PROCESS model 4 (indirect effect")


@pytest.mark.skipif(not shutil.which("Rscript"), reason="R is not installed")
def test_r_gives_the_same_estimates_as_python(tmp_path):
    g, _ = _lib()
    df = _data()
    df.to_csv(tmp_path / "d.csv", index=False)
    cases = [("m7", {"model": 7, "mediators": ["m1"], "W": "w"}, 'list(model = 7, mediators = c("m1"), W = "w")'),
             ("m6", {"model": 6, "mediators": ["m1", "m2"]}, 'list(model = 6, mediators = c("m1", "m2"))'),
             ("m75", {"model": 75, "mediators": ["m1"], "W": "w", "Z": "z"}, 'list(model = 75, mediators = c("m1"), W = "w", Z = "z")'),
             ("m3", {"model": 3, "W": "w", "Z": "z"}, 'list(model = 3, W = "w", Z = "z")'),
             ("m92", {"model": 92, "mediators": ["m1", "m2"], "W": "w"}, 'list(model = 92, mediators = c("m1", "m2"), W = "w")')]
    script = tmp_path / "t.R"
    script.write_text(f'''ALPHA <- 0.05; SEED <- 1
save_figure <- function(...) invisible(NULL)
source("{(LIB / "lasda_tests.R").as_posix()}")
df <- read.csv("{(tmp_path / "d.csv").as_posix()}")
''' + "\n".join(f'e <- .lasda_process(df, "y", "x", c("c1"), {r}, boot = 20)$effects; cat("{k}", sprintf("%.10f", e$estimate), "\\n")'
                    for k, _, r in cases))
    out = subprocess.run(["Rscript", str(script)], capture_output=True, text=True, timeout=180)
    got = {ln.split()[0]: [float(v) for v in ln.split()[1:]] for ln in out.stdout.strip().splitlines()}
    assert len(got) == len(cases), out.stderr
    for k, spec, _ in cases:
        py = g["_process"](df, "y", "x", ["c1"], spec, boot=20)["effects"].estimate.values
        assert got[k] == pytest.approx(list(py), abs=1e-8), k


# ---------- the plan: model choice, library call, checks ----------

FACTS = {"y": {"type": "continuous"}, "x": {"type": "continuous"}, "w": {"type": "continuous"}, "m1": {"type": "continuous"},
         "m2": {"type": "continuous"}, "visits": {"type": "count", "overdispersed": False}, "passed": {"type": "binary"},
         "grp": {"type": "categorical"}}


def _h(**kw):
    return {"id": "H1", "statement": "", "dependent_variable": "y", "independent_variables": ["x"], "controls": [], **kw}


def test_model_choice_and_the_library_call():
    pick = selection.choose(_h(mediators=["m1"], moderator="w", moderator_paths="a"), FACTS)
    assert pick["model"] == "process" and pick["model_label"] == "PROCESS model 7 (Hayes)"
    assert selection.choose(_h(moderator="w"), FACTS)["model_label"] == "PROCESS model 1 (Hayes)"
    assert selection.choose(_h(dependent_variable="visits", moderator="w"), FACTS)["model"] == "poisson"   # counts keep their model
    assert selection.choose(_h(dependent_variable="passed", mediators=["m1"]), FACTS)["model"] == "process"
    assert selection.choose(_h(mediators=["grp"]), FACTS)["model"] == "custom"
    assert selection.choose(_h(mediators=["m1", "m2"], mediator_order="serial", moderator="w", moderator_paths="d"), FACTS)["model_label"] == "PROCESS model 91 (Hayes)"
    plan = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "y", "independent_variables": ["x"], "mediators": ["m1", "m2"],
                                                  "mediator_order": "in series", "moderator": "w", "moderator_paths": "X->M, M->Y"}]})
    h = {**plan["hypotheses"][0], "model": "process"}
    assert h["mediator_order"] == "serial" and h["moderator_paths"] == "X->M M->Y"
    py = engine.library_call(h, "python", [])
    assert "moderator='w', mediator=None" in py and "process={'mediators': ['m1', 'm2'], 'links': [['m1', 'm2']], 'W_paths': 'X->M M->Y'}" in py
    r = engine.library_call(h, "r", [])
    assert 'process = list(mediators = c("m1", "m2"), links = list(c("m1", "m2")), W_paths = "X->M M->Y")' in r
    named = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "y", "independent_variables": ["x"], "mediators": "m1",
                                                   "moderator": "w", "process_model": "PROCESS model 14"}]})["hypotheses"][0]
    assert named["process_model"] == 14 and named["moderator_paths"] == "b" and named["mediator"] == "m1"
    assert "PROCESS y=y /x=x /m=m1 /w=w /model=14" in spss._hypothesis({**named, "model": "process"}, {}, 0.05)


def test_bootstrap_decisions_and_plan_wording():
    d = engine.decide({"hypotheses": [_h(expected_direction="positive")]},
                      [{"hypothesis_id": "H1", "test": "PROCESS model 4: indirect effect", "estimate": 0.3, "p_value": None,
                        "ci_lower": 0.1, "ci_upper": 0.5, "n": 500}], 0.05)
    assert d[0]["decision"] == "Supported"
    d = engine.decide({"hypotheses": [_h(expected_direction="positive")]},
                      [{"hypothesis_id": "H1", "test": "x", "estimate": 0.1, "p_value": None, "ci_lower": -0.1, "ci_upper": 0.3, "n": 500}], 0.05)
    assert d[0]["decision"] == "Not supported"
    prof = {"datasets": [{"dataset": "d", "rows": 500, "columns": [
        {"name": n, "kind": "numeric", "n_unique": 400, "mean": 0, "sd": 1, "min": -3, "max": 3} for n in ("y", "x", "w", "m1", "m2")]}]}
    plan = {"hypotheses": [{**_h(statement="X raises Y through m1 and then m2", mediators=["m1", "m2"], mediator_order="parallel"), "enabled": True},
                           {**_h(id="H2", statement="Test it with PROCESS model 58", mediators=["m1"], moderator="w"), "enabled": True}],
            "corrections": []}
    warnings = wording.check(plan, prof, "", "", fix=True)
    assert plan["hypotheses"][0]["mediator_order"] == "serial"
    assert plan["hypotheses"][1]["moderator_paths"] == "a b" and plan["hypotheses"][1]["process_model"] == 58
    assert len(plan["corrections"]) == 2 and not [w for w in warnings if "PROCESS model 58 needs" in w]


def test_a_perfectly_predicted_outcome_is_explained_not_replaced():
    g, _ = _lib()
    df = _data()
    df["passed"] = np.where(df.m1 > 0, "yes", "no")          # computed from the mediator
    df["gender"] = np.random.default_rng(5).choice(["Female", "Male", "Non-binary"], len(df))
    for spec in ({"mediators": ["m1"]}, {"model": 7, "mediators": ["m1"], "W": "gender"}):
        with pytest.raises(ValueError, match=r"Cannot be tested: passed is perfectly predicted by m1 \(every case with m1 above .* has passed = yes"):
            g["_process"](df, "passed", "x", [], spec, boot=10)
    d = engine.decide({"hypotheses": [_h(expected_direction="positive", test="PROCESS model 4")]}, [], 0.05, failed={"H1": "Cannot be tested: passed is perfectly predicted by m1. More."})
    assert d[0]["decision"] == "Not analysed: passed is perfectly predicted by m1."
