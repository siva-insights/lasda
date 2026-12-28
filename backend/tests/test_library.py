"""The LASDA test library on simulated data with known effects: every model must recover the planted effect."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import codegen, engine, env_manager  # noqa: E402


def simulated(n=600, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x": rng.normal(0, 1, n), "z": rng.normal(0, 1, n), "noise": rng.normal(0, 1, n),
                      "group": rng.choice(["a", "b"], n), "region": rng.choice(["north", "south", "east"], n),
                      "school": rng.integers(0, 30, n)})
    g = (d.group == "b").astype(float)
    d["y"] = 0.5 * d.x + 0.3 * d.z + 0.6 * g + rng.normal(0, 1, n) + np.repeat(rng.normal(0, 0.5, 30), n // 30 + 1)[d.school]
    d["y_inter"] = 0.2 * d.x + 0.6 * d.x * g + rng.normal(0, 1, n)
    d["buy"] = (rng.random(n) < 1 / (1 + np.exp(-(0.9 * d.x)))).astype(int)
    d["choice"] = np.where(rng.random(n) < np.where(d.group == "b", 0.6, 0.35), "yes", "no")
    d["visits"] = rng.poisson(np.exp(0.5 + 0.4 * d.x))
    d["rating"] = pd.cut(0.9 * d.x + rng.logistic(0, 1, n), [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf], labels=[1, 2, 3, 4, 5]).astype(int)
    d["score_pre"] = rng.normal(50, 10, n)
    d["score_post"] = d.score_pre + rng.normal(2, 5, n)
    d["m"] = 0.7 * d.x + rng.normal(0, 1, n)
    d["y_med"] = 0.6 * d.m + 0.1 * d.x + rng.normal(0, 1, n)
    d["y_region"] = d.region.map({"north": 0.0, "south": 0.5, "east": 1.0}) + rng.normal(0, 1, n)
    # Four groups where the first comparison (cs vs bio) is nothing and another (psy) is real: the overall test decides
    d["major"] = rng.choice(["bio", "cs", "eco", "psy"], n)
    d["y_major"] = d.major.map({"bio": 0.0, "cs": 0.0, "eco": 0.0, "psy": -0.6}) + 0.3 * d.z + rng.normal(0, 1, n)
    d["pass_major"] = np.where(rng.random(n) < np.where(d.major == "psy", 0.35, 0.65), "yes", "no")
    return d


CASES = [  # (id, call, expected sign or None, should be significant)
    ("H1", 'model="ols", outcome="y", predictors=["x"], controls=["z"]', 1, True),
    ("H2", 'model="ols", outcome="y", predictors=["noise"]', None, False),
    ("H3", 'model="ols", outcome="y_inter", predictors=["x"], moderator="group"', 1, True),
    ("H4", 'model="logit", outcome="buy", predictors=["x"]', 1, True),
    ("H5", 'model="ttest", outcome="y", predictors=["group"]', 1, True),
    ("H6", 'model="anova", outcome="y_region", predictors=["region"]', 1, True),
    ("H7", 'model="chisq", outcome="choice", predictors=["group"]', 1, True),
    ("H8", 'model="correlation", outcome="y", predictors=["x"]', 1, True),
    ("H9", 'model="poisson", outcome="visits", predictors=["x"]', 1, True),
    ("H10", 'model="negbin", outcome="visits", predictors=["x"]', 1, True),
    ("H11", 'model="ordinal", outcome="rating", predictors=["x"]', 1, True),
    ("H12", 'model="paired_ttest", outcome="score_pre", second="score_post"', 1, True),
    ("H13", 'model="mixed", outcome="y", predictors=["x"], cluster="school"', 1, True),
    ("H14", 'model="mediation", outcome="y_med", predictors=["x"], mediator="m"', 1, True),
    ("H15", 'model="mannwhitney", outcome="y", predictors=["group"]', 1, True),
    ("H16", 'model="kruskal", outcome="y_region", predictors=["region"]', 1, True),
    ("H17", 'model="spearman", outcome="y", predictors=["x"]', 1, True),
    ("H18", 'model="ols", outcome="y", predictors=["x"], controls=["z"], cluster="school"', 1, True),
    ("H19", 'model="ols", outcome="y_major", predictors=["major"], controls=["z"]', None, True),
    ("H20", 'model="logit", outcome="pass_major", predictors=["major"]', None, True),
]
ROBUST = '["robust_se", "controls", "nonparametric", "outliers"]'


def _run_library(tmp_path, language, tool):
    data = simulated()
    data.to_csv(tmp_path / "sim.csv", index=False)
    prof = {"folder": str(tmp_path), "datasets": []}
    head = codegen.header(language, prof, "test", 42, 0.05)
    if language == "python":
        body = 'analysis_data = pd.read_csv(DATA_DIR / "sim.csv")\n' + "".join(
            f'lasda_test("{hid}", data=analysis_data, robustness={ROBUST}, {call})\n' for hid, call, *_ in CASES)
    else:
        def r_call(call):
            return (call.replace("=", " = ").replace("[", "c(").replace("]", ")"))
        body = 'analysis_data <- read.csv(file.path(DATA_DIR, "sim.csv"), stringsAsFactors = FALSE)\n' + "".join(
            f'lasda_test("{hid}", data = analysis_data, robustness = {ROBUST.replace("[", "c(").replace("]", ")")}, {r_call(call)})\n'
            for hid, call, *_ in CASES)
    work = tmp_path / language
    work.mkdir()
    codegen.install_library(work, language)
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(head + body, encoding="utf-8")
    cmd = [tool, script.name] if language == "python" else [tool, "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return codegen.read_results(work), work


def _check(results, work):
    plan = engine.normalize_plan({"hypotheses": [{"id": hid, "statement": "", "dependent_variable": "y",
                                                  "expected_direction": "positive" if sign else "difference"}
                                                 for hid, _, sign, _ in CASES]})
    decisions = {d["id"]: d for d in engine.decide(plan, results, 0.05)}
    problems = []
    for hid, call, sign, sig in CASES:
        d = decisions[hid]
        boot = d["p_value"] is None and d["ci_lower"] is not None and d["ci_upper"] is not None   # mediation: a bootstrap CI
        if (d["p_value"] is None and not boot) or d["estimate"] is None:
            problems.append(f"{hid} {call}: no main result")
            continue
        if sig != ((not d["ci_lower"] <= 0 <= d["ci_upper"]) if boot else d["p_value"] < 0.05):
            problems.append(f"{hid} {call}: p = {d['p_value']}, CI [{d['ci_lower']}, {d['ci_upper']}]")
        if sign and d["estimate"] * sign <= 0:
            problems.append(f"{hid} {call}: estimate {d['estimate']:.4g} has the wrong sign")
    assert not problems, "\n".join(problems)
    assert decisions["H1"]["robust_total"] >= 3 and decisions["H1"]["robust_holds"] >= 3   # HC3, no controls, outliers
    assert (work / "output" / "tables" / "h1_model.csv").exists() and (work / "output" / "figures" / "h1_plot.png").exists()


def test_python_library(tmp_path):
    pytest.importorskip("statsmodels")
    results, work = _run_library(tmp_path, "python", sys.executable)
    _check(results, work)


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_r_library(tmp_path):
    results, work = _run_library(tmp_path, "r", env_manager.rscript_path())
    _check(results, work)
