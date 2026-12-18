"""Descriptive, explore and model-check functions of the LASDA library on simulated data with known patterns."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import codegen, env_manager  # noqa: E402


def patterned(n=450, seed=5):
    rng = np.random.default_rng(seed)
    seg = rng.integers(0, 3, n)                                   # three planted segments
    centres = np.array([[0, 0, 0], [4, 4, 0], [0, 4, 4]])
    X = centres[seg] + rng.normal(0, 0.6, (n, 3))
    d = pd.DataFrame(X, columns=["a", "b", "c"])
    d["driver_big"] = rng.normal(0, 1, n)
    d["driver_small"] = rng.normal(0, 1, n)
    d["noise1"], d["noise2"] = rng.normal(0, 1, n), rng.normal(0, 1, n)
    d["outcome"] = 2 * d.driver_big + 0.5 * d.driver_small + rng.normal(0, 1, n)
    d["hetero"] = 1 + d.driver_big + rng.normal(0, 1, n) * np.exp(1.2 * d.driver_big)   # unequal variance
    d["visits"] = rng.negative_binomial(2, 0.2, n)                                      # overdispersed count
    d["group"] = rng.choice(["x", "y"], n)
    d["month"] = pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    d.loc[:4, "noise1"] = 40                                                             # five planted anomalies
    return d


BODY = {
    "python": '''analysis_data = pd.read_csv(DATA_DIR / "p.csv")
lasda_describe("D1", analysis_data, ["outcome", "group", "a"], group_by="group", time_var="month")
lasda_explore("E1", "segments", analysis_data, ["a", "b", "c"])
lasda_explore("E2", "associations", analysis_data, ["outcome", "driver_big", "driver_small", "noise1", "noise2", "group"])
lasda_explore("E3", "anomalies", analysis_data, ["noise1", "noise2", "a"])
lasda_explore("E4", "drivers", analysis_data, ["driver_big", "driver_small", "noise2"], outcome="outcome")
lasda_test("H1", "ols", analysis_data, outcome="hetero", predictors=["driver_big"])
lasda_test("H2", "poisson", analysis_data, outcome="visits", predictors=["driver_big"])
''',
    "r": '''analysis_data <- read.csv(file.path(DATA_DIR, "p.csv"), stringsAsFactors = FALSE)
lasda_describe("D1", analysis_data, c("outcome", "group", "a"), group_by = "group", time_var = "month")
lasda_explore("E1", "segments", analysis_data, c("a", "b", "c"))
lasda_explore("E2", "associations", analysis_data, c("outcome", "driver_big", "driver_small", "noise1", "noise2", "group"))
lasda_explore("E3", "anomalies", analysis_data, c("noise1", "noise2", "a"))
lasda_explore("E4", "drivers", analysis_data, c("driver_big", "driver_small", "noise2"), outcome = "outcome")
lasda_test("H1", "ols", analysis_data, outcome = "hetero", predictors = c("driver_big"))
lasda_test("H2", "poisson", analysis_data, outcome = "visits", predictors = c("driver_big"))
'''}


def run(tmp_path, language, tool):
    patterned().to_csv(tmp_path / "p.csv", index=False)
    work = tmp_path / language
    work.mkdir()
    codegen.install_library(work, language)
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(codegen.header(language, {"folder": str(tmp_path), "datasets": []}, "t", 42, 0.05) + BODY[language])
    cmd = [tool, script.name] if language == "python" else [tool, "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return work / "output" / "tables"


def check(t):
    for name in ("d1_table1", "d1_by_group", "d1_trend", "e1_segments", "e2_associations", "e3_anomalies", "e4_drivers",
                 "h1_checks", "h2_checks"):
        assert (t / f"{name}.csv").exists(), name
    seg = pd.read_csv(t / "e1_segments.csv")
    assert len(seg) == 3                                                      # the three planted segments
    assoc = pd.read_csv(t / "e2_associations.csv")
    confirmed = {frozenset(x) for x in assoc[assoc.confirmed.astype(str).str.lower() == "true"][["variable_1", "variable_2"]].values}
    assert frozenset({"outcome", "driver_big"}) in confirmed                   # the real pattern holds in both halves
    assert frozenset({"noise1", "noise2"}) not in confirmed                     # noise does not
    drv = pd.read_csv(t / "e4_drivers.csv")
    assert list(drv.driver[:2]) == ["driver_big", "driver_small"]              # right order of importance
    anom = pd.read_csv(t / "e3_anomalies.csv").set_index("variable")
    assert anom.loc["noise1", "n_unusual"] >= 5
    h1 = pd.read_csv(t / "h1_checks.csv")
    assert (h1.result[h1.check.str.contains("Equal variance")] == "Check").all()   # unequal variance found
    h2 = pd.read_csv(t / "h2_checks.csv")
    assert (h2.result[h2.check.str.contains("Overdispersion")] == "Check").all()   # overdispersion found


def test_python_explore(tmp_path):
    pytest.importorskip("statsmodels")
    check(run(tmp_path, "python", sys.executable))


@pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed")
def test_r_explore(tmp_path):
    check(run(tmp_path, "r", env_manager.rscript_path()))
