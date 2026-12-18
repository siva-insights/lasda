"""lasda_predict on simulated data with known answers: real signal beats the baseline, noise does not, a planted
leak and an ID column are caught, a time split trains on the past only, and every output is written."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import codegen, env_manager  # noqa: E402

pytest.importorskip("sklearn")


def simulated(n=800, seed=11):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n), "x3": rng.normal(0, 1, n),
                      "region": rng.choice(["north", "south", "east"], n), "customer_id": np.arange(1, n + 1)})
    d["spend"] = 3 * d.x1 + 1.5 * (d.x2 > 0) + np.where(d.region == "south", 2, 0) + rng.normal(0, 1, n)
    d["churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(1.5 * d.x1 - d.x2))), "yes", "no")
    d["noise_y"] = rng.normal(0, 1, n)
    d["refund"] = np.where(d.churn == "yes", rng.random(n) < 0.97, rng.random(n) < 0.01)   # a noisy leak: after churn
    d["spend_total"] = d.spend * 1.0001 + 0.001                      # a planted leak: the outcome under another name
    d["tier"] = np.where(d.x1 > 0.5, "gold", np.where(d.x1 > -0.5, "silver", "bronze"))
    d["date"] = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    d.loc[rng.choice(n, 40, replace=False), "x3"] = np.nan          # missing values are imputed inside the folds
    return d


CALLS = [("P1", "spend", ["x1", "x2", "x3", "region"], None), ("P2", "churn", ["x1", "x2", "x3", "region"], None),
         ("P3", "noise_y", ["x1", "x2", "x3", "region"], None), ("P4", "spend", ["x1", "x2", "spend_total", "customer_id"], None),
         ("P5", "spend", ["x1", "x2", "region"], "date"), ("P6", "tier", ["x1", "x2", "x3"], None),
         ("P7", "churn", ["x1", "x2", "region", "refund"], "date")]


def body(language):
    if language == "python":
        return 'analysis_data = pd.read_csv(DATA_DIR / "s.csv")\n' + "".join(
            f'lasda_predict("{i}", analysis_data, "{y}", {x!r}, time_var={t!r})\n' for i, y, x, t in CALLS)
    vec = lambda x: "c(" + ", ".join(f'"{v}"' for v in x) + ")"   # noqa: E731
    return 'analysis_data <- read.csv(file.path(DATA_DIR, "s.csv"), stringsAsFactors = FALSE)\n' + "".join(
        f'lasda_predict("{i}", analysis_data, "{y}", {vec(x)}, time_var = {chr(34) + t + chr(34) if t else "NULL"})\n'
        for i, y, x, t in CALLS)


def _r_ready():
    rs = env_manager.rscript_path()
    return bool(rs) and subprocess.run([rs, "-e", "library(glmnet); library(ranger)"], capture_output=True).returncode == 0


LANGS = ["python", pytest.param("r", marks=pytest.mark.skipif(not _r_ready(), reason="R with glmnet and ranger not installed"))]


@pytest.fixture(scope="module", params=LANGS)
def tables(request, tmp_path_factory):
    language = request.param
    tmp = tmp_path_factory.mktemp("predict_" + language)
    simulated().to_csv(tmp / "s.csv", index=False)
    work = tmp / language
    work.mkdir()
    codegen.install_library(work, language)
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(codegen.header(language, {"folder": str(tmp), "datasets": []}, "t", 42, 0.05) + body(language))
    cmd = [sys.executable, script.name] if language == "python" else \
        [env_manager.rscript_path(), "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return work / "output"


def t(out, name):
    return pd.read_csv(out / "tables" / f"{name}.csv")


def check_row(out, item, words):
    c = t(out, f"{item}_checks")
    return c[c.check.str.contains(words)].iloc[0]


def test_outputs_written(tables):
    for i in range(1, 8):
        for name in ("models", "test", "checks", "importance"):
            assert (tables / "tables" / f"p{i}_{name}.csv").exists(), f"p{i}_{name}"
        assert (tables / "figures" / f"p{i}_importance.png").exists()
        assert (tables / "figures" / f"p{i}_fit.png").exists()


def test_regression_signal(tables):
    test = t(tables, "p1_test").set_index("metric")
    assert test.loc["R2", "chosen_model"] > 0.7                            # strong planted signal is found
    assert test.loc["RMSE gain over baseline", "ci_upper"] < 0             # and beats the baseline reliably
    assert check_row(tables, "p1", "beats the baseline").result == "OK"
    imp = t(tables, "p1_importance")
    assert imp.predictor.iloc[0] == "x1"                                    # the biggest driver ranks first
    assert imp.set_index("predictor").loc["x3", "importance"] < 0.1        # pure noise matters little


def test_classification_signal(tables):
    test = t(tables, "p2_test").set_index("metric")
    assert 0.7 < test.loc["AUC", "chosen_model"] < 0.95
    assert test.loc["AUC", "baseline"] == pytest.approx(0.5)
    assert test.loc["AUC gain over baseline", "ci_lower"] > 0
    imp = t(tables, "p2_importance").predictor.tolist()
    assert set(imp[:2]) == {"x1", "x2"}


def test_noise_does_not_beat_baseline(tables):
    assert check_row(tables, "p3", "beats the baseline").result == "Check"
    assert check_row(tables, "p4", "beats the baseline").result == "Check"     # a perfect score from a leak is not trusted


def test_leak_and_id_caught(tables):
    assert check_row(tables, "p4", "almost perfectly").result == "Check"
    assert "spend_total" in check_row(tables, "p4", "almost perfectly").advice
    assert check_row(tables, "p4", "contain the outcome").result == "Check"
    assert check_row(tables, "p4", "ID-like").result == "Check"
    assert check_row(tables, "p1", "almost perfectly").result == "OK"     # no false alarm on clean predictors


def test_noisy_leak_caught(tables):
    assert check_row(tables, "p7", "rests on one predictor").result == "Check"
    assert check_row(tables, "p7", "beats the baseline").result == "Check"
    assert check_row(tables, "p2", "rests on one predictor").result == "OK"     # an honest model is not accused


def test_time_split(tables):
    test = t(tables, "p5_test")
    assert "latest 20%" in test.test_set.iloc[0]
    assert test.n_test.iloc[0] == 160


def test_multiclass_and_model_choice(tables):
    test = t(tables, "p6_test").set_index("metric")
    assert test.loc["accuracy", "chosen_model"] > test.loc["accuracy", "baseline"] + 0.3
    models = t(tables, "p1_models")
    assert models.chosen.astype(str).str.lower().eq("true").sum() == 1     # one model chosen
    assert str(models.chosen.iloc[0]).lower() == "false"                   # never the baseline


def series():
    rng = np.random.default_rng(4)
    n = 96
    months = pd.date_range("2017-01-01", periods=n, freq="MS")
    y = 100 + 1.5 * np.arange(n) + 15 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 4, n)
    rows = []   # transaction level: four sales a month on random days, summing to the monthly value
    for t, v in zip(months, y):
        for part in rng.dirichlet(np.ones(4)) * v:
            rows.append({"date": (t + pd.Timedelta(days=int(rng.integers(0, 27)))).strftime("%Y-%m-%d"), "sales": part})
    walk = pd.DataFrame({"week": pd.date_range("2020-01-06", periods=150, freq="W-MON").strftime("%Y-%m-%d"),
                         "price": np.cumsum(rng.normal(0, 1, 150)) + 50})
    return pd.DataFrame(rows), walk


FC_BODY = {
    "python": '''sales = pd.read_csv(DATA_DIR / "sales.csv")
lasda_forecast("F1", sales, "sales", "date")
walk = pd.read_csv(DATA_DIR / "walk.csv")
lasda_forecast("F2", walk, "price", "week", horizon=8, agg="mean")
''',
    "r": '''sales <- read.csv(file.path(DATA_DIR, "sales.csv"))
lasda_forecast("F1", sales, "sales", "date")
walk <- read.csv(file.path(DATA_DIR, "walk.csv"))
lasda_forecast("F2", walk, "price", "week", horizon = 8, agg = "mean")
'''}
FC_LANGS = ["python", pytest.param("r", marks=pytest.mark.skipif(not env_manager.rscript_path(), reason="R not installed"))]


@pytest.fixture(scope="module", params=FC_LANGS)
def fc(request, tmp_path_factory):
    language = request.param
    tmp = tmp_path_factory.mktemp("forecast_" + language)
    sales, walk = series()
    sales.to_csv(tmp / "sales.csv", index=False)
    walk.to_csv(tmp / "walk.csv", index=False)
    work = tmp / language
    work.mkdir()
    codegen.install_library(work, language)
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(codegen.header(language, {"folder": str(tmp), "datasets": []}, "t", 42, 0.05) + FC_BODY[language])
    cmd = [sys.executable, script.name] if language == "python" else \
        [env_manager.rscript_path(), "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return work / "output"


def test_forecast_seasonal_series(fc):
    test = t(fc, "f1_test").set_index("metric")
    assert "12 months" in test.held_out.iloc[0]                      # monthly found from transaction dates
    assert test.loc["MASE", "chosen_method"] < 0.5                     # trend + season beat the seasonal naive baseline
    assert test.loc["MASE", "chosen_method"] < test.loc["MASE", "baseline"]
    f = t(fc, "f1_forecast")
    assert len(f) == 12 and f.columns[0] == "month"
    assert (f.lower_95 < f.forecast).all() and (f.forecast < f.upper_95).all()
    assert 230 < f.forecast.iloc[0] < 260                              # the planted level at the start of 2025
    assert (fc / "figures" / "f1_forecast.png").exists()


def test_forecast_random_walk_keeps_baseline(fc):
    models = t(fc, "f2_models")
    chosen = models[models.chosen.astype(str).str.lower() == "true"].method.iloc[0]
    checks = t(fc, "f2_checks").set_index("check")
    if chosen.startswith("Naive"):                                      # nothing beats the last value of a random walk
        assert checks.loc["The chosen method beats the baseline on the held-out periods", "result"] == "Check"
    assert len(t(fc, "f2_forecast")) == 8
