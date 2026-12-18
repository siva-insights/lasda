"""lasda_predict on simulated data with known answers: real signal beats the baseline, noise does not, a planted
leak and an ID column are caught, a time split trains on the past only, and every output is written."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import codegen  # noqa: E402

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


BODY = '''analysis_data = pd.read_csv(DATA_DIR / "s.csv")
lasda_predict("P1", analysis_data, "spend", ["x1", "x2", "x3", "region"])
lasda_predict("P2", analysis_data, "churn", ["x1", "x2", "x3", "region"])
lasda_predict("P3", analysis_data, "noise_y", ["x1", "x2", "x3", "region"])
lasda_predict("P4", analysis_data, "spend", ["x1", "x2", "spend_total", "customer_id"])
lasda_predict("P5", analysis_data, "spend", ["x1", "x2", "region"], time_var="date")
lasda_predict("P6", analysis_data, "tier", ["x1", "x2", "x3"])
lasda_predict("P7", analysis_data, "churn", ["x1", "x2", "region", "refund"], time_var="date")
'''


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("predict")
    simulated().to_csv(tmp / "s.csv", index=False)
    work = tmp / "python"
    work.mkdir()
    codegen.install_library(work, "python")
    script = work / "analysis.py"
    script.write_text(codegen.header("python", {"folder": str(tmp), "datasets": []}, "t", 42, 0.05) + BODY)
    r = subprocess.run([sys.executable, script.name], cwd=work, capture_output=True, text=True, timeout=900)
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
    assert models.chosen.sum() == 1 and not models.chosen.iloc[0]          # one model chosen, never the baseline
