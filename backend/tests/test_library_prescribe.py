"""lasda_prescribe on simulated data with known effects, in Python and R: scenarios recover the true effect, the
budget goes where it buys most, a confounded lever is caught only when the confounder is controlled for, and the
checks flag extrapolation, missing controls and an unaccepted causal assumption."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import codegen, engine, env_manager  # noqa: E402


def simulated(n=800, seed=5):
    rng = np.random.default_rng(seed)
    size = rng.normal(50, 10, n)
    d = pd.DataFrame({"size": size, "ads": rng.uniform(0, 10, n) + 0.05 * size, "staff": rng.uniform(1, 6, n),
                      "region": rng.choice(["north", "south"], n)})
    d["sales"] = 100 + 4 * d.ads + 10 * d.staff + 1.5 * d["size"] + rng.normal(0, 15, n)
    d["churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-(1 - 0.4 * d.staff))), "yes", "no")
    d["promo"] = 0.2 * d["size"] + rng.normal(0, 1, n)          # no effect of its own, but follows size
    d["visits"] = 2 * d["size"] + rng.normal(0, 5, n)              # driven by size only
    return d


PLAN = engine.normalize_plan({"prescriptive": [
    {"id": "R1", "outcome": "sales", "levers": ["ads", "staff"], "controls": ["size", "region"],
     "scenarios": ["More ads: ads +20%", "One more staff: staff +1", "Far out: staff =100"],
     "costs": "ads: 1\nstaff: 5", "bounds": "ads: 0 to 5\nstaff: 0 to 2", "budget": 10, "assumption_accepted": True},
    {"id": "R2", "outcome": "visits", "levers": ["promo"], "controls": [], "scenarios": ["More promo: promo +1"]},
    {"id": "R3", "outcome": "visits", "levers": ["promo"], "controls": ["size"], "scenarios": ["More promo: promo +1"],
     "assumption_accepted": True},
    {"id": "R4", "outcome": "churn", "levers": ["staff"], "controls": [], "goal": "min",
     "scenarios": ["Two more staff: staff +2"], "costs": {"staff": 1}, "budget": 1.5, "assumption_accepted": True},
]})


def _r_ready():
    return bool(env_manager.rscript_path())


LANGS = ["python", pytest.param("r", marks=pytest.mark.skipif(not _r_ready(), reason="R not installed"))]


@pytest.fixture(scope="module", params=LANGS)
def out(request, tmp_path_factory):
    language = request.param
    tmp = tmp_path_factory.mktemp("prescribe_" + language)
    simulated().to_csv(tmp / "s.csv", index=False)
    work = tmp / language
    work.mkdir()
    codegen.install_library(work, language)
    load = ('analysis_data = pd.read_csv(DATA_DIR / "s.csv")\n' if language == "python" else
            'analysis_data <- read.csv(file.path(DATA_DIR, "s.csv"), stringsAsFactors = FALSE)\n')
    calls = "".join(engine._item_body("prescriptive", x, language) for x in PLAN["prescriptive"])
    script = work / f"analysis.{codegen.EXT[language]}"
    script.write_text(codegen.header(language, {"folder": str(tmp), "datasets": []}, "t", 42, 0.05) + load + calls)
    cmd = [sys.executable, script.name] if language == "python" else \
        [env_manager.rscript_path(), "--no-save", "-e", f"source('{script.name}')"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return work / "output"


def t(out, name):
    return pd.read_csv(out / "tables" / f"{name}.csv")


def check(out, item, words):
    c = t(out, f"{item}_checks")
    return c[c.check.str.contains(words, regex=False)].iloc[0]


def test_scenarios_recover_the_true_effect(out):
    sc = t(out, "r1_scenarios").set_index("scenario")
    staff = sc.loc["One more staff"]
    assert staff.ci_lower < 10 < staff.ci_upper and abs(staff.difference - 10) < 2
    assert sc.loc["More ads"].difference > 0
    assert check(out, "r1", "'Far out' stays within").result == "Check"        # extrapolation flagged
    assert check(out, "r1", "'One more staff': same answer").result == "OK"
    assert check(out, "r1", "Causal assumption").result == "OK"
    for f in ("r1_scenarios", "r1_optimum"):
        assert (out / "figures" / f"{f}.png").exists()


def test_budget_goes_where_it_buys_most(out):
    opt = t(out, "r1_optimum").set_index("lever")
    # ads: 4 per unit for cost 1; staff: 10 per unit for cost 5 -> all ads first (5 units), then 1 unit of staff
    assert abs(opt.loc["ads", "change"] - 5) < 1e-6 and abs(opt.loc["staff", "change"] - 1) < 1e-6
    assert opt.loc["TOTAL", "cost"] == pytest.approx(10)
    assert opt.loc["TOTAL", "predicted_change"] > 25
    assert check(out, "r1", "clearly improves").result == "OK"


def test_confounded_lever_caught_with_controls(out):
    naive = t(out, "r2_scenarios").iloc[0]
    adjusted = t(out, "r3_scenarios").iloc[0]
    assert naive.difference > 3                                   # promo looks powerful without size
    assert adjusted.ci_lower < 0 < adjusted.ci_upper              # and has no effect once size is controlled
    assert check(out, "r2", "controls").result == "Check"
    assert check(out, "r2", "Causal assumption").result == "Check"
    assert check(out, "r3", "Effect of promo").result == "Check"


def test_binary_outcome_lowered(out):
    sc = t(out, "r4_scenarios").iloc[0]
    assert sc.difference < 0 and sc.ci_upper < 0 and sc.outcome.startswith("P(churn = yes)")
    opt = t(out, "r4_optimum").set_index("lever")
    assert opt.loc["TOTAL", "predicted_change"] < 0 and opt.loc["TOTAL", "goal"].startswith("lower")


def test_plan_rules():
    plan = engine.normalize_plan({"prescriptive": [{"id": "R1", "outcome": "sales", "levers": ["region", "ads"],
                                                    "scenarios": ["x: price +5%"], "budget": 10}]})
    prof = {"datasets": [{"columns": [{"name": n, "mean": 1.0} for n in ("sales", "ads")] + [{"name": "region"}]}]}
    w = " ".join(engine.plan_warnings(plan, prof))
    assert "levers must be numbers" in w and "price, which is not a lever" in w
    assert "needs the cost per unit" in w and "causal assumption is not accepted" in w
    hyp = engine.normalize_plan({"hypotheses": [{"id": "H1", "dependent_variable": "sales", "independent_variables": ["ads", "region"],
                                                 "controls": ["size"]}]})
    engine._ensure_insights(hyp, {"datasets": [{"columns": [{"name": "sales", "mean": 1}, {"name": "ads", "mean": 1},
                                                            {"name": "region"}, {"name": "size", "mean": 1}]}]},
                            ["diagnostic", "prescriptive"])
    r = hyp["prescriptive"][0]
    assert r["variables"] == ["ads"] and r["controls"] == ["size"] and r["scenarios"][0]["changes"] == {"ads": "+10%"}
    assert not r["assumption_accepted"]
