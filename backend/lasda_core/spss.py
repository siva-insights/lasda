"""SPSS syntax (.sps) for an approved plan, written by LASDA from rules (no language model).

When the researcher chooses SPSS, the analysis itself runs in LASDA's tested Python library, so every number in the
report is computed and checked there. This file gives SPSS users the same analyses as standard SPSS commands, to run
and compare in SPSS. It reads the cleaned dataset (data_preparation/output/analysis_data.csv) that LASDA saves in Step 4,
or one dataset per file when several files were used as they are."""
from datetime import datetime

import re

from . import combine
from .selection import options
from .config import LASDA_VERSION

CI = 95


def _q(s):
    return "'" + str(s).replace("'", "''") + "'"


def _cols(prof):
    return {c["name"]: c for d in prof.get("datasets", []) for c in d.get("columns", [])}


def _is_num(cols, v):
    return cols.get(v, {}).get("kind") == "numeric"


def _levels(cols, v):
    c = cols.get(v, {})
    return list((c.get("top_values") or {}).keys())


def _split(cols, names):
    """Categorical (text) variables go after BY, numeric ones after WITH."""
    names = [v for v in dict.fromkeys(names) if v]
    return [v for v in names if not _is_num(cols, v)], [v for v in names if _is_num(cols, v)]


def _by_with(cats, nums):
    return (f" BY {' '.join(cats)}" if cats else "") + (f" WITH {' '.join(nums)}" if nums else "")


def _group_values(cols, g):
    lv = _levels(cols, g)[:2]
    if len(lv) < 2:
        return "(0 1)"
    return "(" + " ".join(x if _is_num(cols, g) else _q(x) for x in lv) + ")"


def _hypothesis(h, cols, alpha):
    m = h.get("model", "")
    y = h["dependent_variable"]
    x = list(h.get("independent_variables") or [])
    ctrl = list(h.get("controls") or [])
    mod, med, cl, second = (h.get(k) or "" for k in ("moderator", "mediator", "cluster_variable", "paired_with"))
    opts, pre = options(h), []
    cols = dict(cols)
    for v, gs in opts["only"].items():   # only the groups the hypothesis names: the other rows are filtered out for this test
        val = lambda g: g if _is_num(cols, v) else _q(g)   # noqa: E731
        flag = f"only_{h['id'].lower()}"
        pre.append(f"COMPUTE {flag} = ({' OR '.join(f'{v} = {val(g)}' for g in gs)}).\nFILTER BY {flag}.")
    for v, g in opts["versus_rest"].items():   # one group against all the others: a 0/1 variable takes its place
        new = f"{v}_{re.sub(r'[^A-Za-z0-9]+', '_', str(g)).strip('_')}"
        pre.append(f"COMPUTE {new} = ({v} = {g if _is_num(cols, v) else _q(g)}).\nVARIABLE LABELS {new} {_q(f'{v} = {g} (1) against the other groups (0)')}.")
        cols[new] = {"kind": "numeric"}
        swap = lambda a: new if a == v else a   # noqa: E731
        y, x, ctrl, mod = swap(y), [swap(a) for a in x], [swap(a) for a in ctrl], swap(mod)
    sq = []
    for v in opts["squared"]:                  # a curved effect: the squared term too
        pre.append(f"COMPUTE {v}_sq = {v}**2.")
        cols[f"{v}_sq"] = {"kind": "numeric"}
        sq.append(f"{v}_sq")
    pre += [f"* Reference group for {v}: {g}. SPSS compares with the last category: recode so that {g} comes last, "
            f"or use /CONTRAST({v})=INDICATOR in LOGISTIC REGRESSION." for v, g in opts["reference"].items()]
    preds = x + ctrl + sq + ([mod] if mod else [])
    cats, nums = _split(cols, preds)
    design = " ".join(preds + ([f"{x[0]}*{mod}"] if mod and x else []))
    g = x[0] if x else ""
    out = [f"* ---- {h['id']}: {h.get('statement', '')}".rstrip() + " ----.", f"TITLE {_q(h['id'] + ' ' + m)}."] + pre
    if m == "ols":
        out.append(f"UNIANOVA {y}{_by_with(cats, nums)}\n  /METHOD=SSTYPE(3)\n  /PRINT=PARAMETER ETASQ\n"
                   f"  /CRITERIA=ALPHA({alpha})\n  /DESIGN={design}.")
        out.append("* Robustness (SPSS 26+): add the line  /ROBUST=HC3  to the UNIANOVA command above.")
    elif m == "logit":
        out.append(f"LOGISTIC REGRESSION VARIABLES {y}\n  /METHOD=ENTER {design}"
                   + (f"\n  /CATEGORICAL={' '.join(cats)}" if cats else "") + f"\n  /PRINT=CI({CI})\n  /CRITERIA=PIN(.05) POUT(.10).")
    elif m == "ordinal":
        out.append(f"PLUM {y}{_by_with(cats, nums)}\n  /LINK=LOGIT\n  /PRINT=FIT PARAMETER SUMMARY TPARALLEL.")
    elif m in ("poisson", "negbin"):
        dist = "POISSON" if m == "poisson" else "NEGBIN(MLE)"
        out.append(f"GENLIN {y}{_by_with(cats, nums)}\n  /MODEL {design} INTERCEPT=YES DISTRIBUTION={dist} LINK=LOG\n"
                   f"  /PRINT CPS DESCRIPTIVES MODELINFO FIT SUMMARY SOLUTION (EXPONENTIATED).")
    elif m == "ttest":
        gv = opts["only"].get(g)
        values = "(" + " ".join(x if _is_num(cols, g) else _q(x) for x in gv) + ")" if gv and len(gv) == 2 else _group_values(cols, g)
        out.append(f"T-TEST GROUPS={g}{values}\n  /VARIABLES={y}\n  /CRITERIA=CI(.{CI}).")
        out.append("* LASDA reports the 'Equal variances not assumed' (Welch) row.")
    elif m == "paired_ttest":
        out.append(f"T-TEST PAIRS={y} WITH {second} (PAIRED)\n  /CRITERIA=CI(.{CI}).")
    elif m == "anova":
        out.append(f"UNIANOVA {y} BY {g}\n  /PRINT=ETASQ HOMOGENEITY DESCRIPTIVE\n  /POSTHOC={g}(TUKEY)\n  /DESIGN={g}.")
    elif m == "chisq":
        out.append(f"CROSSTABS\n  /TABLES={y} BY {g}\n  /STATISTICS=CHISQ PHI\n  /CELLS=COUNT EXPECTED ROW.")
    elif m == "correlation":
        out.append(f"CORRELATIONS\n  /VARIABLES={y} {g}\n  /PRINT=TWOTAIL NOSIG.")
    elif m == "spearman":
        out.append(f"NONPAR CORR\n  /VARIABLES={y} {g}\n  /PRINT=SPEARMAN TWOTAIL NOSIG.")
    elif m == "mannwhitney":
        out.append(f"NPTESTS\n  /INDEPENDENT TEST ({y}) GROUP ({g}) MANN_WHITNEY.")
    elif m == "kruskal":
        out.append(f"NPTESTS\n  /INDEPENDENT TEST ({y}) GROUP ({g}) KRUSKAL_WALLIS(COMPARE=PAIRWISE).")
    elif m == "mixed":
        out.append(f"MIXED {y}{_by_with(cats, nums)}\n  /FIXED={design} | SSTYPE(3)\n  /METHOD=REML\n"
                   f"  /PRINT=SOLUTION TESTCOV\n  /RANDOM=INTERCEPT | SUBJECT({cl}) COVTYPE(VC).")
    elif m == "process":
        from . import process_models
        sp = process_models.spec(h)
        meds = " ".join(sp["mediators"])
        line = (f"PROCESS y={y} /x={x[0] if x else ''}" + (f" /m={meds}" if meds else "") + (f" /w={sp['W']}" if sp["W"] else "")
                + (f" /z={sp['Z']}" if sp["Z"] else "") + (f" /cov={' '.join(ctrl + x[1:])}" if ctrl or x[1:] else "")
                + f" /model={sp['model'] or 4} /boot=5000 /seed=42.")
        out.append("* Needs Hayes' PROCESS macro for SPSS (processmacro.org), installed or run with INSERT FILE.")
        if not sp["model"]:
            out.append(f"* These paths match no numbered model ({process_models.describe(h)}); PROCESS can run them with its "
                       "BMATRIX and WMATRIX options. The line below is a starting point; LASDA's own results are in analysis.py.")
        out.append(line)
    elif m == "mediation":
        out.append(f"* SPSS has no built-in mediation test. With Hayes' PROCESS macro installed, run:\n"
                   f"*   PROCESS y={y} /x={g} /m={med}" + (f" /cov={' '.join(ctrl)}" if ctrl else "") + " /model=4 /boot=5000 /seed=42.\n"
                   "* The two regressions behind it:")
        out.append(f"REGRESSION /STATISTICS COEFF CI({CI}) R /DEPENDENT {med} /METHOD=ENTER {' '.join([g] + ctrl)}.")
        out.append(f"REGRESSION /STATISTICS COEFF CI({CI}) R /DEPENDENT {y} /METHOD=ENTER {' '.join([g, med] + ctrl)}.")
    else:
        out.append(f"* {h['id']} uses a model written for this analysis ({h.get('test') or m or 'custom'}); it is in analysis.py.")
    if opts["only"]:
        out.append("FILTER OFF.")
    if cl and m not in ("mixed",):
        out.append(f"* Cases are grouped by {cl}: LASDA used cluster-robust standard errors; in SPSS use GENLINMIXED or "
                   f"MIXED with SUBJECT({cl}) to match.")
    return "\n".join(out) + "\n"


def _descriptive(x, cols):
    cats, nums = _split(cols, x.get("variables") or [])
    g, t = x.get("group_by"), x.get("time_var")
    out = [f"* ---- {x['id']}: {x.get('question', '')} ----.", f"TITLE {_q(x['id'] + ' descriptive')}."]
    if nums:
        out.append(f"DESCRIPTIVES VARIABLES={' '.join(nums)}\n  /STATISTICS=MEAN STDDEV MIN MAX.")
    if cats:
        out.append(f"FREQUENCIES VARIABLES={' '.join(cats)}\n  /ORDER=ANALYSIS.")
    if g and nums:
        out.append(f"MEANS TABLES={' '.join(nums)} BY {g}\n  /CELLS=MEAN COUNT STDDEV SEMEAN.")
    if g and cats:
        out.append(f"CROSSTABS /TABLES={' '.join(cats)} BY {g}\n  /CELLS=COUNT ROW.")
    if t and nums:
        out.append(f"* Trend over {t}: MEANS TABLES={' '.join(nums)} BY {t}.")
    return "\n".join(out) + "\n"


def syntax(plan, prof, alpha=0.05, seed=42, data_dir="../data_preparation/output"):
    """The whole .sps file for the included items of an approved plan."""
    def on(x):   # several files: make the analysis's own dataset the active one
        return [f"DATASET ACTIVATE {x['data']}."] if x.get("data") else []

    def cols_of(x):
        return _cols(combine.only(prof, x.get("data")))
    L = [
        f"* LASDA SPSS syntax ({datetime.now().strftime('%Y-%m-%d %H:%M')}), written by LASDA {LASDA_VERSION} from the approved plan.",
        "* The analysis LASDA reports ran in LASDA's tested Python library (analysis.py); these are the same analyses as",
        "* standard SPSS commands, to run and compare in SPSS. This file was written by rules and not run by LASDA.",
        "* It reads the cleaned data LASDA saved in Step 4 (data_preparation/output); change the path below if you moved",
        "* the folder.",
        f"SET SEED={int(seed)}.",
    ]
    for d in prof.get("datasets") or [{"dataset": "analysis_data"}]:
        var_list = "\n".join(f"    {c['name']} {'F12.4' if c.get('mean') is not None or c.get('kind') in ('numeric', 'integer (few values)') else 'A255'}" for c in d.get("columns", []))
        L += ["GET DATA /TYPE=TXT",
              "  /FILE='" + f"{data_dir}/{d.get('dataset', 'analysis_data')}.csv".replace("'", "''") + "'",
              "  /ENCODING='UTF8' /DELCASE=LINE /DELIMITERS=\",\" /QUALIFIER='\"' /ARRANGEMENT=DELIMITED /FIRSTCASE=2",
              "  /VARIABLES=",
              var_list + ".",
              f"DATASET NAME {d.get('dataset', 'analysis_data')} WINDOW=FRONT.",
              ""]
    for x in plan.get("descriptive", []):
        if x.get("enabled", True):
            L += on(x) + [_descriptive(x, cols_of(x))]
    for h in plan.get("hypotheses", []):
        if h.get("enabled", True):
            L += on(h) + [_hypothesis(h, cols_of(h), alpha)]
    rest = [x["id"] for k in ("explore", "predictive", "prescriptive", "text") for x in plan.get(k, []) if x.get("enabled", True)]
    if rest:
        L.append(f"* {', '.join(rest)}: exploratory, predictive and prescriptive analyses (split-half checks, cross-validation, "
                 "held-out test sets, bootstrapped what-if scenarios) have no standard SPSS command; their results come from "
                 "analysis.py.\n")
    return "\n".join(L)
