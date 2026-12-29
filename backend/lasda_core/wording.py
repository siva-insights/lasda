"""Does each planned test answer what its hypothesis says? Checked by rules after the model drafted the plan.

A small model often writes a plain linear test for a curved effect, compares every group when the hypothesis compares one
group with the rest, or copies the controls of one hypothesis into the others. When the plan is drafted, LASDA puts the
clear cases right and lists each change in the plan's corrections (the researcher sees it and can undo it in the plan's
details). Everything else becomes a warning; nothing is changed after the researcher edited the plan.
"""
import re

from . import combine, process_models, selection

CURVED = re.compile(r"diminish|level(?:s|ling|ing)? off|plateau|u[- ]shape|inverted[- ]?u|curv|non[- ]?linear|taper|"
                    r"saturat|too (?:much|many|little|few)|decreasing returns|tails? off|flatten|up to a point|sweet spot", re.I)
TURNS_DOWN = re.compile(r"diminish|level(?:s|ling|ing)? off|plateau|inverted|taper|saturat|decreasing returns|tails? off|"
                        r"flatten|up to a point|too (?:much|many)|sweet spot", re.I)
MODERATED = re.compile(r"\b(depends? on|differs? (?:by|across|between|for)|stronger (?:for|among|in|when)|weaker (?:for|among|in|when)|"
                       r"moderat\w*|varies (?:by|across|with)|more (?:for|among) .{1,30} than)\b", re.I)
EFFECT = re.compile(r"\b(effects?|relationship|association|link|impact|influence|relation)\b", re.I)   # an effect that differs, not groups that differ
MEDIATED = re.compile(r"\b(mediat\w*|by way of|(?:works?|operates?|acts?|runs?|passes|goes|happens?) through|via)\b", re.I)
REST = r"(?:all\s+)?(?:the\s+)?(?:other|others|rest|remaining)\b"
COMPARE = r"(?:vs\.?|versus|compared\s+(?:with|to)|relative\s+to|against|than)"
NAMED_MODEL = re.compile(r"\b(?:process|hayes)(?:'s)?\s*(?:macro\s*)?model\s*(\d{1,2})\b", re.I)
IN_SERIES = re.compile(r"\b(and then|then|in turn|which (?:then )?leads? to|leading to|in sequence|serial(?:ly)?|in series|chain)\b", re.I)
GENERIC = {"score", "scores", "group", "groups", "type", "value", "values", "level", "rate", "data", "total", "number", "time"}


def _levels(prof, v):
    for d in prof.get("datasets", []):
        for c in d.get("columns", []):
            if c["name"] == v and c.get("mean") is None:
                return [str(k) for k in (c.get("top_values") or {})]
    return []


def _said(level, text):
    return re.search(rf"(?<![\w-]){re.escape(level)}(?![\w-])", text, re.I)


def _versus_rest(h, prof, text):
    """'CS vs other majors', 'CS students compared with the rest': the variable and the group, or None."""
    for v in [*(h.get("independent_variables") or [])[:1], h.get("moderator") or ""]:
        for level in _levels(prof, v) if v else []:
            if len(level) < 2:
                continue
            lv = re.escape(level)
            if (re.search(rf"(?<![\w-]){lv}(?![\w-])[^.;]{{0,40}}\b{COMPARE}\s+[^.;]{{0,10}}{REST}", text, re.I)
                    or re.search(rf"\bnon[- ]{lv}(?![\w-])", text, re.I)):
                return v, level
    return None


def _reference(h, prof, text):
    """'compared with Arts', 'relative to Arts' (and not 'with the others'): the variable and the group, or None."""
    x = (h.get("independent_variables") or [""])[0]
    for level in _levels(prof, x) if x else []:
        if len(level) >= 2 and re.search(rf"\b(?:compared\s+(?:with|to)|relative\s+to|reference\s+(?:group\s+)?(?:is\s+)?)\s*(?:the\s+)?"
                                         rf"{re.escape(level)}(?![\w-])", text, re.I):
            return x, level
    return None


# Words people use for common groups ("women and men" for the groups Female and Male, or F and M)
GROUP_WORDS = {"female": ["female", "females", "women", "woman", "girls", "girl"],
               "male": ["male", "males", "men", "man", "boys", "boy"]}
GROUP_WORDS.update(f=GROUP_WORDS["female"], m=GROUP_WORDS["male"], w=GROUP_WORDS["female"])
LINKED = r"(?:and|or|vs\.?|versus|than|compared\s+(?:with|to)|relative\s+to|against|nor)"


def _named_groups(h, prof, text):
    """'women and men differ', 'CS students score higher than Arts students': the hypothesis names two or more groups of
    the predictor, linked to each other, and the predictor has more groups than that. Returns (variable, [groups]) or None:
    only those groups are compared, as the researcher said."""
    x = (h.get("independent_variables") or [""])[0]
    levels = _levels(prof, x) if x else []
    if len(levels) < 3:
        return None
    spots = {}
    for lv in levels:
        words = GROUP_WORDS.get(lv.strip().lower(), []) + ([lv] if len(lv.strip()) >= 2 else [])
        hits = [m.start() for w in words for m in re.finditer(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text, re.I)]
        if hits:
            spots[lv] = hits
    linked = set()
    for a in spots:
        for b in spots:
            if a != b and any(re.search(rf"^.{{0,60}}?\b{LINKED}\b", text[i:j], re.I | re.S) and j - i < 80
                              for i in spots[a] for j in spots[b] if i < j):
                linked |= {a, b}
    named = [lv for lv in levels if lv in linked]
    return (x, named) if 2 <= len(named) < len(levels) else None


def _mentions(name, text):
    """A variable named in a text: its exact name, or its words ("prior gpa" for prior_gpa)."""
    if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I):
        return True
    words = [w for w in name.lower().split("_") if len(w) >= 3 and w not in GENERIC]
    return bool(words) and all(re.search(rf"\b{re.escape(w)}", text, re.I) for w in words)


def _lines(hyp_words):
    return [ln.strip() for ln in str(hyp_words or "").splitlines() if ln.strip()]


def _own_line(h, i, own, lines):
    """The researcher's own sentence for this hypothesis: by id ("H2: ..."), else by position when the counts match."""
    for ln in lines:
        if re.match(rf"^\W*{re.escape(h['id'])}\b", ln, re.I):
            return ln
    return lines[i] if len(lines) == len(own) else ""


def check(plan, prof, hyp_words="", general_words="", fix=True):
    """Warnings for tests that do not match their hypothesis; with fix, the clear cases are put right and listed in
    the plan's corrections. Returns the warnings."""
    warnings = []
    hyps = [h for h in plan.get("hypotheses", []) if h.get("enabled", True)]
    own = [h for h in hyps if not h.get("suggested")]
    lines = _lines(hyp_words)
    for i, h in enumerate(own if lines else []):   # controls named for one hypothesis only stay with it
        mine = _own_line(h, i, own, lines)
        if not fix or not mine:
            continue
        others = [ln for ln in lines if ln != mine]
        for c in list(h.get("controls") or []):
            if not _mentions(c, mine) and not _mentions(c, general_words or "") and any(_mentions(c, ln) for ln in others):
                h["controls"].remove(c)
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: control {c}", "done": f"{c} is left out of {h['id']}",
                    "why": f"you named {c} as a control for another hypothesis, not for this one"})
    for i, h in enumerate(own):   # "PROCESS model 7" in the researcher's own words: that model's structure
        mine = (_own_line(h, i, own, lines) if lines else "") + " " + (h.get("statement") or "")
        m = NAMED_MODEL.search(mine) or (NAMED_MODEL.search(general_words or "") if len(own) == 1 else None)
        if fix and m and int(m.group(1)) in process_models.PROCESS_MODELS and str(h.get("process_model") or "") != m.group(1):
            n = int(m.group(1))
            process_models.from_number(n, h)
            h["process_model"] = n
            plan.setdefault("corrections", []).append({
                "asked": f"{h['id']}: PROCESS model {n}", "done": f"the paths of Hayes' model {n} ({process_models.PROCESS_MODELS[n][0]} mediators; "
                f"the moderator changes {process_models.PROCESS_MODELS[n][1] or 'no path'})",
                "why": "you named this model"})
            h.pop("model_locked", None)
            order, wp, zp, _ = process_models.PROCESS_MODELS[n]
            need = [what for what, ok in (("a mediator", order == "none" or h.get("mediators")), ("a moderator", not wp or h.get("moderator")),
                                          ("a second moderator", not zp or h.get("moderator2")),
                                          ("two or more mediators", order not in ("serial", "into_last", "from_first", "two_chains")
                                           or len(h.get("mediators") or []) >= 2)) if not ok]
            if need:
                warnings.append(f"{h['id']}: PROCESS model {n} needs {' and '.join(need)}; set {'it' if len(need) == 1 else 'them'} in the plan details.")
        elif m and int(m.group(1)) not in process_models.PROCESS_MODELS:
            warnings.append(f"{h['id']}: PROCESS model {m.group(1)} is not one LASDA runs (models with a third or fourth "
                            "moderator and model 74 were retired in PROCESS 3 and 4). Describe the paths instead.")
    for h in hyps:
        text = " ".join(str(h.get(k) or "") for k in ("statement", "key_quantity"))
        meds = h.get("mediators") or ([h["mediator"]] if h.get("mediator") else [])
        if len(meds) > 1 and (h.get("mediator_order") or "parallel") == "parallel" and IN_SERIES.search(h.get("statement") or ""):
            if fix:
                h["mediator_order"] = "serial"
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: through {' and then '.join(meds)}", "done": f"{', '.join(meds)} in series (each leads to the next)",
                    "why": "the hypothesis describes a chain, not separate routes"})
            else:
                warnings.append(f"{h['id']}: the hypothesis describes a chain of mediators, but they are set in parallel.")
        if meds and h.get("moderator") and not h.get("moderator_paths") and not h.get("process_model"):
            warnings.append(f"{h['id']}: say which path {h['moderator']} changes (a: {h.get('independent_variables', [''])[0]} to the "
                            f"mediator, b: the mediator to {h.get('dependent_variable')}, c: the direct effect). LASDA assumed a.")
        facts = selection.variable_facts(combine.only(prof, h.get("data")))
        x = (h.get("independent_variables") or [""])[0]
        tx = facts.get(x, {}).get("type")
        if not x:
            continue
        if CURVED.search(text) and x and x not in (h.get("squared") or []):
            if fix and tx in ("continuous", "count", "ordinal", "proportion"):
                h.setdefault("squared", []).append(x)
                down = bool(TURNS_DOWN.search(text))
                h["expected_direction"] = "negative" if down else "positive"
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: a curved effect of {x}",
                    "done": f"{x} is entered with a squared term too; the test is decided on the squared term "
                            f"(expected {'negative: the effect levels off' if down else 'positive: a U shape'})",
                    "why": "a straight line cannot show an effect that levels off or bends"})
                h.pop("model_locked", None)
            else:
                warnings.append(f"{h['id']}: the hypothesis describes a curved effect of {x}, but the test fits a straight line. "
                                f"Add {x} under Curved effect in the plan details" + (" (it must be a number)." if tx not in
                                ("continuous", "count", "ordinal", "proportion") else "."))
        vs = _versus_rest(h, combine.only(prof, h.get("data")), text)
        if vs and not h.get("one_vs_rest"):
            if fix:
                h["one_vs_rest"] = f"{vs[0]}={vs[1]}"
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: {vs[1]} compared with the other groups of {vs[0]}",
                    "done": f"{vs[0]} becomes {vs[1]} (1) against all the other groups together (0)",
                    "why": "the hypothesis compares one group with the rest, not every group with each other"})
                h.pop("model_locked", None)
            else:
                warnings.append(f"{h['id']}: the hypothesis compares {vs[1]} with the other groups of {vs[0]}, but the test "
                                f"compares every group. Set One group vs the rest to {vs[0]}={vs[1]}.")
        mine = next((_own_line(o, i, own, lines) for i, o in enumerate(own) if o is h), "") if lines else ""
        only = None if vs or h.get("one_vs_rest") or h.get("only_groups") else _named_groups(h, combine.only(prof, h.get("data")), f"{mine} {text}")
        if only:
            if fix:
                h["only_groups"] = f"{only[0]}={','.join(only[1])}"
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: {' and '.join(only[1])}",
                    "done": f"only the groups {' and '.join(only[1])} of {only[0]} are compared; its other groups are left out of this test",
                    "why": "the hypothesis names these groups"})
                h.pop("model_locked", None)
            else:
                warnings.append(f"{h['id']}: the hypothesis names the groups {' and '.join(only[1])} of {only[0]}, but the test "
                                f"compares all its groups. Set Only these groups to {only[0]}={','.join(only[1])}.")
        ref = None if vs or h.get("one_vs_rest") or h.get("only_groups") else _reference(h, combine.only(prof, h.get("data")), text)
        if ref and not h.get("reference_group"):
            if fix:
                h["reference_group"] = f"{ref[0]}={ref[1]}"
                plan.setdefault("corrections", []).append({
                    "asked": f"{h['id']}: groups of {ref[0]} compared with {ref[1]}",
                    "done": f"{ref[1]} is the reference group: every other group of {ref[0]} is compared with it",
                    "why": "otherwise the first group in alphabetical order is the reference"})
            else:
                warnings.append(f"{h['id']}: the hypothesis compares the groups of {ref[0]} with {ref[1]}. Set the reference "
                                f"group to {ref[0]}={ref[1]}.")
        if (MODERATED.search(h.get("statement") or "") and EFFECT.search(h.get("statement") or "") and not h.get("moderator")
                and h.get("model") not in ("anova", "kruskal", "chisq", "ttest", "mannwhitney")):
            warnings.append(f"{h['id']}: the hypothesis says the effect differs by something, but no moderator is set, so the test "
                            "checks one overall effect. Set the moderator in the plan details if that is what you mean.")
        if MEDIATED.search(h.get("statement") or "") and not meds:
            warnings.append(f"{h['id']}: the hypothesis says the effect works through something, but no mediator is set. "
                            "Set the mediator in the plan details if that is what you mean.")
        used = {v for v in [h.get("dependent_variable"), *(h.get("independent_variables") or []), *(h.get("controls") or []),
                            h.get("moderator"), h.get("moderator2"), *meds, h.get("cluster_variable"), h.get("paired_with")] if v}
        used |= {selection.pair(h.get(k), x)[0] for k in ("reference_group", "one_vs_rest", "only_groups") if selection.pair(h.get(k), x)}
        named = [v for v in facts if v not in used and len(v) >= 3 and facts[v].get("type") not in ("id", "flag", "constant")
                 and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", h.get("statement") or "", re.I)]
        if named:
            warnings.append(f"{h['id']}: the hypothesis names {', '.join(named)}, but the test does not use "
                            f"{'it' if len(named) == 1 else 'them'}. Add {'it' if len(named) == 1 else 'them'} to the test "
                            "(as a predictor, control or moderator) or check the statement.")
    return warnings


def after_models(plan):
    """Hypotheses no library test fits (after LASDA's rules chose the models)."""
    return [f"{h['id']}: no LASDA library test fits ({h.get('model_reason', '')}); the code model writes this test. "
            "Check its code and result with care."
            for h in plan.get("hypotheses", []) if h.get("enabled", True) and not h.get("waiting") and h.get("model") == "custom"
            and "not a column" not in h.get("model_reason", "")]   # a missing column has its own warning
