"""Mediation and moderation in the plan: the structure of one hypothesis (mediators, how they are arranged, which paths
the moderators W and Z change) and Hayes' PROCESS model number for it.

The analysis itself runs in the LASDA library (library/lasda_tests.py and .R, `_process`), which has its own copy of
this table: the library must work alone next to the analysis script. tests/test_process.py checks that both are the same.
Path codes: a = X -> every mediator, a1 = X -> the first, b = every mediator -> Y, bk = the last -> Y, c = X -> Y (direct),
d = every mediator -> mediator link; or one path by name, e.g. "X->M2" or "satisfaction->loyalty".
"""
import re

# Hayes' numbered models (PROCESS 3 and later; models with a third or fourth moderator and model 74 were retired):
# mediator arrangement, paths W moderates, paths Z moderates, paths where W and Z interact (three-way)
PROCESS_MODELS = {
    1: ("none", "c", "", ""), 2: ("none", "c", "c", ""), 3: ("none", "c", "c", "c"),
    4: ("parallel", "", "", ""), 5: ("parallel", "c", "", ""), 6: ("serial", "", "", ""),
    7: ("parallel", "a", "", ""), 8: ("parallel", "a c", "", ""), 9: ("parallel", "a", "a", ""),
    10: ("parallel", "a c", "a c", ""), 11: ("parallel", "a", "a", "a"), 12: ("parallel", "a c", "a c", "a c"),
    13: ("parallel", "a c", "a", "a"), 14: ("parallel", "b", "", ""), 15: ("parallel", "b c", "", ""),
    16: ("parallel", "b", "b", ""), 17: ("parallel", "b c", "b c", ""), 18: ("parallel", "b", "b", "b"),
    19: ("parallel", "b c", "b c", "b c"), 20: ("parallel", "b c", "b", "b"), 21: ("parallel", "a", "b", ""),
    22: ("parallel", "a c", "b", ""), 28: ("parallel", "a", "b c", ""), 29: ("parallel", "a c", "b c", ""),
    58: ("parallel", "a b", "", ""), 59: ("parallel", "a b c", "", ""), 60: ("parallel", "a b", "a", ""),
    61: ("parallel", "a b c", "a", ""), 62: ("parallel", "a b", "a c", ""), 63: ("parallel", "a b c", "a c", ""),
    64: ("parallel", "a b", "b", ""), 65: ("parallel", "a b c", "b", ""), 66: ("parallel", "a b", "b c", ""),
    67: ("parallel", "a b c", "b c", ""), 68: ("parallel", "a b", "a", "a"), 69: ("parallel", "a b c", "a c", "a c"),
    70: ("parallel", "a b", "b", "b"), 71: ("parallel", "a b c", "b c", "b c"), 72: ("parallel", "a b", "a b", "a b"),
    73: ("parallel", "a b c", "a b c", "a b c"), 75: ("parallel", "a b", "a b", ""), 76: ("parallel", "a b c", "a b c", ""),
    80: ("into_last", "", "", ""), 81: ("from_first", "", "", ""), 82: ("two_chains", "", "", ""),
    83: ("serial", "a1", "", ""), 84: ("serial", "a", "", ""), 85: ("serial", "a c", "", ""),
    86: ("serial", "a1 c", "", ""), 87: ("serial", "bk", "", ""), 88: ("serial", "b", "", ""),
    89: ("serial", "b c", "", ""), 90: ("serial", "bk c", "", ""), 91: ("serial", "d", "", ""),
    92: ("serial", "a b c d", "", ""),
}
ORDERS = ("parallel", "serial", "into_last", "from_first", "two_chains")
PATH_WORDS = {"a": "X -> mediator", "a1": "X -> first mediator", "b": "mediator -> outcome", "bk": "last mediator -> outcome",
              "c": "X -> outcome (direct)", "d": "mediator -> mediator"}


def links(order, meds):
    k = len(meds)
    if order == "serial":
        return [(meds[i], meds[j]) for i in range(k) for j in range(i + 1, k)]
    if order == "into_last" and k > 1:
        return [(m, meds[-1]) for m in meds[:-1]]
    if order == "from_first" and k > 1:
        return [(meds[0], m) for m in meds[1:]]
    if order == "two_chains" and k == 4:
        return [(meds[0], meds[2]), (meds[1], meds[3])]
    return []


def codes(text):
    """Path codes from a list or from text ("a, c", "X->M and M->Y", "a1 bk")."""
    if isinstance(text, (list, tuple)):
        text = " ".join(str(t) for t in text)
    text = re.sub(r"\s*->\s*", "->", str(text or ""))
    return [c for c in re.split(r"[\s,;]+|\band\b", text) if c and c.lower() not in ("none", "empty", "-")]


def paths(cs, x, y, meds, lk):
    names = {"X": x, "Y": y, **{f"M{i + 1}": m for i, m in enumerate(meds)}}
    out = set()
    for c in codes(cs):
        low = c.lower()
        if low in ("a", "x->m"):
            out |= {(x, m) for m in meds}
        elif low == "a1":
            out |= {(x, meds[0])} if meds else set()
        elif low in ("b", "m->y"):
            out |= {(m, y) for m in meds}
        elif low == "bk":
            out |= {(meds[-1], y)} if meds else set()
        elif low in ("c", "x->y"):
            out.add((x, y))
        elif low in ("d", "m->m"):
            out |= set(lk)
        elif "->" in c:
            f, t = [names.get(s, names.get(s.upper(), s)) for s in c.split("->", 1)]
            out.add((f, t))
        else:
            raise ValueError(f"unknown path \"{c}\" (use a, b, c, d, a1, bk or a path such as X->M1)")
    return out


def number(meds, lk, P, x, y):
    for n, (order, wp, zp, tp) in PROCESS_MODELS.items():
        if (order == "none") != (not meds) or (order == "serial" and len(meds) < 2) or \
                (order == "two_chains" and len(meds) != 4) or (order in ("into_last", "from_first") and len(meds) < 3):
            continue
        if order != "none" and set(links(order, meds)) != set(lk):
            continue
        W, Z = paths(wp, x, y, meds, lk), paths(zp, x, y, meds, lk)
        if W == P["W"] and Z == P["Z"] and (paths(tp, x, y, meds, lk) & W & Z) == P["WZ"]:
            return n
    return None


def uses_process(h):
    """Does this hypothesis need the mediation and moderation engine?"""
    return bool(h.get("mediators") or h.get("mediator") or h.get("moderator2") or h.get("process_model"))


def spec(h):
    """The structure of one plan hypothesis: {mediators, links, W, Z, paths, model} (raises ValueError if it is not
    possible)."""
    x = (h.get("independent_variables") or [""])[0]
    y = h.get("dependent_variable") or ""
    meds = list(h.get("mediators") or ([h["mediator"]] if h.get("mediator") else []))
    w, z = h.get("moderator") or None, h.get("moderator2") or None
    order = h.get("mediator_order") or "parallel"
    lk = [tuple(p) for p in parse_links(h.get("mediator_links"), meds)] or links(order, meds)
    wp, zp = codes(h.get("moderator_paths")), codes(h.get("moderator2_paths"))
    if w and not wp:
        wp = ["c"] if not meds else ["a"]
    if z and not zp:
        zp = ["c"] if not meds else ["a"]
    P = {"W": paths(wp, x, y, meds, lk) if w else set(), "Z": paths(zp, x, y, meds, lk) if z else set()}
    P["WZ"] = (P["W"] & P["Z"]) if (w and z and h.get("moderators_interact")) else set()
    for role, v in (("W", w), ("Z", z)):
        for f, t in P[role]:
            if f not in [x] + meds or t not in meds + [y] or f == t or (f in meds and t in meds and (f, t) not in lk):
                raise ValueError(f"{v} cannot change the path {f} -> {t}: that path is not in the model")
    if z and not w:
        raise ValueError("a second moderator needs a first one")
    return {"mediators": meds, "links": lk, "W": w, "Z": z, "paths": P, "model": number(meds, lk, P, x, y),
            "W_paths": wp if w else [], "Z_paths": zp if z else []}


def parse_links(text, meds):
    """Own mediator links, e.g. "m1->m3, m2->m4" (or M1->M3)."""
    out = []
    names = {f"M{i + 1}": m for i, m in enumerate(meds)}
    for c in codes(text):
        if "->" in c:
            f, t = [names.get(s.upper(), s) for s in c.split("->", 1)]
            out.append((f, t))
    return out


def from_number(n, h):
    """Fill a hypothesis's structure from Hayes' model number (the mediators and moderators stay as named)."""
    order, wp, zp, tp = PROCESS_MODELS[int(n)]
    h["mediator_order"] = order if order != "none" else ""
    h["mediator_links"] = ""
    h["moderator_paths"] = wp
    h["moderator2_paths"] = zp
    h["moderators_interact"] = bool(tp)
    return h


def describe(h):
    """The structure in plain words, for the plan and the code summary."""
    s = spec(h)
    x, y = (h.get("independent_variables") or [""])[0], h.get("dependent_variable") or ""
    meds = s["mediators"]
    parts = []
    if meds:
        how = "in series" if s["links"] and len(meds) > 1 else "in parallel" if len(meds) > 1 else ""
        if s["links"] and not (h.get("mediator_order") in (None, "", "serial")):
            how = "linked " + ", ".join(f"{a} -> {b}" for a, b in s["links"])
        parts.append(f"{x} -> {', '.join(meds)}{' (' + how + ')' if how else ''} -> {y}")
    for role, v in (("W", s["W"]), ("Z", s["Z"])):
        if v:
            parts.append(f"{v} changes " + ", ".join(sorted(f"{a} -> {b}" for a, b in s["paths"][role])))
    if s["paths"]["WZ"]:
        parts.append(f"{s['W']} and {s['Z']} interact")
    head = f"PROCESS model {s['model']} (Hayes)" if s["model"] else "a mediation and moderation model with its own paths"
    return head + (": " + "; ".join(parts) if parts else "")
