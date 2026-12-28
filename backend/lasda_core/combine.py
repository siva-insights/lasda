"""Several data files in one analysis (Step 5): which file each analysis uses, and how files are linked when an
analysis needs variables from more than one.

The model only names variables. These rules find the files, the column that links them and whether a file has several
rows per case; the links are checked on the data. The researcher sees the result in the refined instruction (5.5) and
the code of it in the analysis script. Nothing here uses a model."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from .env_manager import analysis_python
from .jobs import _no_window

HOWS = ("sum", "mean", "median", "min", "max")       # amount_sum: the column summarised per case of the other file
SOURCE = "source_file"                               # in stacked files: the file a row came from
SCALARS = ("dependent_variable", "moderator", "moderator2", "mediator", "cluster_variable", "paired_with", "outcome", "group_by", "time_var")
LISTS = ("independent_variables", "controls", "variables", "mediators")
LISTS_OF_ITEMS = ("hypotheses", "descriptive", "explore", "predictive", "prescriptive", "text", "charts")


def tables(prof):
    """{dataset: description} of the files themselves (not of what LASDA merged from them)."""
    return {d.get("dataset") or d.get("file", ""): d for d in prof.get("datasets", []) if not d.get("error") and not d.get("combined")}


def several(prof):
    return len(tables(prof)) > 1


def only(prof, name):
    """The description of the one table an analysis uses (everything, when there is just one or it is not named)."""
    ds = [d for d in prof.get("datasets", []) if d.get("dataset") == name and not d.get("error")]
    return {**prof, "datasets": ds} if ds else prof


def _cols(d):
    return {c["name"]: c for c in d.get("columns", [])}


def every_item(plan):
    return [x for k in LISTS_OF_ITEMS for x in plan.get(k) or []]


def extra_names(prof):
    """Names an analysis may use although no file has them: amount_sum, n_purchases, source_file."""
    ts = tables(prof)
    return ({f"{c}_{how}" for d in ts.values() for c, x in _cols(d).items() if x.get("mean") is not None for how in HOWS}
            | {f"n_{t}" for t in ts} | {SOURCE}) if len(ts) > 1 else set()


def variables(x, names=()):
    out = [x[k] for k in SCALARS if x.get(k)] + [v for k in LISTS for v in x.get(k) or []]
    if "outcome" not in x and "dependent_variable" not in x and "group_by" not in x:   # a chart: also the names in its text
        out += [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_]*", x.get("question", "")) if w in names]
    return list(dict.fromkeys(out))


def _rename(x, new):
    """Use other names for some variables everywhere in one analysis."""
    for k in SCALARS:
        if x.get(k) in new:
            x[k] = new[x[k]]
    for k in LISTS:
        if x.get(k):
            x[k] = list(dict.fromkeys(new.get(v, v) for v in x[k]))
    for k in ("costs", "bounds"):
        if x.get(k):
            x[k] = {new.get(v, v): y for v, y in x[k].items()}
    for s in x.get("scenarios") or []:
        s["changes"] = {new.get(v, v): y for v, y in s["changes"].items()}
    if "outcome" not in x and "dependent_variable" not in x and "group_by" not in x:
        x["question"] = re.sub(r"[A-Za-z][A-Za-z0-9_]*", lambda m: new.get(m.group(0), m.group(0)), x.get("question", ""))


# ---------- Checking links on the data ----------

CHECK_SCRIPT = r'''
import json, sys
from pathlib import Path
import pandas as pd
args = json.load(open(sys.argv[1], encoding="utf-8"))
data = {}
def get(name):
    if name not in data:
        data[name] = pd.read_csv(Path(args["folder"]) / f"{name}.csv", low_memory=False)
    return data[name]
out = []
for c in args["checks"]:
    a, b = get(c["base"])[[l for l, r in c["on"]]].copy(), get(c["other"])[[r for l, r in c["on"]]].copy()
    b.columns = a.columns = [f"k{i}" for i in range(len(c["on"]))]
    text = [i for i, k in enumerate(a.columns) if pd.api.types.is_numeric_dtype(a[k]) != pd.api.types.is_numeric_dtype(b[k])]
    for i in text:
        a[f"k{i}"], b[f"k{i}"] = a[f"k{i}"].astype(str), b[f"k{i}"].astype(str)
    b = b.dropna()
    keys = b.drop_duplicates()
    matched = int(a.dropna().merge(keys, how="inner").shape[0])
    out.append({"one_per_key": len(keys) == len(b), "matched": matched, "rows": len(a), "text": text,
                "groups": int(a.dropna().drop_duplicates().shape[0])})
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
'''


def check_links(folder, checks):
    """For each {base, other, on: [[base column, other column]]}: is the other file unique per key, how many rows match."""
    if not checks:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        script, args_f, out_f = Path(tmp) / "links.py", Path(tmp) / "args.json", Path(tmp) / "out.json"
        script.write_text(CHECK_SCRIPT, encoding="utf-8")
        args_f.write_text(json.dumps({"folder": str(folder), "checks": checks}), encoding="utf-8")
        r = subprocess.run([analysis_python(), "-I", str(script), str(args_f), str(out_f)], capture_output=True, text=True,
                           timeout=600, **_no_window())
        if r.returncode != 0 or not out_f.exists():
            raise RuntimeError("Could not check how the files are linked:\n" + (r.stderr or r.stdout)[-1200:])
        return json.loads(out_f.read_text(encoding="utf-8"))


def _is_id(name):
    return name == "id" or name.endswith("_id")


def _key_choices(base, other, asked):
    """Possible linking columns, the researcher's or the model's own first: [[(base column, other column)]]."""
    a, b = _cols(base), _cols(other)
    out = []
    pairs = [tuple(p.strip() for p in (s.split("=", 1) if "=" in s else (s, s))) for s in asked]
    pairs = [(l, r) if l in a and r in b else (r, l) for l, r in pairs]
    pairs = [(l, r) for l, r in pairs if l in a and r in b]
    if pairs:
        out.append(pairs)
    decimal = lambda c: c.get("mean") is not None and not c.get("integer") and c.get("kind") == "numeric"   # noqa: E731
    shared = sorted((c for c in a if c in b and not decimal(a[c]) and not decimal(b[c])), key=lambda c: (not _is_id(c), -(a[c].get("n_unique") or 0)))
    out += [[(c, c)] for c in shared]
    if len(shared) > 1:
        out.append([(c, c) for c in shared])
    return out, bool(pairs)


def find_link(folder, base, other, asked=()):
    """How to add `other` to the rows of `base`: {"on", "many", "matched", "rows", "text", "groups"}, or None."""
    choices, own = _key_choices(base, other, list(asked))
    found = check_links(folder, [{"base": base["dataset"], "other": other["dataset"], "on": on} for on in choices])
    links = [{"on": [list(p) for p in on], "many": not f["one_per_key"], **{k: f[k] for k in ("matched", "rows", "text", "groups")}}
             for on, f in zip(choices, found)]
    if own:
        return links[0]
    links = [x for x in links if x["matched"]]
    single = [x for x in links if len(x["on"]) == 1]
    ids = [x for x in single if _is_id(x["on"][0][0])]
    return next((x for x in ids if not x["many"]), None) or next((x for x in ids), None) \
        or next((x for x in single if not x["many"]), None) or next((x for x in links if len(x["on"]) > 1 and not x["many"]), None) \
        or next((x for x in single if x["groups"] == x["rows"]), None)


# ---------- The plan: which table each analysis uses ----------

MERGE_WORDS = re.compile(r"\b(merg|join|combin|link|match|stack|append|put .*together)", re.I)
NOT_WORDS = re.compile(r"\b(not|never|without|don't|dont)\b", re.I)
FILES_WORDS = re.compile(r"\b(files|datasets|data sets|tables|sheets)\b", re.I)


def asked_for(text, files):
    """Does the researcher's own text ask to merge these files? Only then are files merged.
    files: descriptions of the files; the sentence must name them all, or speak of "the files" in general."""
    def names(d, sentence):
        short = re.sub(r"\.[A-Za-z0-9]{1,8}(\.gz)?$", "", d["file"].rsplit("/", 1)[-1])
        return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", sentence, re.I) for n in (d["dataset"], d["file"], short))
    for s in re.split(r"\n|(?<=[.!?;])\s", text or ""):
        if MERGE_WORDS.search(s) and not NOT_WORDS.search(s):
            named = [names(d, s) for d in files]
            if all(named) or (not any(named) and FILES_WORDS.search(s)):
                return True
    return False


def arrange(plan, prof, folder, words=""):
    """Give every analysis its table ("data"). Files are never merged on LASDA's own account, only where the
    researcher's instruction (`words`) says so. Without that, an analysis that needs variables from several files is left
    out ("waiting") and a warning says what to write. plan["combined"] holds the tables to make. Returns (combined, warnings)."""
    ts = tables(prof)
    cols = {t: _cols(d) for t, d in ts.items()}
    names = {c for x in cols.values() for c in x} | extra_names(prof)
    wishes = [w for w in plan.get("combined") or [] if isinstance(w, dict)]
    joined, stacked, warnings, links, merges = {}, {}, [], {}, {}

    def owner(v):   # amount_sum -> (purchases, amount, sum); n_purchases -> (purchases, "", "size")
        for t, c in cols.items():
            stem, _, how = v.rpartition("_")
            if how in HOWS and stem in c and c[stem].get("mean") is not None:
                return t, stem, how
        return (v[2:], "", "size") if v.startswith("n_") and v[2:] in ts else None

    def link(base, other):
        if (base, other) not in links:
            asked = next((w["on"] for w in wishes if {base, other} <= set(w["files"]) and w["on"]), [])
            links[base, other] = find_link(folder, ts[base], ts[other], asked)
        return links[base, other]

    def allowed(key, files, x):
        m = merges.setdefault(key, {"id": key, "files": [ts[t]["file"] for t in files], "needed_by": [], "summaries": [],
                                    "approved": asked_for(words, [ts[t] for t in files])})
        if x["id"] not in m["needed_by"]:
            m["needed_by"].append(x["id"])
        return m["approved"]

    for x in every_item(plan):
        x["waiting"] = []
        vs = variables(x, names)
        hint = str(x.get("data") or "")
        wish = next((w for w in wishes if w["name"] and w["name"] == hint), None)
        known = [v for v in vs if any(v in c for c in cols.values())]
        summed = {v: owner(v) for v in vs if v not in known and owner(v)}
        # 1. the same variables in several files, compared: the files under each other
        if (SOURCE in vs or hint.startswith("files_stacked") or (wish and wish["how"] == "stack")) and not any(SOURCE in c for c in cols.values()):
            want = [t for t in (wish or {}).get("files", []) if t in ts] or list(ts)
            files = [t for t in want if all(v in cols[t] for v in known)]
            if len(files) > 1:
                key = "stack:" + "+".join(files)
                if allowed(key, files, x):
                    spec = stacked.setdefault(key, {"name": "files_stacked" + (f"_{len(stacked) + 1}" if stacked else ""), "how": "stack",
                                                    "files": files, "columns": [c for c in cols[files[0]] if all(c in cols[t] for t in files)]})
                    x["data"] = spec["name"]
                else:
                    x["data"], x["waiting"] = files[0], [key]
                continue
        # 2. everything is in one file
        homes = [t for t in ts if all(v in cols[t] for v in known)]
        if homes and not summed:
            x["data"] = hint if hint in homes else homes[0]
            continue
        # 3. from several files: the rows are those of the file with the outcome
        outcome = x.get("dependent_variable") or x.get("outcome") or ""
        base_hint = hint.removesuffix("_merged") if hint.endswith("_merged") else ((wish or {}).get("files") or [hint])[0]

        def score(t):
            return (10 * (outcome in cols[t]) + 5 * (t == base_hint) + sum(v in cols[t] for v in known)
                    - 8 * any(o[0] == t for o in summed.values()))
        base = max(ts, key=score)
        x["data"], uses = base, []
        for v in [v for v in known if v not in cols[base]] + list(summed):
            t, col, how = summed.get(v) or (next((u[1] for u in uses if v in cols[u[1]]), None) or next(t for t in ts if v in cols[t]), v, "")
            found = link(base, t)
            if not found or not found["matched"]:
                warnings.append(f"{x['id']} is left out: {v} is in {ts[t]['file']}, but " + (
                    f"its rows do not match those of {ts[base]['file']}." if found else
                    f"{ts[t]['file']} and {ts[base]['file']} share no column that links their rows.")
                    + " Merge the files in Step 4, or say in your instruction which columns link them.")
                x["waiting"] = ["-"]
                break
            if not how and found["many"]:   # several rows per case: one number per case is needed
                if cols[t][col].get("mean") is None:
                    warnings.append(f"{x['id']} is left out: {ts[t]['file']} has several rows per {found['on'][0][0]}, and {v} is "
                                    "not a number LASDA can average. Summarise it in Step 4 first.")
                    x["waiting"] = ["-"]
                    break
                how = "mean"
            uses.append((v, t, col, how, found))
        if x["waiting"]:
            continue
        keys = {t: f"{base}+{t}" for _, t, *_ in uses}
        ok = {t: allowed(k, [base, t], x) for t, k in keys.items()}
        for v, t, col, how, found in uses:
            m = merges[keys[t]]
            m.setdefault("link", found)
            as_ = v if v in summed else f"{col}_{how}"
            if how and (found["many"] or how == "size") and as_ not in m["summaries"]:
                m["summaries"].append(as_)
        x["waiting"] = [keys[t] for t in keys if not ok[t]]
        if x["waiting"]:
            continue
        spec, new = joined.setdefault(base, {"name": f"{base}_merged", "how": "join", "base": base, "with": {}}), {}
        x["data"] = spec["name"]
        for v, t, col, how, found in uses:
            part = spec["with"].setdefault(t, {**found, "data": t, "summaries": {}})
            if not found["many"] and how != "size":
                if v in summed:   # one row per case after all: the value itself
                    new[v] = col
                if v in (x.get("independent_variables") or []):
                    _grouped(x, v, base, found, ts, plan, warnings)
                continue
            if v not in summed:
                new[v] = f"{col}_{how}"
                fix = {"asked": f"{x['id']}: {v}", "done": new[v], "why":
                       f"{ts[t]['file']} has several rows per {found['on'][0][0]}, so LASDA uses the average for each. "
                       f"For another summary write {v}_sum, {v}_min or {v}_max."}
                if x.get("enabled", True) and fix not in plan.setdefault("corrections", []):
                    plan["corrections"].append(fix)
            part["summaries"][new.get(v, v)] = [col, how]
        _rename(x, new)
    for s in joined.values():
        s["with"] = list(s["with"].values())
    combined = list(joined.values()) + list(stacked.values())
    for s in combined:
        s["text"] = in_words(s, ts)
    plan["combined"] = combined
    for k in LISTS_OF_ITEMS:   # the model's own ideas that would need a merge nobody asked for are dropped
        plan[k] = [x for x in plan.get(k) or [] if not (x["waiting"] and x.get("suggested") and not x.get("enabled"))]
    left = {x["id"] for x in every_item(plan) if x["waiting"]}
    for m in merges.values():
        ids = [i for i in m["needed_by"] if i in left]
        if ids and not m["approved"]:
            warnings.append(how_to_ask(m, ids))
    return combined, list(dict.fromkeys(warnings))


def how_to_ask(m, ids):
    """Why an analysis is left out and the sentence that would bring it in: merging is the researcher's decision."""
    f, start = m.get("link"), f"{' and '.join(ids)} {'is' if len(ids) == 1 else 'are'} left out: "
    if not f:
        return (f"{start}this compares {' and '.join(m['files'])}, and LASDA puts files together only if you say so. To include it, add to your "
                f"instruction: Stack the files {' and '.join(m['files'])}.")
    key = " and ".join(l if l == r else f"{l} = {r}" for l, r in f["on"])
    a, b = m["files"]
    return (f"{start}the variables are in {a} and {b}, and LASDA merges files only if you say so. To include it, add to your "
            f"instruction: Merge {b} into {a} by {key}. ({f['matched']:,} of {f['rows']:,} rows of {a} have a match"
            + (f"; {b} has several rows per {key}, so LASDA would use {', '.join(m['summaries'])}" if f["many"] and m["summaries"] else "") + ".)")


def _grouped(x, v, base, link, ts, plan, warnings):
    """A predictor that comes from a file with one row per group: the cases of one group are not independent."""
    key = link["on"][0][0]
    if link["groups"] >= link["rows"] or x.get("cluster_variable") or len(link["on"]) > 1 or key == x.get("dependent_variable"):
        return
    if link["groups"] >= 20:
        x["cluster_variable"] = key
        if x.get("enabled", True):
            plan.setdefault("corrections", []).append({
                "asked": f"{x['id']}: {v} for every row of {ts[base]['file']}", "done": f"cases are grouped by {key}",
                "why": f"{v} has one value per {key}, so rows with the same {key} are not independent."})
    else:
        warnings.append(f"{x['id']}: {v} has one value per {key}, and there are only {link['groups']} different {key}. "
                        "Read this result with care: it compares few groups.")


def in_words(s, ts):
    """One plain line about a combined table, for the refined instruction (5.5) and the report."""
    if s["how"] == "stack":
        return (f"{s['name']}: the rows of {' and '.join(ts[t]['file'] for t in s['files'])} under each other; {SOURCE} says which file "
                "a row came from.")
    parts = []
    for w in s["with"]:
        key = " and ".join(l if l == r else f"{l} = {r}" for l, r in w["on"])
        what = f" ({', '.join(w['summaries'])} per {key})" if w["many"] else ""
        parts.append(f"{ts[w['data']]['file']}{what}, linked by {key}: {w['matched']:,} of {w['rows']:,} rows match")
    return f"{s['name']}: the rows of {ts[s['base']]['file']} with " + ", and ".join(parts) + "."


def python_code(s):
    """The pandas lines that make one combined table (the same in prepare_data.py and analysis.py)."""
    name = s["name"]
    if s["how"] == "stack":
        rows = ", ".join(f"{t}.assign({SOURCE}={t!r})" for t in s["files"])
        return [f"# {s['text']}", f"{name} = pd.concat([{rows}], ignore_index=True)[{s['columns'] + [SOURCE]!r}]"]
    out, left = [f"# {s['text']}"], s["base"]
    for w in s["with"]:
        t, keys = w["data"], [l for l, _ in w["on"]]
        add = f"_{t}"
        rename = {r: l for l, r in w["on"] if l != r}
        line = f"{add} = {t}" + (f".rename(columns={rename!r})" if rename else "")
        for i in w["text"]:   # numbers in one file, text in the other
            line += f".assign(**{{{keys[i]!r}: lambda d: d[{keys[i]!r}].astype(str)}})"
            out.append(f"{name} = {left}.assign(**{{{keys[i]!r}: {left}[{keys[i]!r}].astype(str)}})")
            left = name
        out.append(line + f".dropna(subset={keys!r})")
        if w["many"]:   # one row per case: each number summarised, rows counted
            picks = ", ".join(f"{new}=({(col or keys[0])!r}, {how!r})" for new, (col, how) in w["summaries"].items())
            out.append(f"{add} = {add}.groupby({keys!r}).agg({picks}).reset_index()")
        elif w["summaries"]:
            out.append(f"{add} = {add}.assign({', '.join(f'{new}=1' for new in w['summaries'])})")
        out.append(f"{name} = {left}.merge({add}, on={keys!r}, how=\"left\", validate=\"many_to_one\", suffixes=(\"\", \"{add}\"))")
        for new, (_, how) in w["summaries"].items():
            if how == "size":
                out.append(f"{name}[{new!r}] = {name}[{new!r}].fillna(0).astype(int)")
        left = name
    return out


def clean_wishes(raw, ts=None):
    """The "combined" list as a model or the page sends it, in one shape. Finished tables (with "text") are kept as they are."""
    out = []
    for w in raw if isinstance(raw, list) else []:
        if not isinstance(w, dict):
            continue
        if w.get("text") and w.get("how") in ("join", "stack"):
            files = w.get("files") or [w.get("base"), *[p.get("data") for p in w.get("with") or []]]
            on = w.get("on") or [f"{l}={r}" for p in (w.get("with") or [])[:1] for l, r in p.get("on", [])]
            out.append({**w, "files": files, "on": on})
            continue
        aslist = lambda v: [str(s).strip().strip("`") for s in (v if isinstance(v, list) else re.split(r"[,;]| and ", str(v or ""))) if str(s).strip()]   # noqa: E731
        files = [re.sub(r"\.[A-Za-z]{1,8}$", "", f) for f in aslist(w.get("files"))]
        out.append({"name": str(w.get("name") or "").strip(), "files": files, "on": aslist(w.get("on")),
                    "how": "stack" if str(w.get("how") or "").strip().lower().startswith("stack") else "join"})
    return out


def resolve(plan, prof):
    """Near-miss names of summaries ("Amount_Sum") put right, so the plan's own name check accepts them."""
    names = extra_names(prof)
    low = {n.lower(): n for n in names}
    for x in every_item(plan):
        _rename(x, {v: low[v.lower()] for v in variables(x) if v not in names and v.lower() in low})


PROMPT = """## Several data files
- Each analysis uses variables of one file where possible. If the researcher's request needs variables from different
  files, use their exact names; LASDA then checks whether the researcher wants the files merged. Never write a merge yourself,
  and never swap a variable for another one to avoid it.
- If the other file has several rows per case (e.g. purchases of a customer), name the summary per case by adding _sum,
  _mean, _min or _max to the variable (amount_sum), or n_<dataset> for the number of rows.
- To compare files that hold the same variables (e.g. two years or waves), use the variable source_file as the group: it says
  which file a row came from.
- Only if the researcher says by which column the files are linked, add to the JSON: "combined": [{"name": "",
  "how": "join | stack", "files": ["dataset whose rows are the cases", "other dataset"], "on": ["linking column"]}].
- Every hypothesis and item also has "data": the dataset with its outcome."""
