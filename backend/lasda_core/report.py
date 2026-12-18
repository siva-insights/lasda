"""The Word report. Tables and figures come straight from the files the analysis code wrote; the model only writes
prose, and any number in that prose that does not match a computed value is highlighted for the reader to check."""
import math
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ACCENT = RGBColor(0x23, 0x46, 0xC4)
_NUM = re.compile(r"(?<![\w.])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE]-?\d+)?")


def _fmt(x, p=False):
    from .engine import fmt
    return fmt(x, p)


def _close(x, v, dec):
    if v is None or not math.isfinite(v):   # an infinite or missing value in a table matches nothing
        return False
    for cand in (v, v * 100, abs(v), abs(v) * 100):
        if dec is None:
            if round(cand) == x:
                return True
        elif abs(round(cand, dec) - x) <= 10 ** -dec * 1.01:
            return True
    return False


def unverified_numbers(text, allowed):
    bad = []
    for m in _NUM.finditer(text or ""):
        s = m.group(0).replace(",", "").replace("−", "-")
        try:
            x = abs(float(s))
        except ValueError:
            continue
        if x.is_integer() and (x <= 10 or 1900 <= x <= 2100):
            continue  # small counts, ordinals, years
        if "e" in s.lower():  # scientific notation, e.g. a tiny p-value: match to the shown precision
            if any(v and abs(abs(v) - x) <= x * 0.006 for v in allowed):
                continue
            bad.append(m.group(0))
            continue
        dec = len(s.split(".")[1]) if "." in s else None
        if not any(_close(x, v, dec) for v in allowed):
            bad.append(m.group(0))
    return bad


def _para(doc, text, allowed, flagged, style=None):
    p = doc.add_paragraph(style=style)
    text = str(text or "").strip()
    bad = set(unverified_numbers(text, allowed)) if allowed is not None else set()
    if not bad:
        p.add_run(text)
        return p
    flagged.update(bad)
    pos = 0
    for m in _NUM.finditer(text):
        if m.group(0) in bad:
            p.add_run(text[pos:m.start()])
            r = p.add_run(m.group(0))
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            pos = m.end()
    p.add_run(text[pos:])
    return p


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _table(doc, rows, max_cols=10, font=8.5):
    rows = [r[:max_cols] for r in rows if r]
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncols)
    try:
        t.style = "Table Grid"
    except Exception:
        pass
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        for j in range(ncols):
            cell = t.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(r[j]) if j < len(r) else "")
            run.font.size = Pt(font)
            if i == 0:
                run.bold = True
                _shade(cell, "EEF3FD")
    doc.add_paragraph()


def _heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = ACCENT
    return h


def _verbatim(doc, text, empty="(left empty)"):
    """The researcher's text exactly as entered: every character and line break kept, in a shaded box."""
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F4F7")
    pPr.append(shd)
    if not text:
        r = p.add_run(empty)
        r.italic = True
        return p
    for i, line in enumerate(text.split("\n")):
        if i:
            p.add_run().add_break()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(9.5)
    return p


def _approval_text(meta):
    when = (meta.get("brief") or {}).get("approved_at")
    if not when:
        return "The researcher approved the analysis plan before any code ran."
    try:
        from datetime import datetime
        dt = datetime.fromisoformat(when.replace("Z", "+00:00"))
        when = dt.strftime("%Y-%m-%d %H:%M UTC") if dt.utcoffset() is not None else dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        pass
    return f"The researcher approved the analysis plan on {when}, before any code ran."


def _research_brief(doc, meta):
    brief = meta.get("brief") or {}
    _heading(doc, "Research brief (as entered by the researcher)")
    doc.add_paragraph("The text below is reproduced exactly as the researcher typed it into LASDA, without editing. "
                      "The model drafted the analysis plan from it; the researcher reviewed, edited and approved that "
                      "plan (Appendix A).")
    doc.add_paragraph().add_run("Hypotheses").bold = True
    _verbatim(doc, brief.get("hypotheses", ""), "(left empty: LASDA proposed exploratory research questions)")
    doc.add_paragraph().add_run("General instructions").bold = True
    _verbatim(doc, brief.get("instructions", ""))
    p = doc.add_paragraph()
    p.add_run("Approval. ").bold = True
    p.add_run(_approval_text(meta) + f" Model: {meta['model']}. Analysis language: {meta['language']}. "
              f"Significance level: {meta['alpha']}. Seed: {meta['seed']}. Example data rows shared with the model: "
              f"{'yes (five per file)' if meta.get('include_samples') else 'no'}.")


def _approved_plan_appendix(doc, plan, meta):
    _heading(doc, "Appendix A: Analysis plan approved by the researcher")
    doc.add_paragraph(_approval_text(meta) + " Every field is shown exactly as approved.")
    rows = [("Report title", plan.get("title", "")), ("Data preparation", plan.get("data_preparation", "")),
            ("Descriptive statistics", plan.get("descriptives", "")),
            ("Figures", "\n".join(plan.get("figures") or []))]
    for label, value in rows:
        doc.add_paragraph().add_run(label).bold = True
        _verbatim(doc, value, "(none)")
    for h in plan.get("hypotheses", []):
        doc.add_paragraph().add_run(f"Hypothesis {h['id']}").bold = True
        _verbatim(doc, "\n".join([
            f"Statement: {h.get('statement', '')}",
            f"Outcome (dependent variable): {h.get('dependent_variable', '')}",
            f"Predictors: {', '.join(h.get('independent_variables') or []) or 'none'}",
            f"Controls: {', '.join(h.get('controls') or []) or 'none'}",
            f"Test or model: {h.get('test', '')}",
            f"Expected direction: {h.get('expected_direction', '')}",
            f"Key quantity: {h.get('key_quantity', '')}",
            f"Assumption checks: {h.get('assumption_checks', '')}",
        ]))


def _is_data_part(name):
    return name == "prep_log" or name.startswith("eda_") or name == "descriptives"


def _data_chapter(doc, raw_prof, prepared, tables, figures, state, allowed, flagged):
    """Part 1: how the files became one dataset, what was cleaned, and what the exploratory analysis shows."""
    from .engine import table_cell
    _heading(doc, "Part 1: Data preparation and exploratory analysis")
    if raw_prof and raw_prof.get("datasets"):
        frows = [["Data file", "Rows", "Columns"]]
        for d in raw_prof["datasets"]:
            if not d.get("error"):
                frows.append([d["file"], f"{d['rows']:,}", str(len(d["columns"]))])
        doc.add_paragraph().add_run("Data files").bold = True
        _table(doc, frows)
    prep = state.get("prep") or {}
    doc.add_paragraph().add_run("Data preparation plan (approved by the researcher)").bold = True
    doc.add_paragraph(f"Combining the files: {prep.get('combine', '')}")
    for title, key in (("Steps", "steps"), ("New variables", "new_variables"), ("Exclusions", "exclusions")):
        items = prep.get(key) or []
        if items:
            doc.add_paragraph().add_run(title).italic = True
            for x in items:
                doc.add_paragraph(str(x), style="List Bullet")
    if state.get("data_approved_at"):
        doc.add_paragraph(f"The researcher approved the prepared data on {state['data_approved_at']}.").runs[0].italic = True
    doc.add_paragraph(f"The prepared analysis dataset has {state.get('prepared_rows', 0):,} rows (see the data files "
                      "above for the rows in each file).")
    log = next((t for t in tables if t["name"] == "prep_log"), None)
    if log:
        doc.add_paragraph().add_run("Preparation log").bold = True
        _table(doc, [log["rows"][0]] + [[table_cell(c) for c in r] for r in log["rows"][1:31]])
    for sec in state.get("sections", []):
        if sec.get("key") in ("prepare", "eda") and sec.get("summary"):
            doc.add_paragraph(f"{sec['title']} code: {sec['summary']}", style="List Bullet")
    if prepared and prepared.get("datasets"):
        d = prepared["datasets"][0]
        vrows = [["Variable", "Type", "Missing %", "Mean", "SD", "Min", "Max"]]
        for c in d.get("columns", [])[:40]:
            vrows.append([c["name"], c["kind"], f"{c['missing_pct']}", _fmt(c.get("mean")), _fmt(c.get("sd")),
                          _fmt(c.get("min")), _fmt(c.get("max"))])
        doc.add_paragraph().add_run("The prepared dataset (analysis_data)").bold = True
        _table(doc, vrows)

    _heading(doc, "Exploratory data analysis", level=2)
    titles = {"descriptives": "Descriptive statistics", "eda_missing": "Missing values", "eda_categories": "Category balance",
              "eda_outliers": "Extreme values", "eda_correlations": "Correlations"}
    for t in sorted((t for t in tables if t["name"] == "descriptives" or t["name"].startswith("eda_")),
                    key=lambda t: list(titles).index(t["name"]) if t["name"] in titles else 99):
        doc.add_paragraph().add_run("Table: " + titles.get(t["name"], t["name"].replace("_", " "))).bold = True
        _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:31]])
    for f in figures:
        if f.stem.startswith("eda_"):
            doc.add_picture(str(f), width=Inches(5.2))
            doc.add_paragraph(f"Figure: {f.stem[4:].replace('_', ' ')}").runs[0].italic = True
    if state.get("data_flags"):
        doc.add_paragraph().add_run("LASDA's data checks").bold = True
        for f in state["data_flags"]:
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(f).font.highlight_color = WD_COLOR_INDEX.YELLOW
    notes = state.get("notes") or {}
    if notes.get("observations"):
        doc.add_paragraph().add_run("What the exploratory analysis shows").bold = True
        for o in notes["observations"]:
            _para(doc, o, allowed, flagged, style="List Bullet")
    if notes.get("concerns"):
        doc.add_paragraph().add_run("To consider before modelling").bold = True
        for c in notes["concerns"]:
            p = _para(doc, c, allowed, flagged, style="List Bullet")
            for r in p.runs:
                r.font.highlight_color = r.font.highlight_color or WD_COLOR_INDEX.YELLOW


def _new_doc():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    return doc


def build_data_report(path, raw_prof, prepared, tables, figures, state):
    """The Word document after Step 3: the research brief and Part 1. Step 5 adds the analysis as Part 2."""
    allowed = set()
    for t in tables:
        for row in t["rows"]:
            for c in row:
                try:
                    allowed.add(float(c))
                except (TypeError, ValueError):
                    pass
    for d in (raw_prof or {}).get("datasets", []) + (prepared or {}).get("datasets", []):
        if not d.get("error"):
            allowed.update({float(d.get("rows", 0)), float(len(d.get("columns", [])))})
    doc = _new_doc()
    flagged = set()
    name = (state.get("info_config") or {}).get("analysis_name") or "Analysis"
    title = doc.add_heading(f"{name}: data preparation and exploratory analysis", level=0)
    for r in title.runs:
        r.font.color.rgb = ACCENT
    p = doc.add_paragraph()
    p.add_run("Part 1 of the LASDA report. ").bold = True
    p.add_run("Review it, then approve the prepared data in LASDA (Step 3). The analysis is added as Part 2 of this "
              "document in Step 5. Tables and figures come from the preparation code's output; numbers in the model's "
              "notes that do not match a computed value are highlighted.")
    brief = state.get("brief") or {}
    meta = {"brief": brief, "model": state.get("models", ""), "language": codegen_label(state.get("language")),
            "alpha": state.get("alpha"), "seed": state.get("seed"), "include_samples": brief.get("include_samples")}
    _research_brief(doc, meta)
    _data_chapter(doc, raw_prof, prepared, tables, figures, state, allowed, flagged)
    doc.save(path)


def codegen_label(language):
    return {"python": "Python", "r": "R", "stata": "Stata"}.get(language or "python", "Python")


def build_report(path, plan, prof, decisions, tables, figures, narrative, meta, allowed):
    from .engine import table_cell
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    flagged = set()
    hyp_text = narrative.get("hypotheses") if isinstance(narrative.get("hypotheses"), dict) else {}

    title = doc.add_heading(plan.get("title") or "Data analysis report", level=0)
    for r in title.runs:
        r.font.color.rgb = ACCENT
    sub = doc.add_paragraph()
    label = f"Analysis: {meta['analysis_name']} · " if meta.get("analysis_name") else ""
    sub.add_run(f"{label}Prepared with LASDA (local LLM assisted systematic data analysis) · {meta['date']}").italic = True

    note = doc.add_paragraph()
    note.add_run("How to read this report. ").bold = True
    note.add_run(
        f"The analysis code was written by {meta['model']} from a plan the researcher approved, and run in "
        f"{meta['language']} ({meta['attempts']} attempt{'s' if meta['attempts'] != 1 else ''}). Every table and figure "
        "comes directly from that code's output. The prose was written by the model from those results; numbers in "
        "the prose that LASDA could not match to a computed value are highlighted in yellow. Check the replication "
        "code before relying on the findings.")

    _research_brief(doc, meta)

    has_part1 = bool(meta.get("prep"))
    if has_part1:
        _data_chapter(doc, meta.get("raw_profile"), prof, tables, figures, meta["prep"], allowed, flagged)
        _heading(doc, "Part 2: Analysis")

    _heading(doc, "1. Summary")
    if narrative.get("executive_summary"):
        _para(doc, narrative["executive_summary"], allowed, flagged)
    has_robust = any(d["robust_total"] for d in decisions)
    rows = [["Hypothesis", "Test", "Estimate", "95% CI", "p", "n", "Decision"] + (["Robustness"] if has_robust else [])]
    for d in decisions:
        ci = (f"[{_fmt(d['ci_lower'])}, {_fmt(d['ci_upper'])}]" if d["ci_lower"] is not None and d["ci_upper"] is not None
              else "")
        rows.append([f"{d['id']}: {d['statement']}"[:160], d["test"], _fmt(d["estimate"]), ci,
                     _fmt(d["p_value"], p=True), _fmt(d["n"]), d["decision"]]
                    + ([f"holds in {d['robust_holds']} of {d['robust_total']}" if d["robust_total"] else "–"] if has_robust else []))
    if decisions:
        _table(doc, rows, font=8.5)
    if any(d["holm_p"] is not None for d in decisions):
        hrows = [["Hypothesis", "p", "Holm-adjusted p", "Decision after correction"]]
        for d in decisions:
            if d["holm_p"] is not None:
                hrows.append([d["id"], _fmt(d["p_value"], p=True), _fmt(d["holm_p"], p=True), d["holm_decision"]])
        doc.add_paragraph().add_run("Correction for testing several hypotheses (Holm)").bold = True
        _table(doc, hrows)
    if decisions:
        doc.add_paragraph(f"Decision rule: p < {meta['alpha']} with the estimate in the expected direction.").runs[0].italic = True

    _heading(doc, "2. Data")
    if narrative.get("data_description"):
        _para(doc, narrative["data_description"], allowed, flagged)
    used = set()
    for h in plan["hypotheses"]:
        used.update([h["dependent_variable"], *h["independent_variables"], *h["controls"]])
    for d in prof["datasets"]:
        if d.get("error"):
            continue
        doc.add_paragraph(f"Dataset {d['dataset']} (file {d['file']}): {d['rows']:,} rows, {len(d['columns'])} columns.")
        cols = [c for c in d["columns"] if c["name"] in used] or d["columns"][:25]
        vrows = [["Variable", "Type", "Missing %", "Mean", "SD", "Min", "Max"]]
        for c in cols:
            vrows.append([c["name"], c["kind"], f"{c['missing_pct']}", _fmt(c.get("mean")), _fmt(c.get("sd")),
                          _fmt(c.get("min")), _fmt(c.get("max"))])
        _table(doc, vrows)

    _heading(doc, "3. Method")
    if narrative.get("methods"):
        _para(doc, narrative["methods"], allowed, flagged)
    if plan.get("data_preparation"):
        doc.add_paragraph().add_run("Data preparation (approved plan)").bold = True
        for line in str(plan["data_preparation"]).splitlines():
            if line.strip():
                doc.add_paragraph(line.strip(), style="List Bullet")
    for h in plan["hypotheses"]:
        p = doc.add_paragraph()
        p.add_run(f"{h['id']}. ").bold = True
        p.add_run(f"{h['statement']} Test: {h['test']}. Outcome: {h['dependent_variable']}. "
                  f"Predictors: {', '.join(h['independent_variables']) or 'none'}. "
                  f"Controls: {', '.join(h['controls']) or 'none'}. Expected direction: {h['expected_direction']}.")
        if h.get("assumption_checks"):
            p.add_run(f" Assumption checks: {h['assumption_checks']}.")

    if meta.get("sections"):
        doc.add_paragraph().add_run("What the analysis code does").bold = True
        for sec in meta["sections"]:
            if sec.get("summary"):
                doc.add_paragraph(f"{sec['title']}: {sec['summary']}", style="List Bullet")
            elif sec.get("status") == "failed":
                doc.add_paragraph(f"{sec['title']}: not analysed (the code could not be made to work).", style="List Bullet")
        flagged_checks = [x for x in meta["sections"] if (x.get("plan_check") or {}).get("matches") is False]
        if flagged_checks:
            p = doc.add_paragraph()
            r = p.add_run("Plan check: the reviewing model thought these sections may not match the approved plan: " +
                          "; ".join(f"{x['title']}: {x['plan_check']['issue']}" for x in flagged_checks) +
                          ". Review that code before relying on these results.")
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW

    _heading(doc, "4. Results")
    fig_by_name = {f.stem: f for f in figures}
    shown_tables, shown_figs = set(), set()
    if has_part1:   # the data tables and charts are in Part 1
        shown_tables.update(t["name"] for t in tables if _is_data_part(t["name"]))
        shown_figs.update(n for n in fig_by_name if n.startswith("eda_"))
    desc = next((t for t in tables if t["name"] == "descriptives"), None)
    if desc and not has_part1:
        doc.add_paragraph().add_run("Table: Descriptive statistics").bold = True
        _table(doc, [desc["rows"][0]] + [[table_cell(c) for c in r] for r in desc["rows"][1:31]])
        shown_tables.add("descriptives")
    items_text = narrative.get("items") or {}

    def show_item(x, exploratory, note=""):
        doc.add_paragraph().add_run(f"{x['id']}: {x.get('question') or ''}").bold = True
        if exploratory:
            note = ("Exploratory: found in one half of the data and re-checked in the other; a pattern here "
                    "suggests a hypothesis to test on new data, it does not prove it.")
        if note:
            doc.add_paragraph(note).runs[0].italic = True
        if items_text.get(x["id"]):
            _para(doc, items_text[x["id"]], allowed, flagged)
        key = x["id"].lower() + "_"
        first = ("test", "models", "forecast", "importance", "checks")   # predictive: the honest score first
        mine = sorted((t for t in tables if t["name"].lower().startswith(key)),
                      key=lambda t: (first.index(t["name"].lower()[len(key):]) if t["name"].lower()[len(key):] in first else 9, t["name"]))
        for t in mine:
            if t["name"] not in shown_tables:
                doc.add_paragraph().add_run(f"Table: {t['name'][len(key):].replace('_', ' ')}").bold = True
                _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:26]])
                shown_tables.add(t["name"])
        for name, f in fig_by_name.items():
            if name not in shown_figs and name.lower().startswith(key):
                doc.add_picture(str(f), width=Inches(5.6))
                doc.add_paragraph(f"Figure: {name[len(key):].replace('_', ' ')}").runs[0].italic = True
                shown_figs.add(name)

    if meta.get("descriptive"):
        _heading(doc, "Descriptive findings: what happened", level=2)
        for x in meta["descriptive"]:
            show_item(x, False)
    if decisions:
        _heading(doc, "Hypothesis tests: why it happened", level=2)
    for d in decisions:
        _heading(doc, f"{d['id']}: {d['decision']}", level=2)
        doc.add_paragraph(d["statement"]).runs[0].italic = True
        if hyp_text.get(d["id"]):
            _para(doc, hyp_text[d["id"]], allowed, flagged)
        key = d["id"].lower()
        for t in tables:
            if t["name"] not in shown_tables and t["name"].lower().startswith(key + "_"):
                doc.add_paragraph().add_run(f"Table: {t['name'].replace('_', ' ')}").bold = True
                _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:31]])
                shown_tables.add(t["name"])
        for name, f in fig_by_name.items():
            if name not in shown_figs and name.lower().startswith(key + "_"):
                doc.add_picture(str(f), width=Inches(5.8))
                doc.add_paragraph(f"Figure: {name.replace('_', ' ')}").runs[0].italic = True
                shown_figs.add(name)
        if d["robustness"]:
            doc.add_paragraph().add_run(
                f"Robustness checks: the result holds in {d['robust_holds']} of {d['robust_total']}").bold = True
            rrows = [["Check", "Estimate", "p", "n", "Agrees with the main test"]]
            for c in d["robustness"]:
                rrows.append([c["check"], _fmt(c["estimate"]), _fmt(c["p_value"], p=True), _fmt(c["n"]),
                              {True: "yes", False: "no", None: "–"}[c["agrees"]]])
            _table(doc, rrows)
        if len(d["all_rows"]) > 1:
            rrows = [["Test", "Estimate", "p", "n", "Note"]]
            for r in d["all_rows"][1:12]:
                rrows.append([r.get("test", ""), _fmt(r.get("estimate")), _fmt(r.get("p_value"), p=True),
                              _fmt(r.get("n")), str(r.get("note", ""))[:80]])
            doc.add_paragraph().add_run("Secondary tests and checks").bold = True
            _table(doc, rrows)
    if meta.get("predictive"):
        _heading(doc, "Predictive models: what is likely to happen", level=2)
        for x in meta["predictive"]:
            if x.get("kind") == "forecast":
                show_item(x, False, f"Forecasts {x.get('outcome')} from its own past. The last periods were held out; methods "
                          "were compared on earlier periods only (rolling origin), and the chosen method was scored once on the "
                          "held-out periods next to a seasonal naive baseline. Forecasts assume the past pattern continues.")
                continue
            show_item(x, False, f"Predicts {x.get('outcome')} for cases the model has not seen. Models were compared by "
                      "cross-validation on the training cases; the chosen model was scored once on held-out test cases, "
                      "next to a baseline that ignores every predictor. Importance and partial dependence show what the "
                      "model relies on, not what would happen if a predictor were changed.")
    if meta.get("explore"):
        _heading(doc, "Exploratory patterns (no hypothesis)", level=2)
        for x in meta["explore"]:
            show_item(x, True)
    rest_t = [t for t in tables if t["name"] not in shown_tables]
    rest_f = [f for n, f in fig_by_name.items() if n not in shown_figs]
    if rest_t or rest_f:
        _heading(doc, "Other tables and figures", level=2)
        for t in rest_t:
            doc.add_paragraph().add_run(f"Table: {t['name'].replace('_', ' ')}").bold = True
            _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:31]])
        for f in rest_f:
            doc.add_picture(str(f), width=Inches(5.8))
            doc.add_paragraph(f"Figure: {f.stem.replace('_', ' ')}").runs[0].italic = True

    _heading(doc, "Results review", level=2)
    concerns = meta.get("concerns") or []
    if concerns:
        doc.add_paragraph("Flagged for the researcher (nothing in the approved code was changed):").runs[0].italic = True
        for c in concerns:
            p = doc.add_paragraph(style="List Bullet")
            r = p.add_run(f"{c.get('hypothesis', 'general')}: {c.get('issue', '')} ({c.get('by', 'review')})")
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    else:
        doc.add_paragraph("No concerns were flagged by LASDA's checks or the reviewing model.")

    if narrative.get("discussion"):
        _heading(doc, "5. Discussion")
        for chunk in str(narrative["discussion"]).split("\n\n"):
            _para(doc, chunk, allowed, flagged)
    if narrative.get("limitations"):
        _heading(doc, "6. Limitations")
        _para(doc, narrative["limitations"], allowed, flagged)

    _approved_plan_appendix(doc, plan, meta)
    if meta.get("analysis_prompt"):
        _heading(doc, "Appendix A2: Analysis prompt")
        doc.add_paragraph("The prompt the analysis was written from, with the researcher's hypotheses, instructions and "
                          "robustness checks filled in, exactly as sent to the model.")
        _verbatim(doc, meta["analysis_prompt"])

    _heading(doc, "Appendix B: Reproducibility")
    for line in [
        f"Replication script: replication/{meta['script']} (complete, as run)."
        + (" SPSS syntax for the same analyses: replication/analysis.sps (written from the approved plan, not run by LASDA)."
           if "SPSS" in str(meta.get("language")) else ""),
        "Approved plan: replication/analysis_plan.json. Prompts and model replies: replication/lasda_log/.",
        f"Model: {meta['model']}{' (ran on this computer)' if meta['local'] else ''}.",
        f"Software: {meta['versions'] or meta['language']}. LASDA version {meta['lasda_version']}.",
        f"Random seed {meta['seed']}; significance level {meta['alpha']}; code attempts {meta['attempts']}.",
        f"Data folder: {meta['folder']}.",
    ]:
        doc.add_paragraph(line, style="List Bullet")
    if flagged:
        p = doc.add_paragraph()
        r = p.add_run(f"{len(flagged)} number(s) in the text could not be matched to a computed result and are "
                      "highlighted: " + ", ".join(sorted(flagged)) + ".")
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    doc.save(path)
    return sorted(flagged)
