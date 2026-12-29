"""The Word report. Tables and figures come straight from the files the analysis code wrote; the model only writes
prose, and any number in that prose that does not match a computed value is highlighted for the reader to check."""
import math
import re
from pathlib import Path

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
    # The first row is the header: screen readers announce it with each cell, and Word repeats it on every page
    tr_pr = t.rows[0]._tr.get_or_add_trPr()
    head = OxmlElement("w:tblHeader")
    head.set(qn("w:val"), "true")
    tr_pr.append(head)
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


def _is_id_column(c, rows):
    """An identifier: named like one (student_id, ID) with a different value in nearly every row."""
    name = str(c.get("name", "")).lower()
    named = name == "id" or name.endswith("_id") or name.startswith("id_")
    return named and rows and (c.get("n_unique") or 0) >= 0.9 * rows


def _variable_row(c, rows):
    if _is_id_column(c, rows):   # its mean or SD means nothing
        return [c["name"], "ID", f"{c['missing_pct']}", "", "", "", ""]
    return [c["name"], c["kind"], f"{c['missing_pct']}", _fmt(c.get("mean")), _fmt(c.get("sd")), _fmt(c.get("min")), _fmt(c.get("max"))]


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
    if (brief.get("analysis_instructions") or "").strip():
        doc.add_paragraph().add_run("Instructions for the analysis").bold = True
        _verbatim(doc, brief.get("analysis_instructions", ""))
    doc.add_paragraph().add_run("Report instructions").bold = True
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
            f"Assumptions: {h.get('assumption_checks', '')}",
        ]))


def _assumption_section(doc, rows):
    """The method's assumptions, each Pass, Fail, Not testable or Not needed; what a failure means and how to fix it."""
    if not rows:
        return
    fails = sum(r["result"] == "Fail" for r in rows)
    doc.add_paragraph().add_run("Assumption checks" + (f": {fails} need attention" if fails else ": none failed")).bold = True
    table = [["Assumption", "Result", "Check"]]
    for r in rows:
        table.append([r["assumption"], r["result"], r["detail"]])
    _table(doc, table)
    for r in rows:
        if r["result"] in ("Fail", "Not testable") and r.get("meaning"):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(f"{r['assumption']} ({r['result'].lower()}). ").bold = True
            p.add_run(f"{r['meaning']} How to fix: {r['fix']}" if r["result"] == "Fail" else
                      f"{r['meaning']} If it does not hold: {r['fix']}")


def _is_data_part(name):
    return name in ("prep_log", "lasda_recode_kept") or name.startswith("eda_")


def _data_chapter(doc, raw_prof, prepared, tables, figures, state, allowed, flagged):
    """Part 1: how the files became the cleaned dataset (Step 3) and LASDA's checks of it."""
    from .engine import table_cell
    _heading(doc, "Part 1: Data preprocessing")
    if raw_prof and raw_prof.get("datasets"):
        frows = [["Data file", "Rows", "Columns"]]
        for d in raw_prof["datasets"]:
            if not d.get("error"):
                frows.append([d["file"], f"{d['rows']:,}", str(len(d["columns"]))])
        doc.add_paragraph().add_run("Data files").bold = True
        _table(doc, frows)
    prep = state.get("prep") or {}
    if state.get("skipped"):
        doc.add_paragraph(prep.get("combine", "The data file was used as it is."))
        for s in state.get("combined") or []:
            doc.add_paragraph(f"Merged for the analysis, as the researcher asked: {s['text']}", style="List Bullet")
    else:
        lang = codegen_label(state.get("language"))
        doc.add_paragraph().add_run(f"Data preprocessing plan (from the researcher's instructions; code in {lang})").bold = True
        if state.get("prep_instructions"):
            doc.add_paragraph().add_run("The researcher's instructions").italic = True
            _verbatim(doc, state["prep_instructions"])
        doc.add_paragraph(f"Combining the files: {prep.get('combine', '')}")
        for title, key in (("Steps", "steps"), ("New variables", "new_variables"), ("Exclusions", "exclusions")):
            items = prep.get(key) or []
            if items:
                doc.add_paragraph().add_run(title).italic = True
                for x in items:
                    doc.add_paragraph(str(x), style="List Bullet")
        if state.get("summary"):
            doc.add_paragraph(f"Preprocessing code: {state['summary']}", style="List Bullet")
        if state.get("code_edited"):
            doc.add_paragraph("The researcher edited the generated preprocessing code before applying it.").runs[0].italic = True
    if state.get("applied_at"):
        doc.add_paragraph(f"The preprocessing was applied on {state['applied_at']}.").runs[0].italic = True
    if not state.get("tables"):
        doc.add_paragraph(f"The cleaned dataset has {state.get('prepared_rows', 0):,} rows (see the data files above for "
                          "the rows in each file).")
    log = state.get("prep_log") or []
    if len(log) > 1:
        doc.add_paragraph().add_run("Preprocessing log").bold = True
        _table(doc, [log[0]] + [[table_cell(c) for c in r] for r in log[1:31]])
    for d in (prepared or {}).get("datasets", []):
        vrows = [["Variable", "Type", "Missing %", "Mean", "SD", "Min", "Max"]]
        for c in d.get("columns", [])[:40]:
            vrows.append(_variable_row(c, d.get("rows")))
        doc.add_paragraph().add_run(f"The cleaned dataset ({d['dataset']})").bold = True
        _table(doc, vrows)
    if state.get("data_flags"):
        doc.add_paragraph().add_run("LASDA's data checks").bold = True
        for f in state["data_flags"]:
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(f).font.highlight_color = WD_COLOR_INDEX.YELLOW


def _picture(doc, path, width, alt):
    """A picture with alt text (Word's 'description'), so screen readers can say what it shows."""
    shape = doc.add_paragraph().add_run().add_picture(str(path), width=width)
    shape._inline.docPr.set("descr", str(alt)[:1000])
    shape._inline.docPr.set("title", str(alt)[:200])
    return shape


def _new_doc():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    return doc


def _n_of(d):
    """n, or "308 of 320" when the test left rows out."""
    n, total = d.get("n"), d.get("rows_total")
    if n is not None and total and round(n) < total and not d.get("rows_note", "").startswith("All"):
        return f"{_fmt(n)} of {total:,}" if d.get("rows_note") else _fmt(n)
    return _fmt(n)


def codegen_label(language):
    return {"python": "Python", "r": "R", "stata": "Stata", "spss": "SPSS"}.get(language or "python", "Python")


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
    sub.add_run(f"{label}Prepared with LASDA (LLM assisted systematic data analysis) · {meta['date']}").italic = True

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
                     _fmt(d["p_value"], p=True), _n_of(d), d["decision"]]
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
        boot = any(d["p_value"] is None and d["ci_lower"] is not None for d in decisions)
        doc.add_paragraph(f"Decision rule: p < {meta['alpha']} with the estimate in the expected direction"
                          + (f"; for indirect effects (mediation), the {round((1 - meta['alpha']) * 100)}% bootstrap confidence "
                             "interval must not include 0." if boot else ".")).runs[0].italic = True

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
            vrows.append(_variable_row(c, d.get("rows")))
        _table(doc, vrows)

    _heading(doc, "3. Method")
    if narrative.get("methods"):
        _para(doc, narrative["methods"], allowed, flagged)
    if plan.get("data_preparation"):
        doc.add_paragraph().add_run("Data preprocessing (approved plan)").bold = True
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
            p.add_run(f" Assumptions: {h['assumption_checks']}.")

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
    if desc:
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
        first = ("themes", "quotes", "test", "models", "forecast", "scenarios", "optimum", "importance", "checks", "model")   # the answer first
        mine = sorted((t for t in tables if t["name"].lower().startswith(key)),
                      key=lambda t: (first.index(t["name"].lower()[len(key):]) if t["name"].lower()[len(key):] in first else 9, t["name"]))
        for t in mine:
            if t["name"] not in shown_tables:
                doc.add_paragraph().add_run(f"Table: {t['name'][len(key):].replace('_', ' ')}").bold = True
                _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:26]])
                shown_tables.add(t["name"])
        for name, f in fig_by_name.items():
            if name not in shown_figs and name.lower().startswith(key):
                _picture(doc, f, Inches(5.6), f"Figure {name[len(key):].replace('_', ' ')} for {x['id']}: {x.get('question') or ''}")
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
        if d.get("rows_note"):
            doc.add_paragraph().add_run(f"Rows used: {d['rows_note']}").italic = True
        if hyp_text.get(d["id"]):
            _para(doc, hyp_text[d["id"]], allowed, flagged)
        key = d["id"].lower()
        shown_tables.add(f"{key}_checks")   # the Assumption checks section below says it in words
        for t in tables:
            if t["name"] not in shown_tables and t["name"].lower().startswith(key + "_"):
                doc.add_paragraph().add_run(f"Table: {t['name'].replace('_', ' ')}").bold = True
                _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:31]])
                shown_tables.add(t["name"])
        for name, f in fig_by_name.items():
            if name not in shown_figs and name.lower().startswith(key + "_"):
                _picture(doc, f, Inches(5.8), f"Figure {name.replace('_', ' ')} for hypothesis {d['id']}: {d['statement']}")
                doc.add_paragraph(f"Figure: {name.replace('_', ' ')}").runs[0].italic = True
                shown_figs.add(name)
        _assumption_section(doc, (meta.get("assumptions") or {}).get(d["id"]))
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
    if meta.get("prescriptive"):
        _heading(doc, "Prescriptive: what should we do?", level=2)
        for x in meta["prescriptive"]:
            assumption = (f"The researcher accepted the causal assumption: changing {', '.join(x['variables'])} changes "
                          f"{x.get('outcome')}, and {', '.join(x.get('controls') or []) or 'no other variables'} cover the "
                          "other causes. The scenarios are what would happen if that holds." if x.get("assumption_accepted") else
                          "The causal assumption was NOT accepted: read these numbers as differences between cases with "
                          "different lever values, not as what a change would cause.")
            show_item(x, False, "Predicted with a regression of the outcome on the levers and the controls, averaged over "
                      "every case (95% bootstrap CIs). " + assumption)
    if [x for x in meta.get("charts") or [] if x.get("enabled", True)]:
        _heading(doc, "Charts you asked for", level=2)
        for x in meta["charts"]:
            if x.get("enabled", True):
                show_item(x, False)
    if [x for x in meta.get("text") or [] if x.get("enabled", True)]:
        _heading(doc, "Themes in the texts (qualitative)", level=2)
        how = {"llm": "A language model drafted a codebook from a sample of the texts (or used the themes the "
                      "researcher named) and then coded every text with it; a sample was coded a second time to see whether the codes agree.",
               "classifier": "A RoBERTa model on the researcher's computer coded the texts.", "topics": "Topics were found in word patterns (TF-IDF, NMF).", "lda": "Topics were found with an LDA topic model (latent Dirichlet allocation).",
               "custom": "The code for this analysis was written for the researcher's request."}
        for x in meta["text"]:
            show_item(x, False, how.get(x.get("method"), "") + (f" Model: {x['model']}" + (f" ({x['provider']}, a cloud service: the texts were sent to it)" if x.get("method") == "llm" and x.get("provider", "") not in ("", "ollama") else " (on the researcher's computer)") + "." if x.get("model") else "")
                      + " Automatic coding makes mistakes: read a sample of the coded texts, and check that no quote identifies a person.")
    if meta.get("explore"):
        _heading(doc, "Exploratory patterns (no hypothesis)", level=2)
        for x in meta["explore"]:
            show_item(x, True)
    rest_t = [t for t in tables if t["name"] not in shown_tables and t["name"] != "lasda_recode_kept"]   # said in the data checks
    rest_f = [f for n, f in fig_by_name.items() if n not in shown_figs]
    if rest_t or rest_f:
        _heading(doc, "Other tables and figures", level=2)
        for t in rest_t:
            doc.add_paragraph().add_run(f"Table: {t['name'].replace('_', ' ')}").bold = True
            _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:31]])
        for f in rest_f:
            _picture(doc, f, Inches(5.8), f"Figure {f.stem.replace('_', ' ')} from the analysis output")
            doc.add_paragraph(f"Figure: {f.stem.replace('_', ' ')}").runs[0].italic = True

    _review(doc, meta)

    if narrative.get("discussion"):
        _heading(doc, "5. Discussion")
        for chunk in str(narrative["discussion"]).split("\n\n"):
            _para(doc, chunk, allowed, flagged)
    if narrative.get("limitations"):
        _heading(doc, "6. Limitations")
        _para(doc, narrative["limitations"], allowed, flagged)

    _appendices(doc, plan, meta, flagged)
    doc.save(path)
    return sorted(flagged)


def _review(doc, meta):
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



def _appendices(doc, plan, meta, flagged):
    _approved_plan_appendix(doc, plan, meta)
    if meta.get("analysis_prompt"):
        _heading(doc, "Appendix A2: Analysis prompt")
        doc.add_paragraph("The prompt the analysis was written from, with the researcher's hypotheses, instructions and "
                          "robustness checks filled in, exactly as sent to the model.")
        _verbatim(doc, meta["analysis_prompt"])

    _heading(doc, "Appendix B: Reproducibility")
    for line in [
        f"Data preparation: data_preparation/{meta.get('prep_script') or 'prepare_data'} (writes the cleaned dataset).",
        f"Analysis: analysis/{meta['script']} (complete, as run; reads the cleaned dataset)."
        + (" SPSS syntax for the same analyses: analysis/analysis.sps (written from the approved plan, not run by LASDA)."
           if "SPSS" in str(meta.get("language")) else ""),
        "Results: analysis/output/ (results.json indexes every table and figure; results.xlsx has them all).",
        "Approved plan: analysis/analysis_plan.json. Prompts and model replies: lasda_log/ in each folder.",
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


# ---------- Reports that follow the researcher's template ----------

def template_outline(path):
    """The structure of a report template: its headings in order (with levels) and the example text under each.
    Word (.docx/.dotx): Title and Heading 1-4 styles. Text (.md/.txt): lines starting with #, ##, ... or numbered
    headings such as "2. Methods". Only the structure is used, not the look."""
    path = Path(path)
    title, sections = "", []
    if path.suffix.lower() in (".docx", ".dotx"):
        doc = Document(str(path))
        for para in doc.paragraphs:
            style, text = (para.style.name or "").lower(), para.text.strip()
            if not text:
                continue
            m = re.match(r"heading (\d)", style)
            if style == "title" and not title:
                title = text
            elif m:
                sections.append({"heading": text, "level": min(int(m.group(1)), 3), "guidance": []})
            elif sections:
                sections[-1]["guidance"].append(text)
    else:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            m = re.match(r"^(#{1,4})\s+(.+)$", text) or re.match(r"^((?:\d+\.)+)\s+([A-Z].{0,80})$", text)
            if m:
                level = len(m.group(1)) if m.group(1).startswith("#") else m.group(1).count(".")
                if level == 1 and not title and m.group(1) == "#" and not sections:
                    title = m.group(2).strip()
                    continue
                sections.append({"heading": m.group(2).strip(), "level": min(level, 3), "guidance": []})
            elif text and sections:
                sections[-1]["guidance"].append(text)
    for x in sections:
        x["guidance"] = " ".join(x["guidance"])[:1200]
    if not sections:
        raise ValueError("No headings found. In Word, use the Heading 1, Heading 2 ... styles; in a text file, start "
                         "heading lines with # or ## (or number them: 1. Introduction).")
    return {"title": title, "sections": sections[:40], "file": path.name}


_SUMMARY = re.compile(r"\b(executive summary|summary|abstract|overview|introduction|background|key (takeaways|points|messages)|"
                      r"purpose|scope|objectives?|aims?|recommendations?|conclusions?|next steps|references|appendix)\b", re.I)
_FINDINGS = re.compile(r"\b(results?|findings?|analysis|analyses|evidence|insights?)\b", re.I)


def place_tables(template, written):
    """Which section shows each table and figure. The model names them per section, each section written on its own, so the
    first section (often the Executive summary) can take them all. A summary, introduction or conclusion is text only:
    what it named goes to the results or findings section (else after the sections, under Other tables and figures)."""
    secs = template["sections"]
    findings = next((i for i, x in enumerate(secs) if _FINDINGS.search(x["heading"]) and not _SUMMARY.search(x["heading"])), None)
    placed = [{"tables": [], "figures": []} for _ in secs]
    for i, (sec, out) in enumerate(zip(secs, written)):
        to = i if not _SUMMARY.search(sec["heading"]) else findings
        if to is not None:
            for kind in ("tables", "figures"):
                placed[to][kind] += [x for x in out.get(kind) or [] if x not in placed[to][kind]]
    return placed


def build_template_report(path, template, written, plan, decisions, tables, figures, meta, allowed):
    """The report in the template's structure: its headings in order, each with the text the model wrote for it and
    the figures and tables it placed there; what was not placed comes after; LASDA's review and appendices last."""
    from .engine import table_cell
    doc = _new_doc()
    flagged = set()
    title = doc.add_heading(template.get("title") or plan.get("title") or "Data analysis report", level=0)
    for r in title.runs:
        r.font.color.rgb = ACCENT
    sub = doc.add_paragraph()
    label = f"Analysis: {meta['analysis_name']} · " if meta.get("analysis_name") else ""
    sub.add_run(f"{label}Prepared with LASDA (LLM assisted systematic data analysis) · {meta['date']}").italic = True
    note = doc.add_paragraph()
    note.add_run("How to read this report. ").bold = True
    note.add_run(f"It follows the structure of the template {template.get('file', '')}. Every table and figure comes "
                 "directly from the analysis code's output; the text was written by the model from those results, and "
                 "numbers in it that LASDA could not match to a computed result are highlighted in yellow.")
    fig_by_name = {f.stem: f for f in figures}
    tab_by_name = {t["name"]: t for t in tables}
    shown_f, shown_t = set(), set()
    for sec, out, where in zip(template["sections"], written, place_tables(template, written)):
        _heading(doc, sec["heading"], level=sec.get("level", 1))
        for chunk in [c for c in str(out.get("text") or "").split("\n\n") if c.strip()]:
            _para(doc, chunk.strip(), allowed, flagged)
        for name in where["tables"]:
            t = tab_by_name.get(name)
            if t and name not in shown_t:
                doc.add_paragraph().add_run(f"Table: {name.replace('_', ' ')}").bold = True
                _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:26]])
                shown_t.add(name)
        for name in where["figures"]:
            f = fig_by_name.get(name)
            if f and name not in shown_f:
                _picture(doc, f, Inches(5.8), f"Figure {name.replace('_', ' ')}")
                doc.add_paragraph(f"Figure: {name.replace('_', ' ')}").runs[0].italic = True
                shown_f.add(name)
    checks = {f"{d['id'].lower()}_checks" for d in decisions}   # said in words in the section below (or hidden)
    rest_t = [t for t in tables if t["name"] not in shown_t and t["name"].lower() not in checks and t["name"] != "lasda_recode_kept"]
    rest_f = [f for n, f in fig_by_name.items() if n not in shown_f]
    if any((meta.get("assumptions") or {}).get(d["id"]) for d in decisions):
        _heading(doc, "Assumption checks", level=1)
        for d in decisions:
            if (meta.get("assumptions") or {}).get(d["id"]):
                doc.add_paragraph().add_run(f"{d['id']}: {d['statement']}").italic = True
                _assumption_section(doc, meta["assumptions"][d["id"]])
    if rest_t or rest_f:
        _heading(doc, "Other tables and figures from the analysis", level=1)
        for t in rest_t:
            doc.add_paragraph().add_run(f"Table: {t['name'].replace('_', ' ')}").bold = True
            _table(doc, [t["rows"][0]] + [[table_cell(c) for c in r] for r in t["rows"][1:26]])
        for f in rest_f:
            _picture(doc, f, Inches(5.8), f"Figure {f.stem.replace('_', ' ')}")
            doc.add_paragraph(f"Figure: {f.stem.replace('_', ' ')}").runs[0].italic = True
    _review(doc, meta)
    _appendices(doc, plan, meta, flagged)
    doc.save(path)
    return sorted(flagged)
