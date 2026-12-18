"""The Word report. Tables and figures come straight from the files the analysis code wrote; the model only writes
prose, and any number in that prose that does not match a computed value is highlighted for the reader to check."""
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
        dec = len(s.split(".")[1]) if "." in s and "e" not in s.lower() else None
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
    sub.add_run(f"Prepared with LASDA (local LLM assisted systematic data analysis) · {meta['date']}").italic = True

    note = doc.add_paragraph()
    note.add_run("How to read this report. ").bold = True
    note.add_run(
        f"The analysis code was written by {meta['model']} from a plan the researcher approved, and run in "
        f"{meta['language']} ({meta['attempts']} attempt{'s' if meta['attempts'] != 1 else ''}). Every table and figure "
        "comes directly from that code's output. The prose was written by the model from those results; numbers in "
        "the prose that LASDA could not match to a computed value are highlighted in yellow. Check the replication "
        "code before relying on the findings.")

    _heading(doc, "1. Summary")
    if narrative.get("executive_summary"):
        _para(doc, narrative["executive_summary"], allowed, flagged)
    rows = [["Hypothesis", "Test", "Estimate", "95% CI", "p", "n", "Decision"]]
    for d in decisions:
        ci = (f"[{_fmt(d['ci_lower'])}, {_fmt(d['ci_upper'])}]" if d["ci_lower"] is not None and d["ci_upper"] is not None
              else "")
        rows.append([f"{d['id']}: {d['statement']}"[:160], d["test"], _fmt(d["estimate"]), ci,
                     _fmt(d["p_value"], p=True), _fmt(d["n"]), d["decision"]])
    _table(doc, rows, font=8.5)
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

    _heading(doc, "4. Results")
    fig_by_name = {f.stem: f for f in figures}
    shown_tables, shown_figs = set(), set()
    desc = next((t for t in tables if t["name"] == "descriptives"), None)
    if desc:
        doc.add_paragraph().add_run("Table: Descriptive statistics").bold = True
        _table(doc, [desc["rows"][0]] + [[table_cell(c) for c in r] for r in desc["rows"][1:31]])
        shown_tables.add("descriptives")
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
        if len(d["all_rows"]) > 1:
            rrows = [["Test", "Estimate", "p", "n", "Note"]]
            for r in d["all_rows"][1:12]:
                rrows.append([r.get("test", ""), _fmt(r.get("estimate")), _fmt(r.get("p_value"), p=True),
                              _fmt(r.get("n")), str(r.get("note", ""))[:80]])
            doc.add_paragraph().add_run("Secondary tests and checks").bold = True
            _table(doc, rrows)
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

    if narrative.get("discussion"):
        _heading(doc, "5. Discussion")
        for chunk in str(narrative["discussion"]).split("\n\n"):
            _para(doc, chunk, allowed, flagged)
    if narrative.get("limitations"):
        _heading(doc, "6. Limitations")
        _para(doc, narrative["limitations"], allowed, flagged)

    _heading(doc, "Appendix: Reproducibility")
    for line in [
        f"Replication script: replication/{meta['script']} (complete, as run).",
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
