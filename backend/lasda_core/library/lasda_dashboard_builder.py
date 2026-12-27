"""LASDA dashboard builder (written by LASDA; the CONFIG below is the dashboard plan you approved).

Run  python dashboard.py  to (re)build dashboard.html next to this file: one file that opens in any web browser,
works offline and holds the data it shows. Change CONFIG (titles, chart types, variables, filters, key numbers)
and run it again to change the dashboard. Needs pandas and plotly.
"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

CONFIG = {}  # __CONFIG__
DATA_FILE = Path("")  # __DATA_FILE__
OUT = Path(__file__).resolve().parent / "dashboard.html"
MAX_ROWS = 300_000   # larger data is randomly sampled down to this (the dashboard says so)


def used_columns(cfg):
    cols = list(cfg.get("filters", []))
    cols += [k["column"] for k in cfg.get("kpis", []) if k.get("column")]
    for c in cfg.get("charts", []):
        cols += [c.get(k) for k in ("x", "y", "color") if c.get(k)]
    return list(dict.fromkeys(cols))


def load(cfg):
    df = pd.read_csv(DATA_FILE, low_memory=False)
    cols = [c for c in used_columns(cfg) if c in df.columns]
    missing = [c for c in used_columns(cfg) if c not in df.columns]
    if missing:
        raise SystemExit(f"These variables are not in {DATA_FILE.name}: {', '.join(missing)}. Fix CONFIG.")
    total = len(df)
    df = df[cols]
    if total > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=1)
    kinds, data = {}, {}
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            kinds[c] = "number"
            data[c] = [None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v), 6)) for v in s]
            continue
        when = pd.to_datetime(s, errors="coerce", format="mixed") if not pd.api.types.is_bool_dtype(s) else None
        if when is not None and when.notna().mean() > 0.9:
            kinds[c] = "date"
            data[c] = [None if pd.isna(v) else v.strftime("%Y-%m-%d") for v in when]
        else:
            kinds[c] = "category"
            data[c] = [None if pd.isna(v) else str(v) for v in s]
    return data, kinds, total, len(df)


def plotly_js():
    import plotly
    return (Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")


def build():
    data, kinds, total, shown = load(CONFIG)
    meta = {"rows": shown, "total": total, "sampled": shown < total, "kinds": kinds,
            "built": datetime.now().strftime("%Y-%m-%d %H:%M"), "source": CONFIG.get("data_name", DATA_FILE.name)}
    safe = lambda obj: json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")   # noqa: E731
    html = (TEMPLATE.replace("__TITLE__", _esc(CONFIG.get("title", "Dashboard")))
            .replace("__PLOTLY__", plotly_js())
            .replace("__CONFIG__", safe(CONFIG)).replace("__META__", safe(meta)).replace("__DATA__", safe(data)))
    OUT.write_text(html, encoding="utf-8")
    (OUT.parent / "dashboard_info.json").write_text(json.dumps(
        {"charts": len(CONFIG.get("charts", [])), "filters": len(CONFIG.get("filters", [])), "rows": shown, "total_rows": total}),
        encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB): {len(CONFIG.get('charts', []))} charts, {shown:,} rows")


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --text: #101828; --muted: #475467; --line: #e4e7ec; --bg: #f9fafb; --card: #fff; --accent: #2346c4; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: var(--text); background: var(--bg); }
  header { padding: 22px 28px 10px; }
  h1 { margin: 0 0 4px; font-size: 1.55rem; }
  header p { margin: 2px 0; color: var(--muted); }
  .layout { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 18px; padding: 8px 28px 28px; }
  @media (max-width: 860px) { .layout { grid-template-columns: minmax(0, 1fr); } }
  aside, .card, .kpi { background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
  aside { padding: 14px 16px; align-self: start; position: sticky; top: 10px; }
  aside h2 { font-size: 1rem; margin: 0 0 8px; }
  fieldset { border: 0; margin: 0 0 14px; padding: 0; }
  legend { font-weight: 600; margin-bottom: 4px; }
  .opts { max-height: 180px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; }
  .opts label { display: flex; gap: 6px; align-items: center; font-size: 0.9rem; }
  .range { display: flex; flex-wrap: wrap; gap: 6px; } .range input { flex: 1 1 100px; min-width: 0; padding: 5px 6px; border: 1px solid var(--line); border-radius: 6px; font: inherit; }
  button { font: inherit; padding: 6px 12px; border: 1px solid var(--line); border-radius: 8px; background: #fff; cursor: pointer; }
  button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .kpi { padding: 12px 14px; } .kpi .v { font-size: 1.5rem; font-weight: 700; } .kpi .l { color: var(--muted); font-size: 0.9rem; }
  .charts { display: grid; grid-template-columns: repeat(auto-fill, minmax(440px, 1fr)); gap: 14px; }
  @media (max-width: 560px) { .charts { grid-template-columns: minmax(0, 1fr); } }
  .card { padding: 12px 14px; } .card h3 { margin: 0; font-size: 1rem; } .card p { margin: 2px 0 6px; color: var(--muted); font-size: 0.9rem; }
  .plot { height: 340px; }
  details { margin-top: 6px; } summary { cursor: pointer; color: var(--muted); font-size: 0.9rem; }
  table { border-collapse: collapse; width: 100%; font-size: 0.85rem; margin-top: 6px; }
  th, td { border-bottom: 1px solid var(--line); padding: 4px 6px; text-align: left; }
  .tablewrap { max-height: 260px; overflow: auto; }
  .note { color: var(--muted); font-size: 0.85rem; }
</style>
<script>__PLOTLY__</script>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <p id="desc"></p>
  <p class="note" id="meta"></p>
</header>
<div class="layout">
  <aside aria-label="Filters"><h2>Filters</h2><div id="filters"></div><button type="button" id="reset">Clear all filters</button>
    <p class="note" id="count" role="status"></p></aside>
  <main>
    <section class="kpis" id="kpis" aria-label="Key numbers"></section>
    <section class="charts" id="charts"></section>
  </main>
</div>
<script>
const CONFIG = __CONFIG__;
const META = __META__;
const DATA = __DATA__;
const N = META.rows;
const PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"];
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v) => v == null || Number.isNaN(v) ? "–" : typeof v === "number" ? (Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 }) : Number.isInteger(v) ? String(v) : v.toFixed(Math.abs(v) < 1 ? 3 : 2)) : String(v);

$("#title").textContent = CONFIG.title || "Dashboard";
$("#desc").textContent = CONFIG.description || "";
$("#meta").textContent = `Built by LASDA on ${META.built} from ${META.source}: ${META.rows.toLocaleString()} rows` +
  (META.sampled ? ` (a random sample of ${META.total.toLocaleString()})` : "") + ". The data is inside this file.";

// ---------- filters ----------
const state = {};
function uniq(col) { const s = new Set(); for (const v of DATA[col]) if (v != null) s.add(v); return [...s].sort(); }
function buildFilters() {
  const box = $("#filters");
  for (const col of CONFIG.filters || []) {
    const kind = META.kinds[col];
    const fs = document.createElement("fieldset");
    if (kind === "category") {
      const vals = uniq(col).slice(0, 200);
      state[col] = { kind, values: new Set(vals) };
      fs.innerHTML = `<legend>${esc(col)}</legend><div class="opts">` + vals.map((v, i) =>
        `<label><input type="checkbox" data-col="${esc(col)}" value="${esc(v)}" checked> ${esc(v)}</label>`).join("") + "</div>";
    } else {
      const vals = DATA[col].filter((v) => v != null).sort(kind === "number" ? (a, b) => a - b : undefined);   // numbers by value, dates as text
      const lo = vals[0], hi = vals[vals.length - 1], type = kind === "date" ? "date" : "number";
      state[col] = { kind, lo, hi, min: lo, max: hi };
      fs.innerHTML = `<legend>${esc(col)}</legend><div class="range">
        <input type="${type}" aria-label="${esc(col)} from" data-col="${esc(col)}" data-end="lo" value="${esc(lo)}">
        <input type="${type}" aria-label="${esc(col)} to" data-col="${esc(col)}" data-end="hi" value="${esc(hi)}"></div>`;
    }
    box.appendChild(fs);
  }
  box.addEventListener("change", (e) => {
    const col = e.target.dataset.col; if (!col) return;
    const f = state[col];
    if (f.kind === "category") { e.target.checked ? f.values.add(e.target.value) : f.values.delete(e.target.value); }
    else { const v = e.target.value === "" ? null : (f.kind === "number" ? Number(e.target.value) : e.target.value); f[e.target.dataset.end] = v ?? f[e.target.dataset.end === "lo" ? "min" : "max"]; }
    render();
  });
  $("#reset").onclick = () => {
    for (const [col, f] of Object.entries(state)) {
      if (f.kind === "category") { f.values = new Set(uniq(col)); box.querySelectorAll(`input[data-col="${CSS.escape(col)}"]`).forEach((i) => { i.checked = true; }); }
      else { f.lo = f.min; f.hi = f.max; box.querySelectorAll(`input[data-col="${CSS.escape(col)}"]`).forEach((i) => { i.value = i.dataset.end === "lo" ? f.min : f.max; }); }
    }
    render();
  };
}
function rows() {
  const out = [];
  const fs = Object.entries(state);
  for (let i = 0; i < N; i++) {
    let ok = true;
    for (const [col, f] of fs) {
      const v = DATA[col][i];
      if (f.kind === "category") { if (v == null || !f.values.has(v)) { ok = false; break; } }
      else if (v == null || v < f.lo || v > f.hi) { ok = false; break; }
    }
    if (ok) out.push(i);
  }
  return out;
}

// ---------- summaries ----------
function agg(vals, how, value) {
  if (how === "share") {   // the % of rows (with a value) where the column equals the chosen value, e.g. passed = yes
    const v = vals.filter((x) => x != null);
    return v.length ? 100 * v.filter((x) => String(x) === String(value)).length / v.length : null;
  }
  const v = vals.filter((x) => x != null && !Number.isNaN(x));
  if (how === "count") return vals.length;
  if (!v.length) return null;
  if (how === "sum") return v.reduce((a, b) => a + b, 0);
  if (how === "mean") return v.reduce((a, b) => a + b, 0) / v.length;
  if (how === "min") return Math.min(...v);
  if (how === "max") return Math.max(...v);
  const s = [...v].sort((a, b) => a - b), m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;   // median
}
// A date axis with many days is summarised by month, or by year when it spans many months
const PERIOD = {};
function periodOf(col) {
  if (PERIOD[col] !== undefined) return PERIOD[col];
  if (META.kinds[col] !== "date") return (PERIOD[col] = null);
  const days = new Set(DATA[col].filter((v) => v != null)), months = new Set([...days].map((d) => d.slice(0, 7)));
  return (PERIOD[col] = days.size <= 60 ? null : months.size <= 60 ? 7 : 4);
}
const keyOf = (c, i) => { const v = DATA[c][i]; const p = periodOf(c); return v != null && p ? v.slice(0, p) : v; };
function groupBy(idx, keys) {
  const g = new Map();
  for (const i of idx) {
    const k = keys.map((c) => keyOf(c, i));
    if (k.some((v) => v == null)) continue;
    const key = JSON.stringify(k);
    if (!g.has(key)) g.set(key, []);
    g.get(key).push(i);
  }
  return g;
}
const valuesOf = (col, idx) => col ? idx.map((i) => DATA[col][i]) : idx.map(() => 1);

// ---------- charts ----------
function buildCards() {
  const box = $("#charts");
  for (const c of CONFIG.charts || []) {
    const card = document.createElement("article");
    card.className = "card";
    card.innerHTML = `<h3>${esc(c.title)}</h3>${c.description ? `<p>${esc(c.description)}</p>` : ""}
      <div class="plot" id="plot_${c.id}" role="figure" aria-label="${esc(c.title + (c.description ? ": " + c.description : ""))}"></div>
      <details><summary>The numbers behind this chart</summary><div class="tablewrap" id="nums_${c.id}" tabindex="0" role="region" aria-label="Numbers behind ${esc(c.title)}"></div></details>`;
    box.appendChild(card);
  }
}
function table(head, body) {
  return `<table><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
    body.slice(0, 500).map((r) => `<tr>${r.map((v) => `<td>${esc(fmt(v))}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}
function drawChart(c, idx) {
  const el = document.getElementById("plot_" + c.id), nums = document.getElementById("nums_" + c.id);
  const per = periodOf(c.x), xTitle = (c.x || "") + (per === 7 ? " (by month)" : per === 4 ? " (by year)" : "");
  const layout = { margin: { l: 56, r: 16, t: 30, b: 56 }, colorway: PALETTE, font: { size: 12 },
                   legend: { orientation: "h", x: 0, y: 1.14, yanchor: "bottom" },
                   xaxis: { title: { text: xTitle }, automargin: true }, yaxis: { title: { text: c.y ? (c.agg === "share" ? `% where ${c.y} = ${c.value}` : `${c.agg} of ${c.y}`) : (c.type === "histogram" ? "rows" : c.agg === "count" ? "rows" : "") }, automargin: true } };
  let traces = [], head = [], body = [];
  const label = c.y ? (c.agg === "share" ? `% where ${c.y} = ${c.value}` : `${c.agg} of ${c.y}`) : "rows";
  if (c.type === "bar" || c.type === "line") {
    const keys = c.color ? [c.x, c.color] : [c.x];
    const g = groupBy(idx, keys);
    const series = new Map();
    for (const [k, ii] of g) {
      const [xv, cv] = JSON.parse(k);
      const y = agg(valuesOf(c.y, ii), c.y ? c.agg : "count", c.value);
      const name = c.color ? String(cv) : label;
      if (!series.has(name)) series.set(name, []);
      series.get(name).push([xv, y]);
      body.push(c.color ? [xv, cv, y] : [xv, y]);
    }
    head = c.color ? [c.x, c.color, label] : [c.x, label];
    for (const [name, pts] of series) {
      pts.sort((a, b) => (a[0] > b[0] ? 1 : a[0] < b[0] ? -1 : 0));
      traces.push({ type: c.type === "bar" ? "bar" : "scatter", mode: c.type === "line" ? "lines+markers" : undefined,
                    name, x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) });
    }
    if (c.type === "bar") layout.barmode = "group";
    layout.showlegend = !!c.color;
  } else if (c.type === "scatter") {
    const sample = idx.length > 6000 ? idx.filter((_, k) => k % Math.ceil(idx.length / 6000) === 0) : idx;
    const g = c.color ? groupBy(sample, [c.color]) : new Map([["[\"all\"]", sample]]);
    for (const [k, ii] of g) traces.push({ type: "scattergl", mode: "markers", name: JSON.parse(k)[0], x: valuesOf(c.x, ii), y: valuesOf(c.y, ii), marker: { size: 5, opacity: 0.6 } });
    layout.showlegend = !!c.color; layout.yaxis.title.text = c.y;
    head = [c.x, c.y].concat(c.color ? [c.color] : []); body = idx.slice(0, 500).map((i) => [DATA[c.x][i], DATA[c.y][i]].concat(c.color ? [DATA[c.color][i]] : []));
  } else if (c.type === "histogram") {
    const g = c.color ? groupBy(idx, [c.color]) : new Map([["[\"all\"]", idx]]);
    for (const [k, ii] of g) traces.push({ type: "histogram", name: JSON.parse(k)[0], x: valuesOf(c.x, ii), opacity: c.color ? 0.65 : 1 });
    layout.barmode = c.color ? "overlay" : undefined; layout.showlegend = !!c.color;
    const v = valuesOf(c.x, idx).filter((x) => x != null);
    head = ["statistic", c.x]; body = [["rows", v.length], ["mean", agg(v, "mean")], ["median", agg(v, "median")], ["min", agg(v, "min")], ["max", agg(v, "max")]];
  } else if (c.type === "box") {
    const g = c.x ? groupBy(idx, [c.x]) : new Map([["[\"all\"]", idx]]);
    for (const [k, ii] of g) {
      const v = valuesOf(c.y, ii).filter((x) => x != null);
      traces.push({ type: "box", name: String(JSON.parse(k)[0]), y: v, boxpoints: false });
      body.push([JSON.parse(k)[0], v.length, agg(v, "median"), agg(v, "mean"), agg(v, "min"), agg(v, "max")]);
    }
    head = [c.x || "group", "rows", "median", "mean", "min", "max"]; layout.showlegend = false; layout.yaxis.title.text = c.y;
  } else if (c.type === "pie") {
    const g = groupBy(idx, [c.x]);
    const lab = [], val = [];
    for (const [k, ii] of g) { lab.push(JSON.parse(k)[0]); val.push(agg(valuesOf(c.y, ii), c.y ? c.agg : "count", c.value)); }
    traces = [{ type: "pie", labels: lab, values: val, marker: { colors: PALETTE }, sort: false }];
    head = [c.x, label]; body = lab.map((l, k) => [l, val[k]]);
  } else if (c.type === "heatmap") {
    const g = groupBy(idx, [c.x, c.y]);
    const xs = [...new Set([...g.keys()].map((k) => JSON.parse(k)[0]))].sort(), ys = [...new Set([...g.keys()].map((k) => JSON.parse(k)[1]))].sort();
    const z = ys.map((yv) => xs.map((xv) => (g.get(JSON.stringify([xv, yv])) || []).length));
    traces = [{ type: "heatmap", x: xs, y: ys, z, colorscale: "Blues", hovertemplate: "%{x}, %{y}: %{z}<extra></extra>" }];
    layout.yaxis.title.text = c.y;
    head = [c.y].concat(xs); body = ys.map((yv, r) => [yv].concat(z[r]));
  } else {   // table
    const cols = [c.x, c.y, c.color].filter(Boolean);
    el.style.height = "auto";
    el.innerHTML = `<div class="tablewrap" tabindex="0" role="region" aria-label="${esc(c.title)}">${table(cols, idx.slice(0, 200).map((i) => cols.map((k) => DATA[k][i])))}</div>`;
    nums.innerHTML = `<p class="note">The first ${Math.min(200, idx.length)} of ${idx.length.toLocaleString()} rows.</p>`;
    return;
  }
  Plotly.react(el, traces, layout, { responsive: true, displaylogo: false });
  nums.innerHTML = table(head, body);
}
function drawKpis(idx) {
  $("#kpis").innerHTML = (CONFIG.kpis || []).map((k) => {
    const v = k.agg === "count" && !k.column ? idx.length : agg(valuesOf(k.column, idx), k.agg, k.value);
    return `<div class="kpi"><div class="v">${esc(k.agg === "share" && v != null ? v.toFixed(1) + "%" : fmt(v))}</div><div class="l">${esc(k.label)}</div></div>`;
  }).join("");
}
function render() {
  const idx = rows();
  $("#count").textContent = `${idx.length.toLocaleString()} of ${N.toLocaleString()} rows shown`;
  drawKpis(idx);
  for (const c of CONFIG.charts || []) drawChart(c, idx);
}
buildFilters(); buildCards(); render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    build()
