"""LASDA dashboard: the results of one LASDA analysis, a chart builder and the cleaned data, on this computer.

Written by LASDA (fixed code, nothing written by a language model). It reads the files in this analysis folder:
analysis/output (results.json, tables, figures) and data_preparation/output/analysis_data.csv.

Run it yourself:  pip install streamlit pandas matplotlib   then, from the analysis folder:
    streamlit run dashboard/dashboard.py
"""
import io
import json
import re
from datetime import datetime
from pathlib import Path

import altair as alt
import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN = Path(__file__).resolve().parent.parent
OUT = RUN / "analysis" / "output"
FIGS = OUT / "figures"
DATA = RUN / "data_preparation" / "output" / "analysis_data.csv"
ADDED = RUN / "dashboard" / "added"   # charts and images the researcher added for the Word report (kept when Step 4 runs again)
CHARTS = ADDED / "charts.json"
# Okabe-Ito colours: distinguishable with every common kind of colour blindness
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
TITLE = re.sub(r"_\d{4}-\d{2}-\d{2}_\d{4,6}$", "", RUN.name).replace("_", " ")

st.set_page_config(page_title=f"LASDA dashboard: {TITLE}", layout="wide")


@st.cache_data
def _csv(path, mtime):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def csv(path):
    p = Path(path)
    return _csv(str(p), p.stat().st_mtime) if p.exists() else pd.DataFrame()


def added():
    return json.loads(CHARTS.read_text(encoding="utf-8")) if CHARTS.exists() else []


def save_added(items):
    CHARTS.write_text(json.dumps(items, indent=1), encoding="utf-8")


def slug(text):
    return (re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "chart")[:40]


def nice(name):
    return name.replace("_", " ")


if not OUT.exists() and not DATA.exists():
    st.error("This folder has neither results nor data.")
    st.stop()

index = json.loads((OUT / "results.json").read_text(encoding="utf-8")) if (OUT / "results.json").exists() else {"items": [], "concerns": []}
tables = {p.stem: p for p in sorted((OUT / "tables").glob("*.csv"))} if OUT.exists() else {}
data = csv(DATA)

st.title(TITLE)
st.markdown("Built by LASDA from this analysis's output. Every number, table and chart here comes from the analysis code "
           "or the cleaned data; nothing on this page is written by a language model.")
tab_results, tab_build, tab_data, tab_figs = st.tabs(["Results", "Chart builder", "Data", "Figures"])

# ---------- Results ----------
with tab_results:
    summary = csv(OUT / "results_summary.csv")
    if summary.empty:
        st.info("Only data here, no analysis results yet: use the Chart builder and Data tabs. The results of an "
                "analysis (LASDA Step 4) appear here when there are some.")
    else:
        st.header("Every analysis")
        cols = [c for c in ["id", "kind", "question", "estimate", "ci_lower", "ci_upper", "p_value", "n", "decision", "robustness"]
                if c in summary.columns]
        st.dataframe(summary[cols], hide_index=True)
    if index.get("concerns"):
        st.warning("**LASDA's checks flagged:**\n\n" + "\n".join(f"- {c['hypothesis']}: {c['issue']}" for c in index["concerns"]))
    items = index.get("items", [])
    if items:
        st.header("One analysis in detail")
        pick = st.selectbox("Analysis", items, format_func=lambda x: f"{x['id']} ({x['kind']}): {x['question']}"[:140])
        if pick.get("p_value") is not None or pick.get("estimate") is not None:
            m = st.columns(4)
            m[0].metric("Estimate", f"{pick['estimate']:.3g}" if pick.get("estimate") is not None else "–")
            m[1].metric("95% CI", f"[{pick['ci_lower']:.3g}, {pick['ci_upper']:.3g}]" if pick.get("ci_lower") is not None else "–")
            m[2].metric("p", ("< 0.001" if pick["p_value"] < 0.001 else f"{pick['p_value']:.3f}") if pick.get("p_value") is not None else "–")
            m[3].metric("n", f"{pick['n']:.0f}" if pick.get("n") is not None else "–")
        st.markdown(f"**Result:** {pick['decision']}" + (f" · robustness: {pick['robustness']}" if pick.get("robustness") else ""))
        for c in pick.get("concerns", []):
            st.warning(c)
        for name in pick.get("tables", []):
            if name in tables:
                st.markdown(f"**Table: {nice(name)}**")
                st.dataframe(csv(tables[name]), hide_index=True)
                st.download_button(f"Download {name}.csv", tables[name].read_bytes(), f"{name}.csv", "text/csv", key=f"t_{name}")
        for name in pick.get("figures", []):
            f = FIGS / f"{name}.png"
            if f.exists():
                st.image(str(f), alt=f"Figure {nice(name)} from the analysis {pick['id']}")
                st.markdown(f"*Figure: {nice(name)}*")   # a normal-contrast caption (Streamlit's caption is too pale)

# ---------- Chart builder ----------
with tab_build:
    sources = ({"Cleaned data (analysis_data)": DATA} if not data.empty else {}) | {f"Result table: {n}": p for n, p in tables.items()}
    if not sources:
        st.info("No data to chart yet.")
    else:
        src = st.selectbox("Data to chart", list(sources))
        df = csv(sources[src])
        n_rows = max(len(df), 1)
        is_id = lambda c: (str(c).lower() == "id" or str(c).lower().endswith("_id")) and df[c].nunique() >= 0.9 * n_rows  # noqa: E731
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and not is_id(c)]
        cat = [c for c in df.columns if not is_id(c) and df[c].nunique() <= 30]       # real categories: few distinct values
        dates = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
                 and pd.to_datetime(df[c].dropna().head(200), errors="coerce", format="mixed").notna().mean() > 0.9]
        kind = st.radio("Chart", ["Bar", "Histogram", "Box plot", "Scatter", "Line", "Heatmap"], horizontal=True)
        with st.expander("Filter the rows (optional)"):
            fcol = st.selectbox("Keep rows where", ["(no filter)"] + [c for c in df.columns if df[c].nunique() <= 50])
            if fcol != "(no filter)":
                vals = sorted(df[fcol].dropna().unique().tolist(), key=str)
                keep = st.multiselect(f"{fcol} is one of", vals, default=vals)
                df = df[df[fcol].isin(keep)]
        c1, c2, c3, c4 = st.columns(4)
        none = "(none)"
        agg = "count"
        if kind == "Bar":
            x = c1.selectbox("Categories (x)", cat or list(df.columns))
            y = c2.selectbox("Value (y)", [none] + num)
            agg = c3.selectbox("Summary", ["mean", "median", "sum", "count"] if y != none else ["count"])
            colour = c4.selectbox("Colour by", [none] + [c for c in cat if c != x])
        elif kind == "Histogram":
            x = c1.selectbox("Variable", num)
            y = none
            bins = c2.slider("Bins", 5, 80, 30)
            colour = c3.selectbox("Colour by", [none] + cat)
        elif kind == "Box plot":
            y = c1.selectbox("Value", num)
            x = c2.selectbox("Groups", [none] + cat)
            colour = none
        elif kind == "Scatter":
            x = c1.selectbox("x", num)
            y = c2.selectbox("y", [c for c in num if c != x] or num)
            colour = c3.selectbox("Colour by", [none] + cat)
            trend = c4.checkbox("Straight-line trend", value=True)
        elif kind == "Line":
            x = c1.selectbox("Along (x: date, year or number)", dates + [c for c in df.columns if c not in dates and not is_id(c)])
            y = c2.selectbox("Value (y)", num)
            agg = c3.selectbox("Summary", ["mean", "median", "sum", "count"])
            colour = c4.selectbox("Colour by", [none] + [c for c in cat if c != x])
        else:
            x = c1.selectbox("Columns (x)", cat)
            y = c2.selectbox("Rows (y)", [c for c in cat if c != x] or cat)
            colour = none
        auto = {"Bar": f"{agg} of {y} by {x}" if y != none else f"Count by {x}", "Histogram": f"Distribution of {x}",
                "Box plot": f"{y}" + (f" by {x}" if x != none else ""), "Scatter": f"{y} against {x}",
                "Line": f"{agg} of {y} over {x}", "Heatmap": f"Cases by {x} and {y}"}[kind]
        title = st.text_input("Title", auto)
        grp = [] if colour == none else [colour]

        # The numbers behind the chart (also the accessible version of it), then the chart from those numbers
        d = df.dropna(subset=[c for c in {x, y} if c != none])
        if kind == "Bar":
            cd = (d.groupby([x] + grp).size().rename("count") if y == none or agg == "count"
                  else d.groupby([x] + grp)[y].agg(agg).rename(f"{agg} of {y}")).reset_index()
            val = cd.columns[-1]
            ch = alt.Chart(cd).mark_bar().encode(x=alt.X(f"{x}:N", sort=None, title=x), y=alt.Y(f"{val}:Q", title=val),
                                                 tooltip=list(cd.columns))
            if grp:
                ch = ch.encode(color=alt.Color(f"{colour}:N", scale=alt.Scale(range=PALETTE)), xOffset=f"{colour}:N")
        elif kind == "Histogram":
            edges = pd.cut(d[x], bins=bins, retbins=True)[1]
            parts = [(g, s) for g, s in d.groupby(colour)] if grp else [(None, d)]
            rows = []
            for g, s in parts:
                counts = pd.cut(s[x], bins=edges, include_lowest=True).value_counts(sort=False)
                for iv, n in counts.items():
                    rows.append({"from": round(iv.left, 6), "to": round(iv.right, 6), "count": int(n), **({colour: g} if grp else {})})
            cd = pd.DataFrame(rows)
            ch = alt.Chart(cd).mark_bar().encode(x=alt.X("from:Q", bin="binned", title=x), x2="to:Q",
                                                 y=alt.Y("count:Q", stack=bool(grp)), tooltip=list(cd.columns))
            if grp:
                ch = ch.encode(color=alt.Color(f"{colour}:N", scale=alt.Scale(range=PALETTE)))
        elif kind == "Box plot":
            by = [] if x == none else [x]
            g = d.groupby(by)[y] if by else d[[y]].assign(_all="all").groupby("_all")[y]
            cd = g.describe()[["count", "min", "25%", "50%", "75%", "max"]].rename(columns={"25%": "q1", "50%": "median", "75%": "q3"}).reset_index()
            xk = x if by else "_all"
            ch = alt.Chart(d if by else d.assign(_all="all")).mark_boxplot(color=PALETTE[0]).encode(
                x=alt.X(f"{xk}:N", title=x if by else ""), y=alt.Y(f"{y}:Q", title=y))
        elif kind == "Scatter":
            cd = d[[x, y] + grp]
            plot = cd.sample(5000, random_state=1) if len(cd) > 5000 else cd
            pts = alt.Chart(plot).mark_circle(size=28, opacity=0.6).encode(x=alt.X(f"{x}:Q", scale=alt.Scale(zero=False)),
                                                                           y=alt.Y(f"{y}:Q", scale=alt.Scale(zero=False)),
                                                                           tooltip=list(plot.columns))
            pts = pts.encode(color=alt.Color(f"{colour}:N", scale=alt.Scale(range=PALETTE))) if grp else pts.encode(color=alt.value(PALETTE[0]))
            ch = pts + pts.transform_regression(x, y).mark_line().encode(color=alt.value("#000000")) if trend else pts
        elif kind == "Line":
            xs = d[x]
            when = pd.to_datetime(xs, errors="coerce", format="mixed") if not pd.api.types.is_numeric_dtype(xs) else None
            d = d.assign(**{x: when}) if when is not None and when.notna().mean() > 0.9 else d
            cd = (d.groupby([x] + grp).size().rename("count") if agg == "count" else d.groupby([x] + grp)[y].agg(agg).rename(f"{agg} of {y}")).reset_index()
            val = cd.columns[-1]
            xt = "T" if pd.api.types.is_datetime64_any_dtype(cd[x]) else ("Q" if pd.api.types.is_numeric_dtype(cd[x]) else "O")
            ch = alt.Chart(cd).mark_line(point=True).encode(x=alt.X(f"{x}:{xt}", title=x), y=alt.Y(f"{val}:Q", title=val),
                                                            tooltip=list(cd.columns))
            ch = ch.encode(color=alt.Color(f"{colour}:N", scale=alt.Scale(range=PALETTE))) if grp else ch.encode(color=alt.value(PALETTE[0]))
        else:
            cd = d.groupby([x, y]).size().rename("count").reset_index()
            ch = alt.Chart(cd).mark_rect().encode(x=alt.X(f"{x}:N"), y=alt.Y(f"{y}:N"),
                                                  color=alt.Color("count:Q", scale=alt.Scale(scheme="blues")), tooltip=list(cd.columns))
            ch = ch + alt.Chart(cd).mark_text(baseline="middle").encode(x=f"{x}:N", y=f"{y}:N", text="count:Q")
        description = f"{kind} chart: {title}. Data: {src}, {len(d):,} rows."
        st.altair_chart(ch.properties(title=title, height=420), width="stretch", alt=description)
        with st.expander("The numbers behind this chart"):
            st.dataframe(cd, hide_index=True)
            st.download_button("Download these numbers (.csv)", cd.to_csv(index=False).encode(), f"{slug(title)}.csv", "text/csv")

        # The same chart as a picture (matplotlib), for download or for the Word report
        def picture():
            fig, ax = plt.subplots(figsize=(7, 4.2))
            if kind == "Bar":
                if grp:
                    w = cd.pivot(index=x, columns=colour, values=val)
                    w.plot.bar(ax=ax, color=PALETTE[: len(w.columns)], rot=0)
                else:
                    ax.bar(cd[x].astype(str), cd[val], color=PALETTE[0])
                ax.set_ylabel(val)
            elif kind == "Histogram":
                for i, (g, s) in enumerate(cd.groupby(colour) if grp else [(None, cd)]):
                    ax.bar(s["from"], s["count"], width=s["to"] - s["from"], align="edge", alpha=0.75 if grp else 1,
                           color=PALETTE[i % len(PALETTE)], edgecolor="white", label=g)
                ax.set_xlabel(x); ax.set_ylabel("count")
            elif kind == "Box plot":
                groups = [(g, s[y].values) for g, s in d.groupby(x)] if x != none else [("", d[y].values)]
                ax.boxplot([v for _, v in groups])
                ax.set_xticks(range(1, len(groups) + 1), [str(g) for g, _ in groups])
                ax.set_ylabel(y)
            elif kind == "Scatter":
                for i, (g, s) in enumerate(plot.groupby(colour) if grp else [(None, plot)]):
                    ax.scatter(s[x], s[y], s=10, alpha=0.6, color=PALETTE[i % len(PALETTE)], label=g)
                if trend and len(cd) > 2:
                    import numpy as np
                    b = np.polyfit(cd[x], cd[y], 1)
                    xs_ = np.linspace(cd[x].min(), cd[x].max(), 50)
                    ax.plot(xs_, b[0] * xs_ + b[1], color="black")
                ax.set_xlabel(x); ax.set_ylabel(y)
            elif kind == "Line":
                for i, (g, s) in enumerate(cd.groupby(colour) if grp else [(None, cd)]):
                    ax.plot(s[x], s[val], marker="o", color=PALETTE[i % len(PALETTE)], label=g)
                ax.set_xlabel(x); ax.set_ylabel(val)
            else:
                w = cd.pivot(index=y, columns=x, values="count").fillna(0)
                ax.imshow(w.values, cmap="Blues", aspect="auto")
                ax.set_xticks(range(len(w.columns)), [str(c) for c in w.columns], rotation=30)
                ax.set_yticks(range(len(w.index)), [str(c) for c in w.index])
                for (i, j), v in pd.DataFrame(w.values).stack().items():
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
            if grp and kind not in ("Heatmap", "Box plot"):
                ax.legend(title=colour, fontsize=8)
            ax.set_title(title)
            for lab in ax.get_xticklabels():
                if len(lab.get_text()) > 6:
                    lab.set_rotation(30); lab.set_ha("right")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=160)
            plt.close(fig)
            return buf.getvalue()

        b1, b2 = st.columns(2)
        png = picture()
        b1.download_button("Download the chart (.png)", png, f"{slug(title)}.png", "image/png")
        if b2.button("Add this chart to the Word report"):
            ADDED.mkdir(parents=True, exist_ok=True)
            name = f"chart_{datetime.now():%H%M%S}_{slug(title)}"
            (ADDED / f"{name}.png").write_bytes(png)
            save_added(added() + [{"file": f"{name}.png", "title": title, "description": description}])
            st.success("Added. LASDA puts it in the Word report under 'Additional charts' when you write the report "
                       "(Step 6; write it again if you already did).")

    with st.expander("Add another image to the report (a photo, a diagram, a chart made elsewhere)"):
        up = st.file_uploader("Image (PNG or JPG)", type=["png", "jpg", "jpeg"])
        cap = st.text_input("Caption", key="img_caption")
        desc = st.text_input("Description for readers who cannot see it (alt text)", key="img_alt")
        if up and st.button("Add the image to the report", disabled=not (cap and desc)):
            ADDED.mkdir(parents=True, exist_ok=True)
            name = f"chart_{datetime.now():%H%M%S}_{slug(cap)}{Path(up.name).suffix.lower()}"
            (ADDED / name).write_bytes(up.getvalue())
            save_added(added() + [{"file": name, "title": cap, "description": desc}])
            st.success("Added to the report.")
        if up and not (cap and desc):
            st.markdown("Give it a caption and a description first.")

# ---------- Data ----------
with tab_data:
    if data.empty:
        st.info("The cleaned dataset is not in this folder.")
    else:
        st.markdown(f"**The cleaned dataset:** {len(data):,} rows, {len(data.columns)} variables.")
        show = st.multiselect("Variables to show", list(data.columns), default=list(data.columns)[:12])
        st.dataframe(data[show] if show else data, hide_index=True)
        st.download_button("Download the cleaned data (.csv)", data.to_csv(index=False).encode(), "analysis_data.csv", "text/csv")
        st.markdown("**Summary of every variable**")
        st.dataframe(data.describe(include="all").T.reset_index().rename(columns={"index": "variable"}).astype(str), hide_index=True)

# ---------- Figures ----------
with tab_figs:
    extra = {x["file"]: x for x in added()}
    figs = sorted(FIGS.glob("*.png")) + [ADDED / x["file"] for x in added() if (ADDED / x["file"]).exists()]
    if not figs:
        st.info("No figures yet.")
    cols = st.columns(2)
    for i, f in enumerate(figs):
        with cols[i % 2]:
            info = extra.get(f.name)
            cap = info["title"] if info else nice(f.stem)
            st.image(str(f), alt=info["description"] if info else f"Figure {nice(f.stem)} from the analysis output")
            st.markdown(f"*{cap}*" + ((" (in the Word report)" if info.get("in_report", True) else " (not in the report; tick it in LASDA Step 5)") if info else ""))
            d1, d2 = st.columns(2)
            d1.download_button("Download", f.read_bytes(), f.name, key=f"dl_{f.name}")
            if info and d2.button("Remove this chart", key=f"rm_{f.name}"):
                f.unlink(missing_ok=True)
                save_added([x for x in added() if x["file"] != f.name])
                st.rerun()
