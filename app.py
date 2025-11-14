"""
app.py - Police Recognition Analytics Dashboard (PS3 datasets)

Place your JSON files under ./data/
 - cctns_convictions.json
 - cctns_firearms.json
 - cctns_missing_persons.json
 - cctns_nbw.json
 - cctns_pendency.json
 - cctns_preventive_drives.json
 - cctns_sand_mining.json

This app will:
 - load all data/*.json automatically (handles dict or list-typed files)
 - let you filter by District / Year / Month
 - show leaderboards and trends
 - generate template natural-language summaries
 - flag underperformance by simple heuristics
 - export CSV/JSON and per-item PDF summary
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import plotly.express as px
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import os
import math

st.set_page_config(page_title="Police Recognition Analytics (PS3)", layout="wide")

# -----------------------------------------------------------------------------
# NLP: use spaCy if available; fallback to lightweight functions if not.
# -----------------------------------------------------------------------------
USE_SPACY = False
try:
    import spacy
    # try load model (if installed)
    try:
        nlp = spacy.load("en_core_web_sm")
        USE_SPACY = True
    except Exception:
        # spaCy is installed but model not available — treat as not available
        USE_SPACY = False
except Exception:
    USE_SPACY = False

# fallback simple lemmatizer: just return lower / simple rules
def lemma_word(word: str) -> str:
    if USE_SPACY:
        return nlp(word)[0].lemma_
    # very cheap fallback:
    w = word.lower()
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("s") and len(w) > 3:
        return w[:-1]
    return w

# -----------------------------------------------------------------------------
# Helpers: load JSON files into DataFrames (handle both list and single-object files)
# -----------------------------------------------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def load_json_file(path: Path) -> pd.DataFrame:
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        # if it is a dict -> wrap into list to create DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
        return df
    except Exception as e:
        st.warning(f"Unable to load {path.name}: {e}")
        return pd.DataFrame()

# find expected dataset file names in folder
expected_files = {
    "convictions": "cctns_convictions.json",
    "firearms": "cctns_firearms.json",
    "missing": "cctns_missing_persons.json",
    "nbw": "cctns_nbw.json",
    "pendency": "cctns_pendency.json",
    "preventive": "cctns_preventive_drives.json",
    "sandmining": "cctns_sand_mining.json"
}

loaded = {}
missing = []

for key, fname in expected_files.items():
    p = DATA_DIR / fname
    if p.exists():
        loaded[key] = load_json_file(p)
    else:
        loaded[key] = pd.DataFrame()
        missing.append(fname)

# Top banner
st.title("🚔 Police Recognition Analytics (PS3 inputs)")
st.markdown("Interactive dashboard for the provided `cctns_*.json` datasets. Select district / year / month to filter data.")

# show dataset availability
with st.expander("Data files status", expanded=True):
    for k, fname in expected_files.items():
        ok = (not loaded[k].empty)
        st.write(f"- **{fname}**: {'✅ loaded' if ok else '❌ missing or empty'}")

# -----------------------------------------------------------------------------
# Normalize & add helper columns (district/year/month) for each DF (if available)
# -----------------------------------------------------------------------------
def ensure_cols(df: pd.DataFrame):
    for c in ["district", "year", "month"]:
        if c not in df.columns:
            df[c] = None
    # unify district capitalization
    if "district" in df.columns:
        df["district"] = df["district"].astype(str).str.strip()
    # ensure year and month numeric if possible
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    if "month" in df.columns:
        df["month"] = pd.to_numeric(df["month"], errors="coerce").astype("Int64")
    return df

for k in loaded:
    if not loaded[k].empty:
        loaded[k] = ensure_cols(loaded[k])

# build a master list of districts / years / months from all datasets
districts = set()
years = set()
months = set()
for df in loaded.values():
    if df is not None and not df.empty:
        districts.update(df["district"].dropna().unique())
        years.update(df["year"].dropna().unique())
        months.update(df["month"].dropna().unique())

districts = sorted([d for d in districts if d and d != "None"])
years = sorted([int(y) for y in years if not pd.isna(y)])
months = sorted([int(m) for m in months if not pd.isna(m)])

# sidebar filters
st.sidebar.header("Filters")
sel_district = st.sidebar.selectbox("District", ["All"] + districts, index=0)
sel_year = st.sidebar.selectbox("Year", ["All"] + years, index=0)
sel_month = st.sidebar.selectbox("Month", ["All"] + months, index=0)

# filter function
def filter_df(df: pd.DataFrame):
    if df is None or df.empty:
        return df
    out = df.copy()
    if sel_district != "All":
        out = out[out["district"] == sel_district]
    if sel_year != "All":
        out = out[out["year"] == int(sel_year)]
    if sel_month != "All":
        out = out[out["month"] == int(sel_month)]
    return out

# -----------------------------------------------------------------------------
# Utility: generate template summary for a district+year+month
# -----------------------------------------------------------------------------
def generate_summary(district: str, year: int, month: int, dfs: dict) -> str:
    # Collect metrics from each dataset
    lines = []
    header = f"Summary for {district} — {month}/{year}"
    lines.append(header)
    # convictions
    conv_df = dfs.get("convictions", pd.DataFrame())
    conv_sel = conv_df[(conv_df["district"] == district) & (conv_df["year"] == year) & (conv_df["month"] == month)]
    if not conv_sel.empty:
        row = conv_sel.iloc[0]
        ipc_conv = int(row.get("ipc_bns_conviction", 0))
        sll_conv = int(row.get("sll_conviction", 0))
        lines.append(f"- Convictions: IPC/BNS={ipc_conv}, SLL={sll_conv}. IPC conviction rate: {row.get('ipc_bns_conviction_rate', 'N/A')}%. SLL rate: {row.get('sll_conviction_rate', 'N/A')}%")
        # speedy trials notable cases
        if "speedy_trial_notable_cases" in row and pd.notna(row["speedy_trial_notable_cases"]):
            try:
                notable = row["speedy_trial_notable_cases"]
                # may be list/dict stored as string
                if isinstance(notable, str):
                    # attempt parse
                    notable = json.loads(notable)
                if isinstance(notable, list) and len(notable) > 0:
                    case = notable[0]
                    lines.append(f"  • Notable speedy trial: {case.get('case_ref','')} (judgement: {case.get('judgement_date','')}, punishment: {case.get('punishment','')})")
            except Exception:
                pass
    # firearms
    fire_df = dfs.get("firearms", pd.DataFrame())
    fire_sel = fire_df[(fire_df["district"] == district) & (fire_df["year"] == year) & (fire_df["month"] == month)]
    if not fire_sel.empty:
        row = fire_sel.iloc[0]
        cases_reg = int(row.get("cases_registered", 0))
        persons = int(row.get("persons_arrested", 0))
        seizures = int(row.get("seizure_ammunition", 0)) if "seizure_ammunition" in row else 0
        lines.append(f"- Firearms: {cases_reg} cases registered, {persons} persons arrested, ammo seized: {seizures} units")
    # missing persons
    miss_df = dfs.get("missing", pd.DataFrame())
    miss_sel = miss_df[(miss_df["district"] == district) & (miss_df["year"] == year) & (miss_df["month"] == month)]
    if not miss_sel.empty:
        row = miss_sel.iloc[0]
        boys = int(row.get("boy_missing_start", 0))
        girls = int(row.get("girl_missing_start", 0))
        traced = int(row.get("male_traced", 0)) + int(row.get("female_traced", 0))
        lines.append(f"- Missing Persons: boys_start={boys}, girls_start={girls}, total traced (M+F)={traced}")
    # nbw
    nbw_df = dfs.get("nbw", pd.DataFrame())
    nbw_sel = nbw_df[(nbw_df["district"] == district) & (nbw_df["year"] == year) & (nbw_df["month"] == month)]
    if not nbw_sel.empty:
        row = nbw_sel.iloc[0]
        tot_nbw = int(row.get("total_nbw", 0))
        exec_total = int(row.get("executed_total", 0))
        pend_end = int(row.get("pending_end_of_month", 0))
        lines.append(f"- NBWs: total={tot_nbw}, executed={exec_total}, pending_end={pend_end}")
    # pendency
    pend_df = dfs.get("pendency", pd.DataFrame())
    pend_sel = pend_df[(pend_df["district"] == district) & (pend_df["year"] == year) & (pend_df["month"] == month)]
    if not pend_sel.empty:
        row = pend_sel.iloc[0]
        reported = int(row.get("cases_reported_during_year", 0))
        pend_pct = row.get("pendency_percentage", None)
        if pend_pct is not None:
            lines.append(f"- Pendency: {reported} reported during year; pendency {pend_pct}%")
    # preventive drives
    prev_df = dfs.get("preventive", pd.DataFrame())
    prev_sel = prev_df[(prev_df["district"] == district) & (prev_df["year"] == year) & (prev_df["month"] == month)]
    if not prev_sel.empty:
        row = prev_sel.iloc[0]
        narc_cases = int(row.get("narcotics_cases_registered", 0))
        narc_arrests = int(row.get("narcotics_persons_arrested", 0))
        lines.append(f"- Preventive Drives: narcotics_cases={narc_cases}, narcotics_arrests={narc_arrests}")
    # sand mining
    sand_df = dfs.get("sand", pd.DataFrame())
    sand_sel = sand_df[(sand_df["district"] == district) & (sand_df["year"] == year) & (sand_df["month"] == month)]
    if not sand_sel.empty:
        row = sand_sel.iloc[0]
        cases = int(row.get("cases_registered", 0))
        veh = int(row.get("vehicle_seized", 0))
        lines.append(f"- Sand Mining: cases={cases}, vehicles seized={veh}")
    # final lines: quick suggestion based on pendency or drops
    # simple flag if pendency_percentage > 30
    if not pend_sel.empty:
        pct = float(pend_sel.iloc[0].get("pendency_percentage", 0) or 0)
        if pct > 30:
            lines.append(f"⚠️ Pendency is high ({pct}%), consider targeted case-closure drive.")
    return "\n".join(lines)

# -----------------------------------------------------------------------------
# Underperformance heuristics
#  - Drop vs previous month >30% (i.e., current < 70% of previous)
#  - Total arrests / convictions below 50% of state average
# -----------------------------------------------------------------------------
def underperformance_alerts(dfs: dict, year: int, month: int, metric_field: str = "Arrests"):
    alerts = []
    # We'll look into 'preventive' or 'firearms' arrests/seizures and convictions dataset
    # First compute per-district metric from available datasets:
    # if metric_field == "Convictions" look into convictions df (ipc_bns_conviction + sll_conviction)
    conv = dfs.get("convictions", pd.DataFrame())
    drives = dfs.get("preventive", pd.DataFrame())  # preventive has narcotics_arrests etc.
    fb = dfs.get("firearms", pd.DataFrame())
    # build current and previous month frames (search across datasets)
    # For arrests, prefer firearms persons_arrested then preventive narcotics_persons_arrested
    current = {}
    previous = {}
    # helper to add values
    def add_val(d, district, val):
        d[district] = d.get(district, 0) + (0 if pd.isna(val) else float(val))
    # populate current and previous from firearms (persons_arrested)
    for df in [fb, drives]:
        if df is None or df.empty:
            continue
        for idx, row in df.iterrows():
            try:
                dist = row.get("district")
                y = int(row.get("year")) if not pd.isna(row.get("year")) else None
                m = int(row.get("month")) if not pd.isna(row.get("month")) else None
            except Exception:
                continue
            if dist is None:
                continue
            # pick arrest-like columns
            arrest_cols = ["persons_arrested", "narcotics_persons_arrested", "excise_persons_arrested", "opg_persons_arrested"]
            val = 0
            for c in arrest_cols:
                if c in row and not pd.isna(row[c]):
                    val += float(row[c])
            if val == 0:
                continue
            if y == year and m == month:
                add_val(current, dist, val)
            # prev month basic calculation (month-1, handle Jan -> Dec previous year)
            prev_year, prev_month = year, month - 1
            if prev_month == 0:
                prev_month = 12
                prev_year = year - 1
            if y == prev_year and m == prev_month:
                add_val(previous, dist, val)
    # Now generate alerts by comparing
    all_dists = set(list(current.keys()) + list(previous.keys()))
    for dist in all_dists:
        cur = current.get(dist, 0)
        prev = previous.get(dist, 0)
        # significant drop
        if prev > 0 and cur < 0.7 * prev:
            pct_drop = (prev - cur) / prev * 100
            alerts.append(f"{dist}: arrests dropped {pct_drop:.0f}% (from {prev:.0f} to {cur:.0f}) vs prev month.")
    # Average-based low performers (relative to state mean)
    vals = list(current.values())
    if vals:
        avg = sum(vals) / len(vals)
        for dist, v in current.items():
            if v < 0.5 * avg:
                alerts.append(f"{dist}: low arrests total ({v:.0f}), <50% of state avg ({avg:.1f}).")
    return alerts

# -----------------------------------------------------------------------------
# PDF generation for a district-month summary
# -----------------------------------------------------------------------------
def create_pdf_summary_buffer(title: str, summary_text: str, metrics: dict = None) -> BytesIO:
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=16, alignment=1, textColor=colors.HexColor("#0b5394"))
    story.append(Paragraph(title, title_style))
    story.append(Spacer(1, 0.12*inch))
    normal = styles["Normal"]
    # summary paragraphs
    for line in summary_text.split("\n"):
        story.append(Paragraph(line, normal))
        story.append(Spacer(1, 0.05*inch))
    if metrics:
        story.append(Spacer(1, 0.12*inch))
        story.append(Paragraph("Key metrics", styles["Heading2"]))
        table_data = [["Metric", "Value"]]
        for k, v in metrics.items():
            table_data.append([k, str(v)])
        t = Table(table_data, colWidths=[3*inch, 3*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0b5394")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey)
        ]))
        story.append(t)
    doc.build(story)
    buf.seek(0)
    return buf

# -----------------------------------------------------------------------------
# Dashboard sections: leaderboards, charts, summary generation, exports
# -----------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Leaderboards & Aggregates")

    # Top districts by total convictions (sum of ipc + sll)
    conv_df = loaded.get("convictions", pd.DataFrame())
    if not conv_df.empty:
        conv_df["total_convictions"] = conv_df.get("ipc_bns_conviction", 0).fillna(0).astype(float) + conv_df.get("sll_conviction", 0).fillna(0).astype(float)
        agg_conv = conv_df.groupby("district").total_convictions.sum().sort_values(ascending=False)
        st.subheader("Top Districts by Total Convictions (all time in dataset)")
        st.table(agg_conv.head(10).reset_index().rename(columns={"total_convictions":"Total Convictions"}))

    # Top districts by firearms cases / seizures
    fire_df = loaded.get("firearms", pd.DataFrame())
    if not fire_df.empty:
        agg_fire = fire_df.groupby("district").cases_registered.sum().sort_values(ascending=False)
        st.subheader("Top Districts by Firearms Cases Registered")
        st.table(agg_fire.head(10).reset_index().rename(columns={"cases_registered":"Cases Registered"}))

    # Top districts by narcotics arrests (from preventive dataset)
    prev_df = loaded.get("preventive", pd.DataFrame())
    if not prev_df.empty:
        if "narcotics_persons_arrested" in prev_df.columns:
            agg_narc = prev_df.groupby("district").narcotics_persons_arrested.sum().sort_values(ascending=False)
            st.subheader("Top Districts by Narcotics Arrests")
            st.table(agg_narc.head(10).reset_index().rename(columns={"narcotics_persons_arrested":"Narcotics Arrests"}))

    # Sand mining leaderboard
    sand_df = loaded.get("sand", pd.DataFrame())
    if not sand_df.empty:
        agg_sand = sand_df.groupby("district").cases_registered.sum().sort_values(ascending=False)
        st.subheader("Top Districts by Sand Mining Cases")
        st.table(agg_sand.head(10).reset_index().rename(columns={"cases_registered":"Sand Cases"}))

with col2:
    st.header("Quick Filters")
    st.markdown("Use filters on the left (sidebar) to focus the charts and summaries.")
    st.markdown("Missing datasets are shown in the Data files status expander.")

# Time-series charts (for selected district or overall)
st.header("Trends")

# plot arrests by month for selected district (use preventive narcotics + firearms)
def build_arrest_timeseries(dfs: dict, district: str = None):
    rows = []
    # firearms persons_arrested
    fb = dfs.get("firearms", pd.DataFrame())
    if not fb.empty:
        cols = ["district", "year", "month", "persons_arrested"]
        for _, r in fb[cols].iterrows():
            try:
                rows.append({
                    "district": r["district"],
                    "year": int(r["year"]) if not pd.isna(r["year"]) else None,
                    "month": int(r["month"]) if not pd.isna(r["month"]) else None,
                    "arrests": float(r.get("persons_arrested", 0) or 0),
                    "source": "firearms"
                })
            except Exception:
                continue
    pv = dfs.get("preventive", pd.DataFrame())
    if not pv.empty:
        for _, r in pv[["district","year","month","narcotics_persons_arrested"]].iterrows():
            try:
                rows.append({
                    "district": r["district"],
                    "year": int(r["year"]) if not pd.isna(r["year"]) else None,
                    "month": int(r["month"]) if not pd.isna(r["month"]) else None,
                    "arrests": float(r.get("narcotics_persons_arrested", 0) or 0),
                    "source": "preventive_narcotics"
                })
            except Exception:
                continue
    df_ts = pd.DataFrame(rows)
    if df_ts.empty:
        return df_ts
    if district and district != "All":
        df_ts = df_ts[df_ts["district"] == district]
    df_ts["date"] = pd.to_datetime(df_ts.apply(lambda r: f"{int(r.year)}-{int(r.month):02d}-01" if (not pd.isna(r.year) and not pd.isna(r.month)) else None, axis=1))
    df_ts = df_ts.dropna(subset=["date"]).groupby(["date"]).arrests.sum().reset_index()
    return df_ts

ts_df = build_arrest_timeseries(loaded, sel_district if sel_district != "All" else None)
if not ts_df.empty:
    fig = px.line(ts_df, x="date", y="arrests", title=f"Total Arrests Time Series ({'All districts' if sel_district=='All' else sel_district})")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No arrest timeseries data available from preventive/firearms datasets for selected filters.")

# -----------------------------------------------------------------------------
# Underperformance alerts (current selected year/month)
# -----------------------------------------------------------------------------
st.header("Underperformance Alerts")
alerts = underperformance_alerts(loaded, sel_year if sel_year != "All" else (max(years) if years else datetime.now().year), sel_month if sel_month != "All" else (max(months) if months else datetime.now().month))
if alerts:
    for a in alerts:
        st.warning(a)
else:
    st.success("No underperformance alerts for the selected period (based on available datasets).")

# -----------------------------------------------------------------------------
# Per-district-month summarization and export
# -----------------------------------------------------------------------------
st.header("District-Month Summary & Exports")

# if user selects a district & year & month and clicks Generate, create summary and provide download buttons
selected_for_summary = st.multiselect("Select district(s) to generate summaries for (leave blank to use filter)", [] if not districts else districts[:3] , help="Pick districts to generate PDF/CSV summaries. By default you can leave blank and use selected filters.")
gen_button = st.button("Generate Summaries for Visible Filter")

# decide list of districts to generate
if selected_for_summary:
    target_districts = selected_for_summary
else:
    if sel_district == "All":
        target_districts = districts
    else:
        target_districts = [sel_district]

generated_items = []
for dist in target_districts:
    # for each district, find all year-month combos present or use selected filter
    # build list of (year, month) tuples
    combos = set()
    for dset in loaded.values():
        if dset is not None and not dset.empty:
            tmp = dset[dset["district"] == dist][["year","month"]].dropna()
            for _, r in tmp.iterrows():
                try:
                    combos.add((int(r["year"]), int(r["month"])))
                except Exception:
                    pass
    # if user selected specific year/month, limit combos
    if sel_year != "All" and sel_month != "All":
        combos = {(int(sel_year), int(sel_month))}
    if not combos:
        combos = {(sel_year if sel_year!="All" else (max(years) if years else datetime.now().year),
                   sel_month if sel_month!="All" else (max(months) if months else datetime.now().month))}
    for (y, m) in sorted(list(combos)):
        summary_text = generate_summary(dist, y, m, loaded)
        # prepare small metrics object
        metrics = {}
        # add quick numbers if present
        cv = loaded.get("convictions", pd.DataFrame())
        cvsel = cv[(cv["district"]==dist) & (cv["year"]==y) & (cv["month"]==m)]
        if not cvsel.empty:
            row = cvsel.iloc[0]
            metrics["IPC Convictions"] = int(row.get("ipc_bns_conviction",0) or 0)
            metrics["SLL Convictions"] = int(row.get("sll_conviction",0) or 0)
        fb = loaded.get("firearms", pd.DataFrame())
        fbsel = fb[(fb["district"]==dist) & (fb["year"]==y) & (fb["month"]==m)]
        if not fbsel.empty:
            row = fbsel.iloc[0]
            metrics["Firearms Cases Registered"] = int(row.get("cases_registered",0) or 0)
            metrics["Firearms Persons Arrested"] = int(row.get("persons_arrested",0) or 0)
        # create downloadable pdf
        pdf_buf = create_pdf_summary_buffer(f"{dist} - {m}/{y}", summary_text, metrics)
        key_name = f"{dist}_{y}_{m}"
        generated_items.append((dist,y,m,summary_text,metrics,pdf_buf))

if gen_button:
    st.success(f"Prepared {len(generated_items)} summaries.")
# Display generated items and allow downloads
if generated_items:
    for dist,y,m,summary_text,metrics,pdf_buf in generated_items:
        st.subheader(f"{dist} — {m}/{y}")
        st.text(summary_text)
        csv_row = {
            "district": dist,
            "year": y,
            "month": m,
            "summary": summary_text
        }
        # JSON/CSV download of summary row
        csv_bytes = pd.DataFrame([csv_row]).to_csv(index=False).encode("utf-8")
        st.download_button(f"Download Summary CSV ({dist} {m}-{y})", data=csv_bytes, file_name=f"summary_{dist}_{y}_{m}.csv", mime="text/csv")
        st.download_button(f"Download Summary PDF ({dist} {m}-{y})", data=pdf_buf, file_name=f"summary_{dist}_{y}_{m}.pdf", mime="application/pdf")

# Bulk export of processed data (aggregated summaries)
if st.button("Export All Aggregated Summaries (CSV)"):
    export_rows = []
    for dist,y,m,summary_text,metrics,pdf_buf in generated_items:
        export_rows.append({
            "district": dist,
            "year": y,
            "month": m,
            "summary": summary_text,
            **(metrics or {})
        })
    if export_rows:
        df_export = pd.DataFrame(export_rows)
        st.download_button("Download aggregated CSV", data=df_export.to_csv(index=False).encode("utf-8"), file_name="aggregated_summaries.csv", mime="text/csv")
    else:
        st.info("No summaries generated yet. Click 'Generate Summaries for Visible Filter' first.")

# -----------------------------------------------------------------------------
# Show raw loaded datasets for debugging / inspection
# -----------------------------------------------------------------------------
with st.expander("Inspect loaded datasets (raw)", expanded=False):
    for k, df in loaded.items():
        st.subheader(k)
        if df is None or df.empty:
            st.write("No data loaded for this dataset.")
        else:
            st.dataframe(df.head(30))

# -----------------------------------------------------------------------------
# Footer: quick instructions
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    **Notes & tips**
    - The app reads JSON files from `./data/`. Files may contain a single object or an array of objects.
    - If `spaCy` and the language model (`en_core_web_sm`) are available, the app uses spaCy's lemmatizer for better textual phrasing in summaries. If not available, it will use a lightweight fallback.
    - Underperformance checks are **heuristic rule-based** (no ML models). Adjust thresholds in `underperformance_alerts()` as you wish.
    - You can customize summary templates in `generate_summary()` to include more domain-specific phrasing.
    """
)
