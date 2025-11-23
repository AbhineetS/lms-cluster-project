# 02_Student_Insights.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import re

st.set_page_config(page_title="Student Insights", layout="wide")

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "outputs" / "features_with_clusters.csv"

st.title("👤 Individual Student Insight")
st.write("Enter a student ID to view engagement profile and cluster assignment. Use controls to zoom weeks & smoothing.")

# load dataset (robust)
try:
    df = pd.read_csv(CSV_PATH)
except Exception:
    st.error(f"File not found or could not be read: {CSV_PATH}")
    st.stop()

# event columns detection and sorting
event_cols = [c for c in df.columns if c.startswith("events_w")]
def week_num_from_col(c):
    m = re.search(r"(\d+)", c)
    return int(m.group(1)) if m else None

sorted_pairs = sorted([(week_num_from_col(c), c) for c in event_cols], key=lambda x: x[0])
if not sorted_pairs:
    st.error("No event week columns (events_wN) found in dataset.")
    st.stop()

weeks_sorted, cols_sorted = zip(*sorted_pairs)
min_week, max_week = min(weeks_sorted), max(weeks_sorted)

# ---------------------------------------------------
# Controls (sidebar)
# ---------------------------------------------------
with st.sidebar:
    st.header("Controls")
    week_start, week_end = st.select_slider(
        "Show week range (start → end)",
        options=list(range(min_week, max_week + 1)),
        value=(max(max_week-3, min_week), max_week),
        format_func=lambda x: f"W{x}"
    )
    smoothing = st.checkbox("3-week smoothing", value=True)
    cluster_filter = st.selectbox("Filter: cluster (optional)", options=["All"] + sorted(df["cluster"].unique().tolist()))
    st.markdown("---")
    st.write("Tip: select a student ID on the page to inspect individual trajectory.")

# Student selector (main area)
student_list = df["student_id"].astype(str).tolist()
student_sel = st.selectbox("Student ID", options=student_list, index=0)

# find row
row = df[df["student_id"].astype(str) == str(student_sel)]
if row.empty:
    st.error("Selected student not found.")
    st.stop()
row = row.iloc[0]

# allow optional cluster filter to restrict dataset context (for context displays)
if cluster_filter != "All":
    context_df = df[df["cluster"] == cluster_filter]
else:
    context_df = df

# Build student's per-week series within selected week window
selected_cols = [c for c in cols_sorted if week_num_from_col(c) >= week_start and week_num_from_col(c) <= week_end]
if not selected_cols:
    st.error("No columns in selected week range.")
    st.stop()

student_series = row[list(selected_cols)].astype(float)
plot_df = pd.DataFrame({
    "week": [week_num_from_col(c) for c in student_series.index],
    "events": student_series.values
}).sort_values("week")

# smoothing
if smoothing and len(plot_df) >= 3:
    plot_df["events"] = plot_df["events"].rolling(3, center=True, min_periods=1).mean()

# line plot with filled area to match page 1 style
fig = px.line(plot_df, x="week", y="events", markers=True, title=f"Student {student_sel} — engagement (weeks {week_start} → {week_end})")
fig.update_traces(fill="tozeroy", line=dict(width=2), marker=dict(size=6))
fig.update_layout(xaxis_title="Week", yaxis_title="Events", margin=dict(l=40, r=20, t=50, b=40))

st.plotly_chart(fig, use_container_width=True)

# Download button
png = fig.to_image(format="png", width=1200, height=600, scale=2)
st.download_button("📥 Download student plot PNG", png, file_name=f"student_{student_sel}_weeks_{week_start}_{week_end}.png", mime="image/png")

# Small context metrics and cluster info
col1, col2, col3 = st.columns([1,1,1])
col1.metric("Cluster (student)", str(row.get("cluster", "N/A")))
col2.metric("Student mean events", f"{float(row.get('events_mean', 0)):.2f}")
col3.metric("Student slope", f"{float(row.get('events_slope', 0)):.3f}")

st.markdown("---")
st.subheader("Context: cluster distribution (optional)")
# show cluster distribution as small line/area average per week for the student's cluster (if available)
student_cluster = row.get("cluster", None)
if student_cluster is not None:
    cluster_df = df[df["cluster"] == student_cluster]
    if not cluster_df.empty:
        cluster_means = cluster_df[selected_cols].apply(pd.to_numeric, errors="coerce").mean(axis=0)
        if smoothing and len(cluster_means) >= 3:
            cluster_means = cluster_means.rolling(3, center=True, min_periods=1).mean()
        cluster_plot_df = pd.DataFrame({"week":[week_num_from_col(c) for c in cluster_means.index], "avg_events": cluster_means.values})
        cfig = px.line(cluster_plot_df, x="week", y="avg_events", markers=True, title=f"Cluster {student_cluster} mean (weeks {week_start}->{week_end})")
        cfig.update_traces(fill="tozeroy", line=dict(width=2), marker=dict(size=5))
        cfig.update_layout(xaxis_title="Week", yaxis_title="Avg events", margin=dict(l=40, r=20, t=40, b=40))
        st.plotly_chart(cfig, use_container_width=True)
    else:
        st.info("No other members in student's cluster to show context.")
else:
    st.info("Student cluster not present in row.")