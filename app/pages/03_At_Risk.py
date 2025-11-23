# 03_At_Risk.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import re

st.set_page_config(page_title="At Risk", layout="wide")

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "outputs" / "features_with_clusters.csv"

st.title("⚠️ At-Risk Students Dashboard")
st.write("Students with declining engagement are highlighted here (negative slope and below-median mean). Use controls to tune bins, smoothing and y-axis scale.")

# load
try:
    df = pd.read_csv(CSV_PATH)
except Exception:
    st.error(f"File not found or could not be read: {CSV_PATH}")
    st.stop()

if "events_slope" not in df.columns:
    st.error("Column 'events_slope' not found in dataset.")
    st.stop()

# controls
with st.sidebar:
    st.header("Controls")
    bins = st.slider("Histogram bins", min_value=10, max_value=80, value=30, step=2)
    smoothing = st.checkbox("Smooth counts (3-bin rolling)", value=True)
    # y-axis upper bound: default 100 as requested (0-100)
    y_max = st.number_input("Y-axis max (counts)", min_value=10, max_value=10000, value=100, step=10)
    cluster_filter = st.selectbox("Filter by cluster (optional)", options=["All"] + sorted(df["cluster"].unique().tolist()))
    st.markdown("---")
    st.write("Tip: increase bins for more detail or raise Y-axis max if values exceed 100.")

# apply cluster filter if selected
data = df.copy()
if cluster_filter != "All":
    data = data[data["cluster"] == cluster_filter]

# numeric conversion for slope
data["events_slope"] = pd.to_numeric(data["events_slope"], errors="coerce")
risk = data[data["events_slope"] < 0].copy()
if risk.empty:
    st.info("No at-risk rows (negative slopes) after filters.")
    st.stop()

# compute histogram counts -> line-style (bin centers + counts)
counts, bin_edges = np.histogram(risk["events_slope"].dropna(), bins=bins)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
hist_df = pd.DataFrame({"slope": bin_centers, "count": counts})

# smoothing
if smoothing and len(hist_df) >= 3:
    hist_df["count_smooth"] = hist_df["count"].rolling(3, center=True, min_periods=1).mean()
else:
    hist_df["count_smooth"] = hist_df["count"]

# Plot as line (matches style of page 1)
fig = px.line(hist_df, x="slope", y="count_smooth", markers=True, title="Distribution of Negative Engagement Slopes (smoothed)")
fig.update_traces(line=dict(width=3), marker=dict(size=6), fill="tozeroy")
fig.update_layout(xaxis_title="Slope", yaxis_title="Count", margin=dict(l=40, r=20, t=60, b=40))
# set y axis range to 0..y_max as requested; Plotly allows setting a fixed range
fig.update_yaxes(range=[0, float(y_max)])

st.plotly_chart(fig, use_container_width=True)

# download
png = fig.to_image(format="png", width=1200, height=600, scale=2)
st.download_button("📥 Download PNG of Risk Graph", png, file_name="at_risk_slope_distribution.png", mime="image/png")

# At-risk table (heuristic: negative slope + below-median mean)
median_mean = pd.to_numeric(df.get("events_mean", pd.Series(dtype=float)), errors="coerce").median()
at_risk = df[(pd.to_numeric(df["events_slope"], errors="coerce") < 0) & (pd.to_numeric(df.get("events_mean", 0), errors="coerce") < median_mean)]
if cluster_filter != "All":
    at_risk = at_risk[at_risk["cluster"] == cluster_filter]

st.markdown("## At-Risk Students List")
st.write(f"Total flagged (heuristic): {len(at_risk):,}")
st.dataframe(at_risk[["student_id", "cluster", "events_slope", "events_mean"]].sort_values("events_slope").head(500), height=320)