# app/pages/01_Trajectory.py
import os
import sys
from typing import Tuple, List

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# -----------------------
# Helper: discover outputs path (project root / app folder)
# -----------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POSSIBLE_OUTPUT_DIRS = [
    os.path.join(ROOT, "outputs"),         # project-root/outputs
    os.path.join(os.path.dirname(__file__), "outputs"),  # app/outputs
]

def find_outputs_dir() -> str:
    for d in POSSIBLE_OUTPUT_DIRS:
        if os.path.isdir(d):
            return d
    # default to project-root/outputs even if missing (shows a friendly error later)
    return os.path.join(ROOT, "outputs")

OUTPUTS_DIR = find_outputs_dir()

# -----------------------
# CSV filenames
# -----------------------
BASE_CSV = os.path.join(OUTPUTS_DIR, "features_with_clusters.csv")
DTW_CSV = os.path.join(OUTPUTS_DIR, "features_with_clusters_dtw.csv")

# -----------------------
# UI
# -----------------------
st.title("Weekly Trajectory Analysis")
st.write("Explore cluster-average student trajectories. Use the week-range selector to zoom in (start → end).")

use_dtw = st.checkbox("Use DTW clustering (if available)")

# choose which file to read
csv_to_use = DTW_CSV if use_dtw else BASE_CSV
csv_name = os.path.basename(csv_to_use)

if not os.path.isfile(csv_to_use):
    # helpful error message with next steps
    if use_dtw:
        st.error(
            f"DTW CSV not found: `{csv_to_use}`.\n\n"
            "If you want DTW view, create `features_with_clusters_dtw.csv` in the `outputs/` folder, "
            "or uncheck the DTW box to use the standard clustering CSV."
        )
    else:
        st.error(
            f"File not found: `{csv_to_use}`\n\n"
            "Make sure you ran the preprocessing and clustering steps to produce `features_with_clusters.csv`.\n\n"
            "From project root:\n"
            "  python3 src/preprocess.py\n"
            "  python3 src/train_cluster.py\n\n"
            f"Your outputs directory is being searched at: `{OUTPUTS_DIR}` (checked {POSSIBLE_OUTPUT_DIRS})."
        )
    st.stop()

# -----------------------
# Load CSV and detect week columns
# -----------------------
df = pd.read_csv(csv_to_use)
# find columns like events_w1, events_w2, ...
week_cols = [c for c in df.columns if c.startswith("events_w")]
if not week_cols:
    st.error(f"No week columns (events_w*) found in `{csv_to_use}`. Found columns: {list(df.columns)[:20]}")
    st.stop()

# infer week numbers and sort
week_cols = sorted(week_cols, key=lambda c: int(c.split("_w")[-1]))

min_week = 1
# compute max week from col names
try:
    max_week = max(int(c.split("_w")[-1]) for c in week_cols)
except Exception:
    max_week = len(week_cols)

# cluster label column expected: 'cluster' or 'clusters'
cluster_col = "cluster" if "cluster" in df.columns else ("clusters" if "clusters" in df.columns else None)
if cluster_col is None:
    st.error(f"No cluster label column found in `{csv_to_use}`. Expected 'cluster' or 'clusters' column.")
    st.stop()

# -----------------------
# Week range selector (start -> end)
# -----------------------
start_week, end_week = st.select_slider(
    "Select week range (start → end)",
    options=list(range(min_week, max_week + 1)),
    value=(min_week, max_week),
    format_func=lambda x: f"W{x}"
)

# filter week columns to selected range
selected_cols = [f"events_w{w}" for w in range(start_week, end_week + 1) if f"events_w{w}" in df.columns]
if not selected_cols:
    st.error("Selected week range contains no columns in the CSV.")
    st.stop()

# -----------------------
# Build cluster-average trajectories
# -----------------------
clusters = sorted(df[cluster_col].unique().tolist())
cluster_traces = []
for cl in clusters:
    sub = df.loc[df[cluster_col] == cl, selected_cols]
    # compute average per week (use mean, ignoring NaN)
    avg = sub.mean(axis=0).values
    weeks = [int(c.split("_w")[-1]) for c in selected_cols]
    cluster_traces.append((cl, weeks, avg))

# -----------------------
# Plot with Plotly (line plot, markers, area)
# -----------------------
fig = go.Figure()
palette = [
    "#2E8B8B", "#F4A261", "#E76F51", "#9D4EDD", "#4CC9F0",
    "#06D6A0", "#EF476F", "#118AB2"
]  # reusable color list

for i, (cl, weeks, avg) in enumerate(cluster_traces):
    color = palette[i % len(palette)]
    fig.add_trace(
        go.Scatter(
            x=weeks,
            y=avg,
            mode="lines+markers",
            name=f"Cluster {cl}",
            line=dict(color=color, width=2),
            marker=dict(size=6),
            fill="tozeroy",
            hovertemplate="Week %{x}<br>Avg events: %{y:.2f}<extra></extra>",
        )
    )

fig.update_layout(
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis_title="Week",
    yaxis_title="Average events",
    legend_title="Cluster",
    template="simple_white",
    hovermode="x unified",
    height=420,
)

# format x-axis to show integer ticks
fig.update_xaxes(dtick=1, tickmode="linear")

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Optional: show raw table / download
# -----------------------
with st.expander("Show sample rows (raw)"):
    st.dataframe(df.head(200))

if st.button("Download CSV (clusters used)"):
    with open(csv_to_use, "rb") as f:
        st.download_button("Download CSV", f, file_name=os.path.basename(csv_to_use))