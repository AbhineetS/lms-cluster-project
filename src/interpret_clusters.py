import pandas as pd
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CSV = ROOT / "outputs" / "features_with_clusters.csv"

def interpret_clusters(features_csv=FEATURES_CSV):
    df = pd.read_csv(features_csv)
    
    # weekly event columns
    event_cols = sorted([c for c in df.columns if c.startswith("events_w")], key=lambda s: int(s.split("_w")[1]))
    
    overall_median = df[event_cols].mean(axis=1).median()

    cluster_summary = {}
    for c in sorted(df['cluster'].unique()):
        sub = df[df['cluster'] == c]
        mean_mean = sub[event_cols].mean(axis=1).mean()
        std_mean = sub[event_cols].mean(axis=1).std()
        mean_slope = sub['events_slope'].mean()

        rep_traj = sub[event_cols].mean().tolist()
        top_ids = sub.sort_values('events_mean', ascending=False).head(3)['student_id'].tolist()
        low_ids = sub.sort_values('events_mean', ascending=True).head(3)['student_id'].tolist()

        # basic interpretation
        if mean_mean > overall_median * 1.25:
            label = "Consistent High Engagement"
            desc = "Students with strong, stable participation across weeks."
        elif mean_mean < overall_median * 0.5:
            label = "Low Activity / Minimal Engagement"
            desc = "Students with very low activity — often only submit items."
        elif mean_slope < 0:
            label = "Fading Engagement"
            desc = "Students whose activity is dropping over time — at risk."
        else:
            label = "Moderate or Irregular Engagement"
            desc = "Students with average but inconsistent patterns."

        cluster_summary[c] = {
            "cluster": int(c),
            "label": label,
            "description": desc,
            "mean_events": float(mean_mean),
            "mean_slope": float(mean_slope),
            "top_examples": top_ids,
            "low_examples": low_ids,
            "trajectory": rep_traj
        }

    return cluster_summary


if __name__ == "__main__":
    summary = interpret_clusters()
    out_file = ROOT / "outputs" / "cluster_interpretation.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print("Saved:", out_file)