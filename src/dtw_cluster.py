# src/dtw_cluster.py
import numpy as np
import pandas as pd
from pathlib import Path
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

ROOT = Path(__file__).resolve().parents[1]

def load_time_series_from_features(path=ROOT / "outputs" / "features.csv",
                                   weeks_prefix="events_w"):
    df = pd.read_csv(path)
    # find event columns: events_w1 ... events_wN
    cols = [c for c in df.columns if c.startswith(weeks_prefix)]
    ts = df[cols].fillna(0).values.astype(float)
    return df, ts, cols

def dtw_kmeans(n_clusters=4, max_iter=50, seed=0):
    df, ts, cols = load_time_series_from_features()
    # ts shape -> (n_samples, n_weeks)
    # tslearn expects shape (n_samples, ts_len, 1)
    X = ts.reshape((ts.shape[0], ts.shape[1], 1))
    scaler = TimeSeriesScalerMeanVariance()  # standardize
    Xs = scaler.fit_transform(X)
    # Use softdtw or dtw
    model = TimeSeriesKMeans(n_clusters=n_clusters,
                             metric="dtw",
                             max_iter=max_iter,
                             random_state=seed,
                             n_init=2)
    labels = model.fit_predict(Xs)
    df_out = df.copy()
    df_out["cluster_dtw"] = labels
    out_path = ROOT / "outputs" / "features_with_clusters_dtw.csv"
    df_out.to_csv(out_path, index=False)
    print("Saved DTW-clustered features to:", out_path)
    return out_path, model