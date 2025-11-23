# src/train_cluster.py
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs"

def main():
    feats_path = OUT_DIR / "features.csv"
    print("Loading features from:", feats_path)
    df = pd.read_csv(feats_path)
    # Keep only numeric columns for clustering (exclude student_id)
    student_col = "student_id" if "student_id" in df.columns else df.columns[0]
    X = df.drop(columns=[student_col]).fillna(0)

    print("Feature matrix shape:", X.shape)

    # Scale
    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X)

    # Choose k
    k = 4  # start with 4 clusters (tune later if needed)
    print("Training KMeans with k =", k)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)

    # attach labels and save
    df["cluster"] = labels
    out_csv = OUT_DIR / "features_with_clusters.csv"
    df.to_csv(out_csv, index=False)
    print("Saved features with cluster labels to:", out_csv)

    # save model and scaler for later use
    dump(km, OUT_DIR / "kmeans_model.joblib")
    dump(scaler, OUT_DIR / "scaler.joblib")
    print("Saved model and scaler to outputs/")

if __name__ == "__main__":
    main()