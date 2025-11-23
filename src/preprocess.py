# src/preprocess.py
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Filenames (adjust if your files have different names)
VLE_FILE = DATA_DIR / "studentVle.csv"
INFO_FILE = DATA_DIR / "studentInfo.csv"  # optional

def detect_date_column(df):
    for cand in ["date", "timestamp", "date_access", "activity_date", "date_time"]:
        if cand in df.columns:
            return cand
    return None

def build_week_index_from_integers(df, col):
    """
    When 'date' is integer days offset (can be negative), convert to week index.
    week = ((date - min_date) // 7) + 1
    """
    # make numeric
    num = pd.to_numeric(df[col], errors="coerce")
    if num.isna().all():
        raise ValueError(f"Column {col} cannot be parsed as numbers for integer-based week indexing.")
    minv = int(num.min())
    df["week"] = ((num - minv) // 7).astype(int) + 1
    return df

def build_week_index_from_timestamps(df, col):
    df[col] = pd.to_datetime(df[col], errors="coerce")
    if df[col].isna().all():
        raise ValueError(f"Timestamp column {col} could not be parsed as datetimes.")
    start = df[col].min().normalize()
    df["week"] = ((df[col] - start).dt.days // 7).astype(int) + 1
    return df

def main():
    print("Loading studentVle...")
    vle = pd.read_csv(VLE_FILE)
    print("studentVle columns:", list(vle.columns))

    ts_col = detect_date_column(vle)
    if ts_col is None:
        raise SystemExit("No common timestamp or date column found in studentVle.csv. Please provide the column name.")
    print("Using date column:", ts_col)
    col_dtype = vle[ts_col].dtype
    print("Raw dtype:", col_dtype)

    # choose approach based on dtype
    if np.issubdtype(col_dtype, np.integer) or np.issubdtype(col_dtype, np.number):
        print("Interpreting date column as integer days offset -> building weeks from integers")
        vle = build_week_index_from_integers(vle, ts_col)
    else:
        print("Interpreting date column as datetime-ish -> building weeks from timestamps")
        vle = build_week_index_from_timestamps(vle, ts_col)

    max_week = int(vle["week"].max())
    print("Detected week range 1..", max_week)

    # Determine per-row event value (prefer sum_click if present)
    if "sum_click" in vle.columns:
        vle["event_value"] = pd.to_numeric(vle["sum_click"], errors="coerce").fillna(0)
        agg_mode = "sum_click"
    else:
        vle["event_value"] = 1
        agg_mode = "count"
    print("Aggregation mode:", agg_mode)

    # Use id_student column (OULAD uses 'id_student')
    if "id_student" not in vle.columns:
        raise SystemExit("Expected 'id_student' column in studentVle.csv but not found.")

    # Aggregate weekly per student
    agg = vle.groupby(["id_student", "week"], as_index=False).agg(events=("event_value", "sum"))

    # ensure every student has entries for all weeks (fill zeros)
    students = agg["id_student"].unique()
    full_index = pd.MultiIndex.from_product([students, range(1, max_week+1)], names=["id_student", "week"])
    full = pd.DataFrame(index=full_index).reset_index()
    agg = full.merge(agg, on=["id_student", "week"], how="left").fillna(0)

    # pivot to wide form: events_w1, events_w2, ...
    pivot = agg.pivot(index="id_student", columns="week", values="events").fillna(0)
    pivot.columns = [f"events_w{c}" for c in pivot.columns]
    # ensure columns sorted by week
    pivot = pivot.reindex(sorted(pivot.columns, key=lambda x: int(x.split("_w")[1])), axis=1)

    # robust slope estimator (works for 0,1,N weeks without using polyfit)
    def slope(arr):
        arr = np.array(arr, dtype=float)
        if arr.size < 2 or np.all(np.isnan(arr)) or np.all(arr == 0):
            return 0.0
        x = np.arange(arr.size, dtype=float)
        x_mean = x.mean()
        y_mean = arr.mean()
        x_cent = x - x_mean
        y_cent = arr - y_mean
        denom = (x_cent * x_cent).sum()
        if denom == 0 or np.isclose(denom, 0.0):
            return 0.0
        m = (x_cent * y_cent).sum() / denom
        return float(m)

    pivot["events_slope"] = pivot.apply(lambda row: slope(row.values), axis=1)
    pivot["events_mean"] = pivot[[c for c in pivot.columns if c.startswith("events_w")]].mean(axis=1)

    pivot = pivot.reset_index().rename(columns={"id_student": "student_id"})
    out_path = OUT_DIR / "features.csv"
    pivot.to_csv(out_path, index=False)
    print("Saved features to:", out_path)
    print("Shape:", pivot.shape)
    print("Example rows:")
    print(pivot.head())

if __name__ == "__main__":
    main()