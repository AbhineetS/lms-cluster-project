# src/check_date.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VLE = DATA_DIR / "studentVle.csv"

print("Loading:", VLE)
df = pd.read_csv(VLE)

print("\nColumns:", list(df.columns))

# Basic info
print("\nRow count:", len(df))

# Show dtype and sample values for 'date' column (if present)
if 'date' in df.columns:
    col = df['date']
    print("\n'date' dtype:", col.dtype)
    print("'date' sample values (first 20):")
    print(col.head(20).to_list())
    try:
        # try convert to numeric safely
        num = pd.to_numeric(col, errors='coerce')
        print("\n'date' numeric min/max/unique-count:")
        print(" min:", num.min(), " max:", num.max(), " nunique:", num.nunique())
        print("\nSome value counts (top 10):")
        print(num.value_counts().head(10))
    except Exception as e:
        print("Could not analyze 'date' numerically:", e)
else:
    print("\nNo 'date' column found in studentVle.csv")

# Also show code_presentation distribution (useful)
if 'code_presentation' in df.columns:
    print("\ncode_presentation value counts (top 10):")
    print(df['code_presentation'].value_counts().head(10))