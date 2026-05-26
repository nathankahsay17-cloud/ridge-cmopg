from pathlib import Path
import yaml
import pandas as pd
import numpy as np

def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dirs(cfg):
    for key in ["raw_dir", "processed_dir", "outputs_dir"]:
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)

def read_csv(path):
    return pd.read_csv(path)

def zscore_df(df: pd.DataFrame, id_col: str):
    out = df.copy()
    feature_cols = [c for c in out.columns if c != id_col]
    vals = out[feature_cols].apply(pd.to_numeric, errors="coerce")
    vals = vals.replace([np.inf, -np.inf], np.nan)
    vals = vals.fillna(vals.median(numeric_only=True)).fillna(0.0)
    z = (vals - vals.mean()) / (vals.std(ddof=0) + 1e-8)
    z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    z = z.clip(-10, 10)
    out[feature_cols] = z
    return out

def save_parquet_or_csv(df: pd.DataFrame, path: Path):
    # CSV is used for maximum portability.
    df.to_csv(path, index=False)

def top_variable_columns(df: pd.DataFrame, id_col: str, k: int):
    feature_cols = [c for c in df.columns if c != id_col]
    variances = df[feature_cols].var(axis=0).sort_values(ascending=False)
    keep = [id_col] + list(variances.head(k).index)
    return df[keep]
