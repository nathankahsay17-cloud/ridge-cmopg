import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr
from .utils import load_config, ensure_dirs
from .features import load_omics, build_pair_features

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 2 else float("nan"),
        "spearman": float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 2 else float("nan"),
    }

def main(config, split="zero_shot_gene"):
    cfg = load_config(config)
    ensure_dirs(cfg)
    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    split_dir = proc / f"splits_{split}"
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}. Run splits.py first.")

    train = pd.read_csv(split_dir / "train.csv")
    valid = pd.read_csv(split_dir / "valid.csv")
    test = pd.read_csv(split_dir / "test.csv")

    expr, mut, cn = load_omics(proc)
    cell_col = cfg["columns"]["cell_line_id"]
    gene_col = cfg["columns"]["gene"]

    X_train, y_train = build_pair_features(train, expr, mut, cn, cell_col, gene_col)
    X_valid, y_valid = build_pair_features(valid, expr, mut, cn, cell_col, gene_col)
    X_test, y_test = build_pair_features(test, expr, mut, cn, cell_col, gene_col)

    results = {}

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    results["ridge_valid"] = metrics(y_valid, ridge.predict(X_valid))
    results["ridge_test"] = metrics(y_test, ridge.predict(X_test))

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results["random_forest_valid"] = metrics(y_valid, rf.predict(X_valid))
    results["random_forest_test"] = metrics(y_test, rf.predict(X_test))

    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(X_train, y_train)
        results["xgboost_valid"] = metrics(y_valid, xgb.predict(X_valid))
        results["xgboost_test"] = metrics(y_test, xgb.predict(X_test))
    except Exception as e:
        results["xgboost_error"] = str(e)

    out_path = outputs / "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"Saved {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    args = parser.parse_args()
    main(args.config, args.split)
