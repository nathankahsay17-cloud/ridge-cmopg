from pathlib import Path
import pandas as pd
import numpy as np

def load_omics(processed_dir):
    processed_dir = Path(processed_dir)
    expr = pd.read_csv(processed_dir / "expression.csv")
    mut = pd.read_csv(processed_dir / "mutation.csv")
    cn = pd.read_csv(processed_dir / "copy_number.csv")
    return expr, mut, cn

def build_pair_features(pairs, expr, mut, cn, cell_col="DepMap_ID", gene_col="gene"):
    expr_i = expr.set_index(cell_col)
    mut_i = mut.set_index(cell_col)
    cn_i = cn.set_index(cell_col)

    rows = []
    y = []
    for _, r in pairs.iterrows():
        c = r[cell_col]
        g = r[gene_col]
        if g not in expr_i.columns:
            continue
        feat = {
            "expr_target": float(expr_i.loc[c, g]),
            "mut_target": float(mut_i.loc[c, g]) if g in mut_i.columns else 0.0,
            "cn_target": float(cn_i.loc[c, g]) if g in cn_i.columns else 0.0,
            "expr_mean": float(expr_i.loc[c].mean()),
            "mut_burden": float(mut_i.loc[c].mean()),
            "cn_mean": float(cn_i.loc[c].mean()),
        }
        rows.append(feat)
        y.append(float(r["dependency_score"]))
    X = pd.DataFrame(rows)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X.clip(-10, 10)

    y = np.array(y, dtype=np.float32)
    mask = np.isfinite(y)
    return X.loc[mask].reset_index(drop=True), y[mask]
