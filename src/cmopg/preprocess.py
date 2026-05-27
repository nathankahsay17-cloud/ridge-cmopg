import argparse
from pathlib import Path
import pandas as pd
from .utils import load_config, ensure_dirs, zscore_df, top_variable_columns

def main(config):
    cfg = load_config(config)
    ensure_dirs(cfg)

    raw = Path(cfg["paths"]["raw_dir"])
    proc = Path(cfg["paths"]["processed_dir"])
    files = cfg["files"]
    cell_col = cfg["columns"]["cell_line_id"]
    gene_col = cfg["columns"]["gene"]

    dependency = pd.read_csv(raw / files["dependency"])
    expression = pd.read_csv(raw / files["expression"])
    mutation = pd.read_csv(raw / files["mutation"])
    copy_number = pd.read_csv(raw / files["copy_number"])
    gene_edges = pd.read_csv(raw / files["gene_edges"])
    gene_pathway_edges = pd.read_csv(raw / files["gene_pathway_edges"])

    # Keep only shared cell lines.
    shared_cells = set(dependency[cell_col]) & set(expression[cell_col]) & set(mutation[cell_col]) & set(copy_number[cell_col])
    dependency = dependency[dependency[cell_col].isin(shared_cells)].copy()
    expression = expression[expression[cell_col].isin(shared_cells)].copy()
    mutation = mutation[mutation[cell_col].isin(shared_cells)].copy()
    copy_number = copy_number[copy_number[cell_col].isin(shared_cells)].copy()

    # Standardize numeric omics.
    top_k = int(cfg["preprocess"]["top_variable_genes"])
    expression = top_variable_columns(expression, cell_col, min(top_k, expression.shape[1] - 1))
    copy_number = copy_number[[cell_col] + [c for c in expression.columns if c != cell_col and c in copy_number.columns]]
    mutation = mutation[[cell_col] + [c for c in expression.columns if c != cell_col and c in mutation.columns]]

    expression = zscore_df(expression, cell_col).fillna(0.0)
    copy_number = zscore_df(copy_number, cell_col).fillna(0.0)
    mutation = mutation.fillna(0.0)

    # Restrict labels to genes we have as features.
    feature_genes = set(expression.columns) - {cell_col}
    dependency = dependency[dependency[gene_col].isin(feature_genes)].copy()

    dependency.to_csv(proc / "dependency_long.csv", index=False)
    expression.to_csv(proc / "expression.csv", index=False)
    mutation.to_csv(proc / "mutation.csv", index=False)
    copy_number.to_csv(proc / "copy_number.csv", index=False)
    gene_edges.to_csv(proc / "gene_edges.csv", index=False)
    gene_pathway_edges.to_csv(proc / "gene_pathway_edges.csv", index=False)

    print("Preprocessing complete.")
    print(f"Dependency rows: {len(dependency):,}")
    print(f"Cell lines: {dependency[cell_col].nunique():,}")
    print(f"Target genes: {dependency[gene_col].nunique():,}")
    print(f"Feature genes: {len(feature_genes):,}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    args = parser.parse_args()
    main(args.config)
