import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .utils import load_config, ensure_dirs

def make_split(df, cfg, split_type):
    cell_col = cfg["columns"]["cell_line_id"]
    gene_col = cfg["columns"]["gene"]
    # Prefer top-level config seed when present.
    # Fallback to split.random_seed for backward compatibility.
    seed = int(cfg.get("seed", cfg["split"].get("random_seed", 42)))
    print(f"Using split seed: {seed}")
    test_size = float(cfg["split"]["test_size"])
    valid_size = float(cfg["split"]["valid_size"])

    df = df.copy()

    if split_type == "random":
        train_valid, test = train_test_split(df, test_size=test_size, random_state=seed)
        train, valid = train_test_split(train_valid, test_size=valid_size/(1-test_size), random_state=seed)
    elif split_type == "zero_shot_gene":
        genes = df[gene_col].unique()
        train_valid_genes, test_genes = train_test_split(genes, test_size=test_size, random_state=seed)
        train_genes, valid_genes = train_test_split(train_valid_genes, test_size=valid_size/(1-test_size), random_state=seed)
        train = df[df[gene_col].isin(train_genes)]
        valid = df[df[gene_col].isin(valid_genes)]
        test = df[df[gene_col].isin(test_genes)]
    elif split_type == "zero_shot_cell":
        cells = df[cell_col].unique()
        train_valid_cells, test_cells = train_test_split(cells, test_size=test_size, random_state=seed)
        train_cells, valid_cells = train_test_split(train_valid_cells, test_size=valid_size/(1-test_size), random_state=seed)
        train = df[df[cell_col].isin(train_cells)]
        valid = df[df[cell_col].isin(valid_cells)]
        test = df[df[cell_col].isin(test_cells)]
    else:
        raise ValueError(f"Unknown split_type: {split_type}")

    return train, valid, test

def main(config, split):
    cfg = load_config(config)
    ensure_dirs(cfg)
    proc = Path(cfg["paths"]["processed_dir"])
    out_dir = proc / f"splits_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dep = pd.read_csv(proc / "dependency_long.csv")
    train, valid, test = make_split(dep, cfg, split)

    train.to_csv(out_dir / "train.csv", index=False)
    valid.to_csv(out_dir / "valid.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    print(f"Split complete: {split}")
    print(f"Train: {len(train):,} Valid: {len(valid):,} Test: {len(test):,}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    args = parser.parse_args()
    main(args.config, args.split)
