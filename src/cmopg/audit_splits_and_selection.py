import argparse
import json
from pathlib import Path
import pandas as pd


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def audit_one_seed(seed, split, missing_mode, lambda_metric):
    split_dir = Path(f"data/processed/splits_{split}")

    train_p = split_dir / "train.csv"
    valid_p = split_dir / "valid.csv"
    test_p = split_dir / "test.csv"

    if not train_p.exists() or not valid_p.exists() or not test_p.exists():
        return {
            "seed": seed,
            "status": "missing_split_files",
            "train_exists": train_p.exists(),
            "valid_exists": valid_p.exists(),
            "test_exists": test_p.exists(),
        }

    train = pd.read_csv(train_p)
    valid = pd.read_csv(valid_p)
    test = pd.read_csv(test_p)

    gene_col = find_col(train, ["gene", "gene_name", "gene_id", "gene_idx"])
    cell_col = find_col(train, ["DepMap_ID", "cell_name", "cell", "cell_idx"])

    if gene_col is None:
        raise RuntimeError(f"Could not find gene column in {train_p}. Columns: {train.columns.tolist()}")

    train_genes = set(train[gene_col].astype(str))
    valid_genes = set(valid[gene_col].astype(str))
    test_genes = set(test[gene_col].astype(str))

    train_valid_overlap = train_genes & valid_genes
    train_test_overlap = train_genes & test_genes
    valid_test_overlap = valid_genes & test_genes

    out_json = Path(
        f"outputs/ridge_cmopg_reranker_seed{seed}_{split}_{missing_mode}_{lambda_metric}.json"
    )

    lambda_status = "missing_result_json"
    ridge_alpha_ok = None
    lambda_ok = None
    global_lambda = None
    ridge_alpha = None
    selected_lineages = None

    if out_json.exists():
        r = json.loads(out_json.read_text())

        global_lambda = r.get("global_lambda")
        ridge_alpha = r.get("ridge_best_alpha")
        selected_lineages = r.get("selected_lineage_count")

        # These fields exist only because the script stores validation-selected tables.
        lambda_table = r.get("global_lambda_table", [])
        ridge_table = r.get("ridge_alpha_table", [])

        lambda_ok = bool(lambda_table) and all("score" in row for row in lambda_table)
        ridge_alpha_ok = bool(ridge_table) and all("score" in row for row in ridge_table)

        lambda_status = "ok" if lambda_ok and ridge_alpha_ok else "selection_tables_incomplete"

    return {
        "seed": seed,
        "status": "ok",
        "n_train_rows": len(train),
        "n_valid_rows": len(valid),
        "n_test_rows": len(test),
        "n_train_genes": len(train_genes),
        "n_valid_genes": len(valid_genes),
        "n_test_genes": len(test_genes),
        "train_valid_gene_overlap": len(train_valid_overlap),
        "train_test_gene_overlap": len(train_test_overlap),
        "valid_test_gene_overlap": len(valid_test_overlap),
        "gene_disjoint_ok": (
            len(train_valid_overlap) == 0
            and len(train_test_overlap) == 0
            and len(valid_test_overlap) == 0
        ),
        "cell_col": cell_col,
        "gene_col": gene_col,
        "selection_json_status": lambda_status,
        "ridge_alpha_table_present": ridge_alpha_ok,
        "lambda_table_present": lambda_ok,
        "ridge_alpha": ridge_alpha,
        "global_lambda": global_lambda,
        "selected_lineage_count": selected_lineages,
    }


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]

    rows = []

    for seed in seeds:
        print("=" * 100)
        print(f"AUDITING SEED {seed}")
        print("=" * 100)

        # Regenerate split for this seed so audit checks the correct split files.
        # This script only audits. It assumes user already ran:
        # python -m src.cmopg.splits --config config.seedX.yaml --split zero_shot_gene
        row = audit_one_seed(
            seed=seed,
            split=args.split,
            missing_mode=args.missing_mode,
            lambda_metric=args.lambda_metric,
        )

        rows.append(row)
        print(row)

    out = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    out.to_csv("outputs/leakage_split_selection_audit.csv", index=False)

    print("\nAUDIT SUMMARY")
    print("-" * 100)
    print(out.to_string(index=False))

    print("\nPASS COUNTS")
    print("-" * 100)
    if "gene_disjoint_ok" in out.columns:
        print("gene_disjoint_ok:", int(out["gene_disjoint_ok"].sum()), "/", len(out))
    if "lambda_table_present" in out.columns:
        print("lambda_table_present:", int(out["lambda_table_present"].fillna(False).sum()), "/", len(out))
    if "ridge_alpha_table_present" in out.columns:
        print("ridge_alpha_table_present:", int(out["ridge_alpha_table_present"].fillna(False).sum()), "/", len(out))

    print("\nSaved:")
    print(" - outputs/leakage_split_selection_audit.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--lambda_metric", default="ndcg@20")
    args = parser.parse_args()
    main(args)
