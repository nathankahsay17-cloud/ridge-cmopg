import argparse
from pathlib import Path
import pandas as pd

def detect_id_column(df):
    # DepMap often stores the model/cell-line ID as an index column named "Unnamed: 0"
    for c in ["DepMap_ID", "ModelID", "ModelID_Profile", "model_id", "ID", "Unnamed: 0", "Unnamed: 0.1"]:
        if c in df.columns:
            return c
    raise ValueError(f"Could not detect cell-line/model ID column. Columns: {list(df.columns)[:20]}")

def mutation_long_to_wide(mutations, cell_col="DepMap_ID", gene_col_candidates=("HugoSymbol", "Hugo_Symbol", "Gene", "gene")):
    gene_col = None
    for c in gene_col_candidates:
        if c in mutations.columns:
            gene_col = c
            break
    if gene_col is None:
        raise ValueError(f"Could not detect mutation gene column. Columns: {list(mutations.columns)[:30]}")

    # One row per mutated cell-line/gene pair.
    m = mutations[[cell_col, gene_col]].dropna().drop_duplicates()
    m["mutated"] = 1
    wide = m.pivot_table(index=cell_col, columns=gene_col, values="mutated", fill_value=0, aggfunc="max")
    wide.index.name = "DepMap_ID"
    return wide.reset_index()

def crispr_wide_to_long(crispr, cell_col="DepMap_ID"):
    # DepMap CRISPRGeneEffect is usually wide: rows=cell lines, cols=genes like "A1BG (1)".
    id_col = cell_col if cell_col in crispr.columns else detect_id_column(crispr)
    value_cols = [c for c in crispr.columns if c != id_col]
    long = crispr.melt(id_vars=id_col, value_vars=value_cols, var_name="gene_raw", value_name="dependency_score")
    # Convert "TP53 (7157)" -> "TP53"
    long["gene"] = long["gene_raw"].str.replace(r"\s+\(\d+\)$", "", regex=True)
    long = long.rename(columns={id_col: "DepMap_ID"})
    return long[["DepMap_ID", "gene", "dependency_score"]].dropna()

def omics_wide_standardize(df):
    id_col = detect_id_column(df)
    out = df.rename(columns={id_col: "DepMap_ID"}).copy()
    # Convert "TP53 (7157)" style columns to "TP53".
    rename = {}
    for c in out.columns:
        if c != "DepMap_ID":
            rename[c] = str(c).replace("\n", " ")
    out = out.rename(columns=rename)
    out.columns = [c if c == "DepMap_ID" else pd.Series([c]).str.replace(r"\s+\(\d+\)$", "", regex=True).iloc[0] for c in out.columns]
    # Collapse duplicated gene columns by mean.
    return out.groupby(level=0, axis=1).mean(numeric_only=True).reset_index() if out.columns.duplicated().any() else out

def main(args):
    raw = Path(args.raw_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.crispr:
        crispr = pd.read_csv(raw / args.crispr)
        dep = crispr_wide_to_long(crispr)
        dep.to_csv(out / "CRISPRGeneEffect_long_standardized.csv", index=False)
        print("Wrote CRISPRGeneEffect_long_standardized.csv", dep.shape)

    if args.expression:
        expr = pd.read_csv(raw / args.expression)
        expr = omics_wide_standardize(expr)
        expr.to_csv(out / "expression_wide_standardized.csv", index=False)
        print("Wrote expression_wide_standardized.csv", expr.shape)

    if args.copy_number:
        cn = pd.read_csv(raw / args.copy_number)
        cn = omics_wide_standardize(cn)
        cn.to_csv(out / "copy_number_wide_standardized.csv", index=False)
        print("Wrote copy_number_wide_standardized.csv", cn.shape)

    if args.mutation:
        mut = pd.read_csv(raw / args.mutation, low_memory=False)
        id_col = detect_id_column(mut)
        mut = mut.rename(columns={id_col: "DepMap_ID"})
        mut_wide = mutation_long_to_wide(mut, cell_col="DepMap_ID")
        mut_wide.to_csv(out / "mutation_wide_standardized.csv", index=False)
        print("Wrote mutation_wide_standardized.csv", mut_wide.shape)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--output_dir", default="data/raw/standardized")
    parser.add_argument("--crispr", default=None)
    parser.add_argument("--expression", default=None)
    parser.add_argument("--copy_number", default=None)
    parser.add_argument("--mutation", default=None)
    args = parser.parse_args()
    main(args)
