from pathlib import Path
import argparse
import gzip
import pandas as pd

def read_table_auto(path):
    path = Path(path)
    if path.suffix == ".gz":
        return pd.read_csv(path, sep=None, engine="python", compression="gzip")
    return pd.read_csv(path, sep=None, engine="python")

def get_expression_genes(expression_file):
    expr = pd.read_csv(expression_file, nrows=1)
    genes = [c for c in expr.columns if c != "DepMap_ID"]
    return set(genes)

def build_string_edges(string_links, string_info, expression_genes, out_file, min_score=700):
    print("Loading STRING protein info...")
    info = pd.read_csv(string_info, sep="\t", compression="gzip" if str(string_info).endswith(".gz") else None)

    # STRING info usually has columns: #string_protein_id, preferred_name, protein_size, annotation
    protein_col = "#string_protein_id" if "#string_protein_id" in info.columns else "string_protein_id"
    if protein_col not in info.columns or "preferred_name" not in info.columns:
        raise ValueError(f"STRING info columns not recognized: {info.columns.tolist()[:10]}")

    protein_to_gene = dict(zip(info[protein_col], info["preferred_name"]))

    print("Loading STRING links...")
    links = pd.read_csv(string_links, sep=" ", compression="gzip" if str(string_links).endswith(".gz") else None)

    needed = {"protein1", "protein2", "combined_score"}
    if not needed.issubset(links.columns):
        raise ValueError(f"STRING links columns not recognized: {links.columns.tolist()[:10]}")

    links = links[links["combined_score"] >= min_score].copy()
    links["gene_a"] = links["protein1"].map(protein_to_gene)
    links["gene_b"] = links["protein2"].map(protein_to_gene)

    edges = links[["gene_a", "gene_b", "combined_score"]].dropna()
    edges = edges.rename(columns={"combined_score": "score"})

    # Keep only genes present in the expression/dependency feature space.
    edges = edges[
        edges["gene_a"].isin(expression_genes) &
        edges["gene_b"].isin(expression_genes) &
        (edges["gene_a"] != edges["gene_b"])
    ].drop_duplicates()

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(out_file, index=False)

    print(f"Wrote {out_file}")
    print(f"Gene-gene edges: {len(edges):,}")

def parse_gmt_to_gene_pathway(gmt_file, expression_genes, out_file):
    rows = []
    with open(gmt_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pathway = parts[0]
            genes = parts[2:]
            for g in genes:
                if g in expression_genes:
                    rows.append({"gene": g, "pathway": pathway})

    df = pd.DataFrame(rows).drop_duplicates()
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    print(f"Wrote {out_file}")
    print(f"Gene-pathway edges: {len(df):,}")
    print(f"Pathways: {df['pathway'].nunique() if len(df) else 0:,}")

def make_minimal_fallback(expression_genes, out_dir):
    """
    This is only for debugging the pipeline.
    It creates tiny placeholder graph files so preprocessing can run.
    Do not use this fallback for final scientific experiments.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    genes = sorted(list(expression_genes))
    edge_rows = []
    for i in range(min(len(genes) - 1, 5000)):
        edge_rows.append({"gene_a": genes[i], "gene_b": genes[i + 1], "score": 1.0})

    gp_rows = []
    for i, g in enumerate(genes[:5000]):
        gp_rows.append({"gene": g, "pathway": f"DEBUG_PATHWAY_{i % 50}"})

    pd.DataFrame(edge_rows).to_csv(out_dir / "gene_edges.csv", index=False)
    pd.DataFrame(gp_rows).to_csv(out_dir / "gene_pathway_edges.csv", index=False)

    print("Wrote DEBUG fallback graph files.")
    print("Do not use these fallback edges for final paper results.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expression", default="data/raw/standardized/expression_wide_standardized.csv")
    parser.add_argument("--out_dir", default="data/raw/standardized")
    parser.add_argument("--string_links", default=None)
    parser.add_argument("--string_info", default=None)
    parser.add_argument("--gmt", default=None)
    parser.add_argument("--min_score", type=int, default=700)
    parser.add_argument("--fallback_debug", action="store_true")
    args = parser.parse_args()

    expression_genes = get_expression_genes(args.expression)
    print(f"Expression genes found: {len(expression_genes):,}")

    out_dir = Path(args.out_dir)

    if args.fallback_debug:
        make_minimal_fallback(expression_genes, out_dir)
        return

    if args.string_links and args.string_info:
        build_string_edges(
            string_links=args.string_links,
            string_info=args.string_info,
            expression_genes=expression_genes,
            out_file=out_dir / "gene_edges.csv",
            min_score=args.min_score,
        )
    else:
        print("Skipping STRING gene-gene edges because --string_links/--string_info were not provided.")

    if args.gmt:
        parse_gmt_to_gene_pathway(
            gmt_file=args.gmt,
            expression_genes=expression_genes,
            out_file=out_dir / "gene_pathway_edges.csv",
        )
    else:
        print("Skipping GMT gene-pathway edges because --gmt was not provided.")

if __name__ == "__main__":
    main()
