import pandas as pd
from scipy.stats import hypergeom

def load_gmt(path):
    gene_sets = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0]
                genes = set(parts[2:])
                gene_sets[name] = genes
    return gene_sets

def overrepresentation_analysis(query_genes, gene_sets, background_genes):
    query = set(query_genes) & set(background_genes)
    bg = set(background_genes)
    M = len(bg)
    N = len(query)

    rows = []
    for name, genes in gene_sets.items():
        gs = set(genes) & bg
        n = len(gs)
        k = len(query & gs)
        if k == 0:
            continue
        # survival function: P[X >= k]
        p = hypergeom.sf(k - 1, M, n, N)
        rows.append({"term": name, "overlap": k, "set_size": n, "query_size": N, "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value")
    return out
