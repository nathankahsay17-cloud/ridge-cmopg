from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

n_cell = 40
n_gene = 120
n_pathway = 15

cell_lines = [f"ACH-{i:06d}" for i in range(n_cell)]
genes = [f"GENE{i}" for i in range(n_gene)]
pathways = [f"PATHWAY_{i}" for i in range(n_pathway)]

# Expression matrix: rows are cell lines, columns are genes.
expr = pd.DataFrame(
    rng.normal(size=(n_cell, n_gene)),
    index=cell_lines,
    columns=genes,
)
expr.index.name = "DepMap_ID"
expr.reset_index().to_csv(RAW / "synthetic_expression.csv", index=False)

# Mutation matrix: binary.
mut = pd.DataFrame(
    rng.binomial(1, 0.08, size=(n_cell, n_gene)),
    index=cell_lines,
    columns=genes,
)
mut.index.name = "DepMap_ID"
mut.reset_index().to_csv(RAW / "synthetic_mutation.csv", index=False)

# Copy number matrix.
cn = pd.DataFrame(
    rng.normal(loc=0, scale=0.3, size=(n_cell, n_gene)),
    index=cell_lines,
    columns=genes,
)
cn.index.name = "DepMap_ID"
cn.reset_index().to_csv(RAW / "synthetic_copy_number.csv", index=False)

# Synthetic dependency labels.
# Make dependency depend on baseline expression + mutation + gene latent effect.
gene_effect = rng.normal(size=n_gene)
cell_effect = rng.normal(size=n_cell)

rows = []
for ci, c in enumerate(cell_lines):
    for gi, g in enumerate(genes):
        score = (
            -0.4 * expr.loc[c, g]
            -0.6 * mut.loc[c, g]
            + 0.2 * cn.loc[c, g]
            + 0.5 * gene_effect[gi]
            + 0.2 * cell_effect[ci]
            + rng.normal(scale=0.1)
        )
        rows.append({"DepMap_ID": c, "gene": g, "dependency_score": score})
pd.DataFrame(rows).to_csv(RAW / "synthetic_dependency.csv", index=False)

# Gene-gene edges.
edge_rows = []
for _ in range(700):
    a, b = rng.choice(genes, size=2, replace=False)
    edge_rows.append({"gene_a": a, "gene_b": b, "score": float(rng.uniform(0.5, 1.0))})
pd.DataFrame(edge_rows).drop_duplicates().to_csv(RAW / "synthetic_string_edges.csv", index=False)

# Gene-pathway membership.
gp_rows = []
for g in genes:
    for p in rng.choice(pathways, size=rng.integers(1, 4), replace=False):
        gp_rows.append({"gene": g, "pathway": p})
pd.DataFrame(gp_rows).to_csv(RAW / "synthetic_gene_pathway_edges.csv", index=False)

print("Synthetic data written to data/raw/")
