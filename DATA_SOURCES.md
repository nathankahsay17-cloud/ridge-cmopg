# Data Sources and Data Policy

This repository does not include raw or processed biomedical datasets.

The experiments were designed around public DepMap-style cancer dependency data, cell-line metadata, omics features, and biological graph/pathway/reaction priors.

## Required data categories

A full reproduction requires:

- CRISPR gene-effect/dependency matrix
- model/cell-line metadata
- expression features
- copy-number features
- mutation features
- gene-gene or protein interaction edges
- gene-pathway / Reactome-style context files

## External release-shift analysis

The paper includes a DepMap 24Q4 external release-shift stress test. The public repository includes only summary metrics, not the raw DepMap 24Q4 files or processed tensors.

## Files intentionally excluded

The following are intentionally excluded from GitHub:

```text
data/raw/
data/processed/
external_validation/*/raw/
external_validation/*/data/processed/
outputs/
_PRIVATE_NOT_FOR_GITHUB/
.venv/
*.pt
*.pkl
full prediction CSVs
private local config files
```

This prevents accidental publication of large generated artifacts, local paths, private environment files, and raw/processed biomedical data.
