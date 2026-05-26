# Data Sources for C-MOPG

Use these sources for the real experiment.

## 1. DepMap / CCLE

Website:
https://depmap.org/portal/data_page/?tab=allData

Download/search for:
- CRISPRGeneEffect.csv
- OmicsExpressionProteinCodingGenesTPMLogp1.csv or OmicsExpressionAllGenesTPMLogp1.csv
- OmicsCNGene.csv
- OmicsSomaticMutations.csv
- Model.csv or sample_info.csv if needed for cell-line metadata

Role:
- Main CRISPR dependency labels
- Baseline expression/mutation/copy-number features

## 2. CCLE Metabolomics

Paper/source:
"The Landscape of Cancer Cell Line Metabolism"

Role:
- Baseline metabolomics context
- Do not treat it as post-knockout metabolite response unless a matched perturbation design is available.

## 3. LINCS / L2S2

Website:
https://l2s2.maayanlab.cloud/about

Role:
- CRISPR knockout transcriptomic perturbation signatures
- Use for transcriptomic response prediction/cascade evaluation.

## 4. STRING

Website:
https://string-db.org/cgi/download?species_text=Homo+sapiens

Download:
- 9606.protein.links.v12.0.txt.gz
- 9606.protein.aliases.v12.0.txt.gz

Role:
- Gene/protein interaction graph edges.

## 5. Reactome

Website:
https://reactome.org/download-data/

Role:
- Gene-pathway edges
- Biological interpretation

## 6. MSigDB / GSEA

Website:
https://www.gsea-msigdb.org/gsea/msigdb

Role:
- Gene set enrichment analysis
- Pathway validation and case studies
