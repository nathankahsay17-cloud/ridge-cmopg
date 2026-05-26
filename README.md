# Ridge-CMOPG

**Ridge-CMOPG** is a Ridge-anchored context-gated biological reranking framework for zero-shot cancer dependency prioritization.

The method uses a strong Ridge regression anchor for global dependency prediction and applies a validation-selected C-MOPG biological residual to improve top-k target prioritization.

## Main claim

Ridge remains the strongest global predictor, but Ridge-CMOPG improves top-k dependency target recovery under zero-shot gene splits.

## Key results

Across 20 zero-shot gene splits, Ridge-CMOPG improves over Ridge on top-k prioritization metrics:

- Precision@20 improves from 0.112925 to 0.118283
- Jaccard@20 improves from 0.061245 to 0.064322
- NDCG@20 improves from 0.526101 to 0.530693

The train/validation/test genes are disjoint in all 20 splits.

## Repository contents

- `src/cmopg/`: model, reranking, audit, and control scripts
- `configs/`: example configuration files
- `scripts/`: reproducibility commands
- `paper/`: manuscript files
- `results/`: small summary tables only

## Data

Raw DepMap/Reactome-derived data are not included in this repository. Users must download the relevant public datasets and place them under `data/raw/`.

Large processed files, model outputs, and full prediction CSVs are intentionally excluded from GitHub.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Usage

Run the 20-seed Ridge-CMOPG experiment:

bash scripts/run_ridge_cmopg_20seeds.sh

Run residual controls:

bash scripts/run_residual_controls.sh
Disclaimer

This project is for research prioritization only. It is not a clinical diagnostic or treatment recommendation system.

## Reproducibility workflow

After placing the required raw data under `data/raw/`, run:

```bash
python scripts/make_seed_configs.py
bash scripts/run_ridge_cmopg_20seeds.sh
bash scripts/run_residual_controls.sh

The first command creates the 20 seed-specific configuration files from configs/config.example.yaml and configs/seeds.txt.

The main experiment writes Ridge-CMOPG predictions and JSON summaries to outputs/.

The residual-control script uses the generated prediction files to reproduce the residual-control tables.

The repository includes small summary CSVs under results/, but excludes raw data, processed tensors, and full prediction CSVs because they are large generated artifacts.
