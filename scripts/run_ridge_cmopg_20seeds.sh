#!/usr/bin/env bash
set -e

SEEDS="11 22 33 44 55 66 77 88 99 101 111 123 202 303 404 505 606 707 808 909"

for SEED in $SEEDS
do
  echo "======================================================"
  echo "RUNNING RIDGE-CMOPG RERANKER — SEED ${SEED}"
  echo "======================================================"

  rm -rf data/processed/splits_zero_shot_gene

  python -m src.cmopg.splits \
    --config config.seed${SEED}.yaml \
    --split zero_shot_gene

  python -m src.cmopg.train_ridge_cmopg_reranker \
    --config config.seed${SEED}.yaml \
    --seed ${SEED} \
    --split zero_shot_gene \
    --missing_mode no_graph_stats \
    --metadata data/raw/Model.csv \
    --meta_cell_col ModelID \
    --lineage_col OncotreeLineage \
    --ridge_max_train 300000 \
    --ridge_alphas 0.01,0.1,1,10,100,1000 \
    --ridge_select_metric spearman \
    --tab_epochs 50 \
    --residual_epochs 30 \
    --gated_select_metric spearman \
    --pareto_epsilon 0.00025 \
    --ks 10,20,50 \
    --lambdas 0,0.05,0.1,0.2,0.3,0.4,0.5,0.75,1.0 \
    --lambda_select_metric ndcg@20 \
    --default_lineage_lambda 0.0 \
    --min_lineage_cells 10 \
    --min_lineage_pairs 5000 \
    --max_reaction_genes 80 \
    --max_reaction_pathways 25 \
    --max_pathway_genes 250 \
    --max_pathway_reactions 100
done
