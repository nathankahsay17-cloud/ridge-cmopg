#!/usr/bin/env bash
set -e

python -m src.cmopg.residual_control_test \
  --seeds 11,22,33,44,55,66,77,88,99,101,111,123,202,303,404,505,606,707,808,909 \
  --split zero_shot_gene \
  --missing_mode no_graph_stats \
  --lambda_metric 'ndcg@20' \
  --lambda_column lineage_lambda_used \
  --ks 10,20,50
