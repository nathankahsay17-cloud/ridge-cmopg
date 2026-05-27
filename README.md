# Ridge-CMOPG

**Ridge-CMOPG** is an AI-based biological reranking framework for zero-shot cancer dependency prioritization.

The project studies when pathway/reaction-aware biological residuals can improve top-k dependency ranking over a strong Ridge anchor, and when they should abstain under release shift.

## Short summary

Cancer dependency screens estimate how strongly a gene affects cancer cell survival. In experimental workflows, researchers often need a ranked list of candidate genes rather than only a global regression score. Ridge-CMOPG therefore focuses on **top-k prioritization** under a **zero-shot gene split**, where test genes are held out from training.

The final system uses:

- **Ridge** as a stable tabular anchor.
- **C-MOPG biological residuals** to rerank dependency scores using graph/pathway/reaction context.
- **Gate/expert ablations** to test whether the biological branch and gating mechanism matter.
- **External DepMap 24Q4 stress testing** to evaluate release-shift behavior.
- **Ridge-CMOPG-Safe-G**, a validation-only abstention rule that applies biological residual correction only when validation evidence is strong enough.

## Main paper claim

Ridge-CMOPG improves top-k dependency prioritization on the primary benchmark, but naive biological residual correction is sensitive to external release shift. A validation-safe variant preserves most internal gains while falling back to Ridge on the external 24Q4 release.

This repository is for **research prioritization only**. It is not a diagnostic, treatment, or clinical decision-making system.

## Model variants

| Variant | Purpose |
|---|---|
| `Ridge` | Stable tabular anchor. |
| `Ridge-CMOPG-G` | Global biological residual correction; strongest mean internal top-k variant. |
| `Ridge-CMOPG-L` | Lineage-adaptive correction; more stability-oriented. |
| `Ridge-CMOPG-Safe-G` | Validation-abstaining global variant; applies correction only when validation NDCG@20 improves by at least 0.005 and validation RMSE does not degrade. |

## Key results

### Primary benchmark

On the primary 20-split zero-shot gene benchmark:

| Model | Precision@20 | NDCG@20 | Precision@50 |
|---|---:|---:|---:|
| Ridge | 0.112925 | 0.526101 | 0.185140 |
| Ridge-CMOPG-G | 0.118608 | 0.530870 | 0.187843 |
| Ridge-CMOPG-L | 0.118283 | 0.530693 | 0.187211 |
| Ridge-CMOPG-Safe-G | Ridge fallback on weak-validation splits; preserves positive aggregate gains |

The internal gains are modest but consistent for top-k prioritization. They should be interpreted as experimental-ranking improvements, not as broad global-prediction superiority.

### External DepMap 24Q4 stress test

Naive Ridge-CMOPG did **not** improve over Ridge on external DepMap 24Q4. This is reported as a release-shift stress test, not a positive external-validation claim.

Ridge-CMOPG-Safe-G abstained on all 20 external 24Q4 splits under the strict validation rule, matching Ridge and avoiding the degradation seen with naive residual correction.

### Safe-G threshold sensitivity

The Safe-G threshold was analyzed with a grid over validation NDCG@20 thresholds. Lower thresholds activated more often but still allowed external 24Q4 residual corrections. The conservative `0.005` threshold preserved positive primary-benchmark gains while producing zero external 24Q4 activation.

## Repository structure

```text
src/cmopg/                 Core pipeline, models, reranking, ablations, and analyses
scripts/                   Reproducibility helper scripts
configs/                   Public example config and seed list
results/                   Small public summary tables only
results/external_24q4/     External 24Q4 summary metrics only
paper/                     Current manuscript PDF and optional source package
tests/                     Smoke tests
docs/                      Notes and reproducibility documentation
```

## Data policy

Raw and processed DepMap/Reactome-derived data are **not included** in this repository.

Not included:

```text
data/raw/
data/processed/
external_validation/*/raw/
external_validation/*/data/processed/
outputs/
_PRIVATE_NOT_FOR_GITHUB/
.venv/
full prediction CSVs
model checkpoints
private local config files
```

Users should download the relevant public datasets separately and place them under the expected local folders.

## Reproducibility overview

A full reproduction requires public DepMap/omics data and graph/prior files. The repository includes code and summary outputs, but not the raw data or generated full prediction files.

Typical workflow:

```bash
python -m src.cmopg.format_real_depmap --help
python -m src.cmopg.preprocess --help
python -m src.cmopg.build_graph --help
python -m src.cmopg.splits --help
python -m src.cmopg.train_ridge_cmopg_reranker --help
```

The paper reports:

- 20-split primary zero-shot-gene results.
- 20-split gate/expert ablations.
- 20-split external DepMap 24Q4 stress test.
- Safe-G threshold sensitivity.
- Lightweight protocol-matched classical baselines.
- Hypothesis-generating case-study summaries.

## Important interpretation

This project should be read as a careful benchmark and reranking study:

- Ridge is the stable anchor.
- Biological residuals can help top-k ranking on the primary benchmark.
- External 24Q4 exposes release-shift sensitivity.
- Safe-G is a conservative validation-only mitigation, not a guarantee of external improvement.
- Case studies are hypothesis-generating examples, not biological or wet-lab validation.

## License

See `LICENSE`.
