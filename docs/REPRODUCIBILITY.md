# Reproducibility Notes

This repository contains code and public-safe summary results. It does not contain raw data, processed tensors, full prediction CSVs, or private local configuration files.

## Main experimental components

The final paper uses:

1. Primary 20-split zero-shot gene benchmark.
2. Ridge-CMOPG global and lineage variants.
3. Gate/expert ablations.
4. Rescued-hit and gate-behavior analyses.
5. External DepMap 24Q4 release-shift stress test.
6. Ridge-CMOPG-Safe-G threshold sensitivity.
7. Lightweight protocol-matched classical baselines.

## Safe-G rule

The final conservative Safe-G rule applies global C-MOPG only when:

```text
validation NDCG@20 improves by at least 0.005
and validation RMSE does not degrade
```

Otherwise, the method falls back to Ridge.

The threshold sensitivity table is included under:

```text
results/safe_g_threshold_sensitivity_table.csv
```

The strict Safe-G grid summaries are under:

```text
results/strict_safe_grid/
```

## External 24Q4 interpretation

The external 24Q4 experiment is a release-shift stress test. Naive Ridge-CMOPG does not beat Ridge on this release. The Safe-G variant abstains under the strict rule and therefore matches Ridge externally rather than causing harm.

This should not be interpreted as a positive external validation of naive C-MOPG.
