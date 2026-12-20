# Mixed-family benchmark protocol

## Goal

Use this benchmark as the primary evidence for **Dynamic Causal Discovery with Causal Effect
Ranking**:

```text
X_{1:T}, L -> (\hat G, \hat s)
\hat G approximates G^*
\hat s_{i -> j} ranks theta^*_{i -> j}
```

For IG-DYNOTEARS, the chosen effect estimand is Variant C: distributional effect in the target
conditional transition law. The local Fisher/KL approximation defines the benchmark oracle.

This protocol is not meant to claim first information-geometric causal discovery, first dynamic
NOTEARS, or solved hidden confounding.

## Data-generating process

Generate dynamic Bayesian networks with lagged edges:

```text
family[j] ∈ {gaussian, bernoulli, poisson}
η_j(t) = b_j + Σ_i,τ A[i,j,τ] x_i(t-τ)
```

For the distributional-effect regimes the generator may additionally apply a known per-source
scale inside the transition law:

```text
η_j(t) = b_j + Σ_i,τ A[i,j,τ] source_scale[i] tanh(x_i(t-τ))
```

The scale is not a causal node; it is generator metadata used to make raw coefficient magnitude and
local Fisher/KL effect disagree.

Sampling:

```text
gaussian:  x_j(t) ~ Normal(η_j(t), σ_j²)
bernoulli: x_j(t) ~ Bernoulli(sigmoid(η_j(t)))
poisson:   x_j(t) ~ Poisson(exp(clip(η_j(t))))
```

The generator must expose the true summary graph, lagged graph, raw coefficients, families, and an
oracle Fisher/KL edge-effect table. The target ranking object is:

```text
theta^*_{i,l,j} = distributional causal effect of the lagged edge
theta^*_{i -> j} = max_l theta^*_{i,l,j}
```

## Regimes

```text
S0_gaussian_sanity
S1_unequal_scale_gaussian
S2_mixed_family
S3_distributional_effect_equalized
S4_coefficient_equalized
S5_context_shift
S6_anti_coefficient_effect
```

Use `S0` only as a sanity check. `S1` and `S2` remain robustness regimes. The paper-style novelty
evidence should focus on:

```text
S3_distributional_effect_equalized
S4_coefficient_equalized
S6_anti_coefficient_effect
```

These regimes are designed to test whether a method learns effect scores that rank
`theta^*_{i -> j}` rather than only sparse coefficient graphs. `S6` is the strongest stress test:
raw coefficient magnitude is deliberately made a weak or inverted proxy for oracle Fisher/KL effect.

## Scores and methods

Required IG-DYNOTEARS ablations:

```text
ig_dynotears_fisher_score
ig_dynotears_raw_score
ig_dynotears_fisher_score_original_scale
dynotears_raw_score
ig_dynotears_fisher_penalty_off
kl_gain_post_selection
```

Useful secondary baselines:

```text
conditional_var_granger
pcmci
pcmci_plus
transfer_entropy
```

Future v1 baseline groups:

```text
DYNOTEARS raw coefficient
Conditional VAR-Granger with DeltaNLL ranking
PCMCI / PCMCI+ as binary graph baselines, with MCI or -log p only as weak ranking statistics
PCMCI+ + CausalEffects as a graph-first effect baseline
Transfer Entropy / conditional TE as an information-flow baseline
Family-aware GLM-DBN with coefficient, DeltaNLL, and Fisher/KL scores
IG-DYNOTEARS original-scale Fisher
```

Future nonlinear v2 baselines:

```text
Neural Granger cMLP/cLSTM with group sparsity or ablation NLL scores
NAVAR with learned additive-function norm or ablation score
```

Later robustness/extensions:

```text
TCDF
VARLiNGAM / SVAR-LiNGAM
TiMINo
LPCMCI for hidden-confounding stress tests
```

## Metrics

Graph recovery metrics:

```text
AUPRC
AUROC
```

Effect-ranking metrics:

```text
Spearman(\hat s_{i -> j}, theta^*_{i -> j}) on true edges
EffectWeightedAUPRC
```

Existing result CSVs keep `oracle_spearman_true_edges` for Spearman and `strong_effect_auprc` as a
backward-compatible name for the bridge metric. New reports should display `strong_effect_auprc` as
`EffectWeightedAUPRC / strong-effect AUPRC`.

The benchmark must keep two leaderboards separate:

```text
graph recovery: binary G^* labels
effect ranking: theta^*_{i -> j}
```

The true-edge effect-ranking metrics are the primary novelty diagnostics. All-edge correlation is
retained only for backward compatibility because sparse non-edge zeros can dominate it.

Generator sanity diagnostics:

```text
abscoef_oracle_spearman_summary
abscoef_oracle_spearman_lagged
rank_inversion_rate
coefficient_cv_true_edges
oracle_effect_cv_true_edges
```

A regime is strong novelty evidence only when raw coefficient magnitude is not already an oracle
effect proxy, for example `abscoef_oracle_spearman_summary <= 0.35` or a high rank inversion rate.

All graph metrics exclude self-loops.

## Command

```bash
source .venv/bin/activate
python -m ig_dynotears.experiments.run_mixed_family \
  --out results/mixed_family_novelty \
  --regimes S0_gaussian_sanity S1_unequal_scale_gaussian S2_mixed_family S3_distributional_effect_equalized S4_coefficient_equalized S5_context_shift S6_anti_coefficient_effect \
  --methods ig_dynotears_fisher_score ig_dynotears_raw_score ig_dynotears_fisher_score_original_scale dynotears_raw_score ig_dynotears_fisher_penalty_off kl_gain_post_selection conditional_var_granger pcmci pcmci_plus transfer_entropy \
  --n-graphs 50 \
  --n-points 1000 \
  --n-vars 8 \
  --max-lag 2 \
  --lambda-l1 0.01
```

Outputs:

```text
aggregate_metrics.csv
method_summary.csv
edge_scores.csv
oracle_edge_effects.csv
score_vs_oracle_kl.csv
leaderboard.csv
effect_recovery_summary.csv
effect_recovery_leaderboard.csv
skipped.yaml
config.yaml
```

## Interpretation

The experiment supports the novelty claim only if Fisher/KL scores or KL-gain post-selection improve
edge ranking stability and/or oracle-effect correlation over raw coefficient scores in regimes where
`abs(coefficient)` is not already a strong oracle Fisher/KL proxy. If raw coefficient/oracle
Spearman is near 1, that regime is too easy for DYNOTEARS-style coefficient scoring and should be
treated as sanity or robustness evidence, not as the central novelty proof.

CausalDynamics and TimeGraph remain robustness benchmarks. They should not be the sole evidence for
the method's novelty.

The first 30-node causal-effect-ranking rerun is summarized in `effect_recovery_findings.md`. Its
main lesson is that raw coefficient scores remain competitive for binary graph recovery, while
original-scale Fisher scoring improves true-edge ranking of `theta^*_{i -> j}` in the
effect-disentangled regimes.
