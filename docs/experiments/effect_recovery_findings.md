# IG-DYNOTEARS causal-effect-ranking findings

This note summarizes the first large mixed-family causal-effect-ranking rerun:

```text
results/mixed_family_effect_recovery_large30
results/mixed_family_effect_recovery_large30_diagnostics
```

The run used 30-node graphs, 50 graph instances per regime, 1000 time points, max lag 2, and four
regimes:

```text
S1_unequal_scale_gaussian
S3_distributional_effect_equalized
S4_coefficient_equalized
S6_anti_coefficient_effect
```

## Main interpretation

The experiment should be read as two related but different benchmarks under the broader task:

```text
Dynamic Causal Discovery with Causal Effect Ranking
X_{1:T}, L -> (G_hat, s_hat)
```

The graph-recovery benchmark asks whether a method recovers the binary edge set `G*`. On this
metric, raw DYNOTEARS-style scores remain very strong:

```text
method                                      mean AUPRC  mean AUROC
ig_dynotears_raw_score                       0.851384    0.956482
dynotears_raw_score                          0.851375    0.956484
dynotears_vanilla                            0.851375    0.956484
ig_dynotears_fisher_score                    0.850922    0.955810
ig_dynotears_fisher_score_original_scale     0.753194    0.951531
```

The causal-effect-ranking benchmark asks whether a method ranks true causal edges by

```text
theta^*_{i -> j} = max_l theta^*_{i,l,j}
```

where `theta^*` is the Variant C distributional effect approximated by Fisher/KL geometry. On this
metric, Fisher scoring carries a distinct signal:

```text
method                                      true-edge oracle Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale                  0.752032              0.720657
ig_dynotears_fisher_score_no_standardize                  0.719549              0.765424
ig_dynotears_fisher_score                                 0.635948              0.721837
dynotears_raw_score                                       0.626248              0.708381
```

This supports a narrower claim: IG-DYNOTEARS is not uniformly better for binary graph recovery,
but Fisher/KL scoring improves ranking of distributional effect sizes among true edges. Existing
CSVs retain `strong_effect_auprc`; paper-facing text should display it as
`EffectWeightedAUPRC / strong-effect AUPRC`.

## Regime-level causal effect ranking

Original-scale Fisher scoring is strongest when raw coefficients have been deliberately decoupled
from the oracle effect estimand.

```text
regime                            best true-edge oracle Spearman
S1_unequal_scale_gaussian          0.970714  ig_dynotears_fisher_score_original_scale
S3_distributional_effect_equalized 0.368854  ig_dynotears_fisher_score_original_scale
S4_coefficient_equalized           0.915092  ig_dynotears_fisher_score_original_scale
S6_anti_coefficient_effect         0.753468  ig_dynotears_fisher_score_original_scale
```

The largest gap appears in `S6_anti_coefficient_effect`, where the generator is designed so raw
coefficient magnitude is a weak proxy for `theta^*_{i -> j}`:

```text
method                                      true-edge oracle Spearman
ig_dynotears_fisher_score_original_scale                  0.753468
ig_dynotears_fisher_score_no_standardize                  0.637237
ig_dynotears_fisher_score                                 0.515230
dynotears_raw_score                                       0.509660
```

## Alias and monotone-transform checks

The diagnostic run confirmed these score identities:

```text
dynotears_vanilla      == dynotears_raw_score
conditional_var_granger == kl_gain_post_selection by rank
```

These rows should be interpreted as naming or monotone-transform controls rather than independent
methods. The method `ig_dynotears_raw_score` is now available as a cleaner ablation: Fisher-weighted
IG-DYNOTEARS fit with raw coefficient scoring.

## Recommended paper framing

Use CausalDynamics and TimeGraph as robustness benchmarks, but use the mixed-family synthetic
benchmark as the novelty evidence.

The defensible claim is:

```text
We study dynamic causal discovery with causal effect ranking. IG-DYNOTEARS instantiates the
effect-ranking score as a Fisher/KL local distributional effect. In regimes where raw coefficients
are weak proxies for theta^*_{i -> j}, Fisher-based scores improve true-edge effect ranking, even
when raw coefficient scores remain competitive for binary graph recovery.
```

Do not claim that Gaussian v0 solves mixed-family causal discovery end to end. The remaining method
gap is a true exponential-family likelihood/NLL optimizer for Bernoulli and Poisson targets.

## Next implementation step

If the goal is to strengthen the method rather than only the benchmark, implement
`ig_dynotears_family_aware_v0` as a separate estimator or baseline:

```text
Gaussian targets:  squared-error Gaussian NLL
Bernoulli targets: logistic NLL
Poisson targets:   clipped log-rate Poisson NLL
```

Keep the current Gaussian v0 as a baseline. The family-aware method should then be evaluated first
on `S3`, `S4`, and `S6`, using the effect-recovery metrics in addition to support AUPRC.
