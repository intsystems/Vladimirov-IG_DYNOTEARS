# IG-DYNOTEARS main experiment report

Paper-facing note: this file is the detailed source-of-truth report. The compact article narrative
now lives in:

```text
docs/paper/ig_dynotears_experiment.tex
docs/paper/experiment_section.md
docs/paper/figure_manifest.md
```

Use those files for the main paper flow. Use this report for full benchmark details, aliases,
negative results and future-method context.

## 1. Claim

The current defensible framing is:

```text
Dynamic Causal Discovery with Causal Effect Ranking
```

The output is:

```text
X_{1:T}, L -> (\hat G, \hat s)
```

where `\hat G` is evaluated as a dynamic graph recovery output and `\hat s_{i -> j}` is evaluated
as a causal effect ranking score. The target effect is:

```text
theta^*_{i -> j} = max_l theta^*_{i,l,j}
```

For IG-DYNOTEARS, `theta^*` is instantiated as Variant C, a distributional effect in the target
conditional transition law, approximated by local Fisher/KL geometry.

## 2. Why graph recovery is insufficient

Binary graph recovery treats all nonzero edges as equal. The mixed-family benchmark was designed
to break that simplification: raw coefficients, noise scale, target family, source scale and local
Fisher curvature can disagree. In that setting, two methods can have similar support AUPRC while
ordering the true causal edges very differently by `theta^*_{i -> j}`.

For this reason the experiment uses two leaderboards:

```text
graph recovery:  AUPRC, AUROC
effect ranking:  Spearman(\hat s_{i -> j}, theta^*_{i -> j}) on true edges
bridge metric:   EffectWeightedAUPRC
```

The existing CSV column `strong_effect_auprc` is retained for compatibility and should be displayed
as `EffectWeightedAUPRC / strong-effect AUPRC` in new paper-facing tables.

## 3. Mixed-family generator and regimes

The controlled synthetic DBN generator uses Gaussian, Bernoulli and Poisson conditional targets.
The strongest novelty regimes are:

```text
S3_distributional_effect_equalized
S4_coefficient_equalized
S6_anti_coefficient_effect
```

The 30-node rerun also includes `S1_unequal_scale_gaussian` as a scale sanity check. `S6` is the
main stress test because raw coefficient magnitude is deliberately made a weak proxy for oracle
Fisher/KL effect.

## 4. Metrics

Primary graph metrics:

```text
AUPRC, AUROC against binary summary graph labels
```

Primary effect-ranking metric:

```text
Spearman(\hat s_{i -> j}, theta^*_{i -> j}) on true edges
```

This is the Spearman rank correlation between predicted scores and oracle Fisher/KL effects,
restricted to true off-diagonal causal edges. The all-edge oracle correlation is kept only for
backward compatibility because sparse non-edge zeros can dominate it.

## 5. Large30 results

The main run is:

```text
results/mixed_family_effect_recovery_large30
results/mixed_family_effect_recovery_large30_diagnostics
results/mixed_family_effect_recovery_large30_stats
results/mixed_family_effect_recovery_large30_figures
```

It used 30-node graphs, 50 graph instances per regime, 1000 time points and max lag 2.

Graph recovery remains strongest for raw coefficient methods:

```text
method                                      mean AUPRC  mean AUROC
ig_dynotears_raw_score                       0.851384    0.956482
dynotears_raw_score                          0.851375    0.956484
dynotears_vanilla                            0.851375    0.956484
ig_dynotears_fisher_score                    0.850922    0.955810
```

Causal effect ranking favors Fisher scoring:

```text
method                                      true-edge oracle Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale                  0.752032              0.720657
ig_dynotears_fisher_score_no_standardize                  0.719549              0.765424
ig_dynotears_fisher_score                                 0.635948              0.721837
dynotears_raw_score                                       0.626248              0.708381
```

Regime-level primary deltas for original-scale Fisher versus raw DYNOTEARS:

```text
regime                             delta true-edge oracle Spearman  95% bootstrap CI
S1_unequal_scale_gaussian                         0.019586          [0.014558, 0.025433]
S3_distributional_effect_equalized                0.212245          [0.185058, 0.239475]
S4_coefficient_equalized                          0.027497          [0.022201, 0.032944]
S6_anti_coefficient_effect                        0.243809          [0.219307, 0.269097]
```

## 6. Paired statistical tests

The primary paired comparison is:

```text
ig_dynotears_fisher_score_original_scale - dynotears_raw_score
metric: oracle_spearman_true_edges
```

Overall paired result:

```text
n_pairs       200
mean_delta    0.125784
median_delta  0.067186
95% CI        [0.109232, 0.142200]
win_rate      0.975
sign-test p   approximately 0
```

This supports the effect-ranking claim. The same comparison is negative for binary graph
AUPRC:

```text
mean_delta AUPRC = -0.098181
95% CI           = [-0.122037, -0.074450]
```

That contrast is the point of the experiment: graph recovery and causal effect ranking are not the
same task.

## 7. Alias and monotone-transform checks

The diagnostics confirm:

```text
dynotears_vanilla       == dynotears_raw_score
conditional_var_granger == kl_gain_post_selection by rank
```

These should be treated as naming or monotone-transform controls, not independent evidence. The
method `ig_dynotears_raw_score` is the clean ablation for Fisher-weighted fitting with raw
coefficient scoring.

## 8. Future benchmark model set

The next experiment should require each model to expose both:

```text
\hat G_k for graph recovery
\hat S_k for effect ranking
```

Recommended v1 models:

```text
DYNOTEARS raw coefficient
Conditional VAR-Granger with DeltaNLL ranking
PCMCI / PCMCI+ as binary graph baselines, plus MCI or -log p as weak ranking statistics
PCMCI+ + CausalEffects as a graph-first direct/total effect baseline
Transfer Entropy / conditional TE as an information-flow baseline
Family-aware GLM-DBN with coefficient, DeltaNLL, and Fisher/KL scores
IG-DYNOTEARS original-scale Fisher
```

Recommended v2 nonlinear models:

```text
Neural Granger cMLP/cLSTM with group sparsity or ablation NLL scores
NAVAR with learned additive-function norm or ablation score
```

Later robustness/extensions:

```text
TCDF
VAR-LiNGAM / SVAR-LiNGAM
TiMINo
LPCMCI for hidden-confounding stress tests
```

Future tables should be separated into graph recovery, effect ranking among true edges, and optional
causal variable ranking per target.

## 9. Robustness role of CausalDynamics and TimeGraph

CausalDynamics and TimeGraph remain useful robustness benchmarks, but they are not the primary
novelty proof. They primarily test graph-support recovery under external data formats. The mixed
family benchmark is the controlled setting where coefficient magnitude and distributional effect can
be explicitly separated.

## 10. Limitations

- Current executable IG-DYNOTEARS is Gaussian v0.
- The method does not solve hidden confounding.
- Original-scale Fisher improves effect ranking but can reduce binary support AUPRC.
- Bernoulli/Poisson targets are not yet optimized with their native likelihood in the core Gaussian
  estimator.
- `include_contemporaneous=false` is used for the first main runs.

## 11. Next method step

The next method extension tested in this stage is:

```text
ig_dynotears_family_aware_v0
```

It is a fast post-selection scorer: it fits one full family-aware conditional model per target and
scores each source-lag by the NLL increase after ablating that lag block from the fitted predictor.
It is not yet a full constrained family-aware NOTEARS optimizer.

The focused run is:

```text
results/mixed_family_family_aware_v0
results/mixed_family_family_aware_v0_diagnostics
results/mixed_family_family_aware_v0_stats
results/mixed_family_family_aware_v0_figures
```

On `S3`, `S4` and `S6`, the family-aware v0 did not improve the main effect-ranking metric beyond
original-scale Fisher:

```text
method                                      true-edge oracle Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale                  0.686644              0.656319
ig_dynotears_fisher_score                                 0.532595              0.620387
dynotears_raw_score                                       0.527659              0.612786
ig_dynotears_family_aware_v0                              0.517161              0.607463
```

Paired deltas:

```text
comparison                                                  metric                       mean delta  95% CI
family-aware v0 - dynotears_raw_score                       oracle_spearman_true_edges  -0.010498   [-0.019198, -0.003522]
family-aware v0 - original-scale Fisher                     oracle_spearman_true_edges  -0.169483   [-0.192412, -0.147985]
original-scale Fisher - dynotears_raw_score                 oracle_spearman_true_edges   0.158986   [ 0.138349,  0.179810]
```

The implication is useful: a simple family-aware NLL ablation is not enough. The stronger next
method step, if needed, should be a true family-aware constrained optimizer with Fisher/KL scoring,
not only a post-hoc GLM ablation.

Follow-up implementation note: `ig_dynotears_family_aware_optimizer_v0` is now available as a
separate lagged-only family-aware L1 optimizer baseline. It optimizes Gaussian, Bernoulli, and
Poisson target NLLs before computing source-lag NLL gains. It has not replaced the negative
post-selection result above and should be evaluated in a new focused rerun before being included in
paper tables.

## 12. Paper-ready artifacts

The current results have been packaged for paper/dissertation drafting:

```text
docs/paper/ig_dynotears_experiment.tex
docs/paper/experiment_section.md
docs/paper/figure_manifest.md
docs/paper/tables/
```

Use `ig_dynotears_experiment.tex` as the standalone LaTeX experiment section with theory notation,
figures, and table inputs. Use `experiment_section.md` as the draft narrative,
`figure_manifest.md` for figure captions and source paths, and `docs/paper/tables/` for
Markdown/CSV/LaTeX tables derived directly from saved result CSVs.
