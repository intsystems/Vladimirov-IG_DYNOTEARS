# IG-DYNOTEARS Handoff for GPT-5.5 Pro Extended

This document is a compact handoff for a new long-context research session. It summarizes the
current IG-DYNOTEARS project state, the computational experiment work completed so far, the
paper-ready artifacts, and the next decisions that still need careful research judgment.

The paper narrative has now been compacted. Do not expand it back into a lab report. The main text
should keep one clean arc:

```text
Problem: dynamic causal discovery with causal effect ranking.
Method: Fisher/KL information geometry scores distributional effects.
Main evidence: mixed-family benchmark separates support recovery from effect ranking.
Robustness: DREAM4 Size100 checks external 100-node graph recovery.
```

## 1. Project Identity

The project is **IG-DYNOTEARS**, not IG-SMap-CD and not CaSCA.

Executable source of truth:

```text
src/ig_dynotears/
```

Current method identity:

```text
observed multivariate time series
-> lagged design matrix
-> DYNOTEARS-style dynamic structural model
-> Gaussian likelihood v0
-> Fisher-weighted sparsity
-> Fisher-scaled edge strength
-> directed lagged summary graph
```

The defensible framing is:

```text
Dynamic Causal Discovery with Causal Effect Ranking.

Methods return (\hat G, \hat s):
\hat G is evaluated by graph recovery metrics.
\hat s_{i -> j} is evaluated by how well it ranks theta^*_{i -> j}.
```

IG-DYNOTEARS is an effect-aware method for this task. It instantiates `theta^*` as a local
Fisher/KL distributional effect in the target conditional transition law.

Do **not** claim:

```text
IG-DYNOTEARS universally beats DYNOTEARS.
Gaussian v0 solves mixed-family causal discovery.
Hidden confounding is solved.
PCMCI/PCMCI+ are calibrated distributional-effect baselines.
```

## 2. Best Files to Read First

Paper-facing artifacts:

```text
docs/paper/ig_dynotears_experiment.tex
docs/paper/ig_dynotears_experiment.pdf
docs/paper/ig_dynotears_computational_experiment_walkthrough.ipynb
docs/paper/experiment_section.md
docs/paper/figure_manifest.md
docs/paper/tables/
```

Paper-facing reading order:

```text
1. docs/paper/ig_dynotears_experiment.pdf
2. docs/paper/experiment_section.md
3. docs/paper/figure_manifest.md
4. docs/experiments/main_experiment_report.md only for full source-of-truth details
```

Experiment-facing artifacts:

```text
docs/experiments/main_experiment_report.md
docs/experiments/effect_recovery_findings.md
docs/experiments/mixed_family_protocol.md
docs/experiments/dream4_protocol.md
```

Implementation files most relevant to method/result interpretation:

```text
src/ig_dynotears/model.py
src/ig_dynotears/fisher.py
src/ig_dynotears/baselines.py
src/ig_dynotears/datasets/synthetic.py
src/ig_dynotears/datasets/dream4.py
src/ig_dynotears/experiments/run_mixed_family.py
src/ig_dynotears/experiments/analyze_mixed_family.py
src/ig_dynotears/experiments/statistical_report_mixed_family.py
src/ig_dynotears/experiments/plot_mixed_family_results.py
```

## 3. Theoretical Notation to Preserve

Let \(X_t \in \mathbb{R}^d\) be a multivariate time series and \(L\) the maximum lag.
The dynamic structural model is:

```text
X_t = X_t W + sum_{ell=1}^L X_{t-ell} A^(ell) + b + eps_t
```

For the main novelty experiments:

```text
include_contemporaneous = false
W = 0
```

Gaussian v0 conditional transition:

```text
X_tj | Z_t ~ N(mu_j(t), sigma_j^2)
mu_j(t) = b_j + sum_{ell,i} A_ij^(ell) X_i,t-ell
```

Raw edge score:

```text
S_raw(i -> j) = max_ell |A_ij^(ell)|
```

Gaussian Fisher edge score:

```text
S_F(i -> j) =
  max_ell sqrt( E[(A_ij^(ell) X_i,t-ell)^2 / sigma_j^2] )
```

Mixed-family oracle effect:

```text
eta_j(t) = beta_j + sum_{ell,i} A_ij^(ell) X_i,t-ell
theta^*_{i,ell,j} = sqrt( E[ I_j(eta_j(t)) (A_ij^(ell) X_i,t-ell)^2 ] )
theta^*_{i -> j} = max_ell theta^*_{i,ell,j}
```

The distributional-effect graph ranks true edges by \(\theta^*_{i -> j}\), not merely by binary
support \(A \ne 0\).

General effect functional used in this project:

```text
Variant C: distributional effect
theta^*_{i,ell,j}
= E[D(P(X^j_t | do(X^i_{t-ell}=x+delta), C_t),
      P(X^j_t | do(X^i_{t-ell}=x), C_t))]
```

IG-DYNOTEARS uses local KL/Fisher geometry as the operational approximation.

## 4. Main Mixed-Family Experiment

Primary source directory:

```text
results/mixed_family_effect_recovery_large30/
results/mixed_family_effect_recovery_large30_stats/
results/mixed_family_effect_recovery_large30_figures/
```

Design:

```text
n_vars = 30
n_points = 1000
max_lag = 2
n_graphs = 50 per regime
regimes = S1, S3, S4, S6
```

Regimes:

```text
S1_unequal_scale_gaussian
S3_distributional_effect_equalized
S4_coefficient_equalized
S6_anti_coefficient_effect
```

Main support-recovery result:

```text
method                                      mean AUPRC  mean AUROC
ig_dynotears_raw_score                       0.8514      0.9565
dynotears_raw_score                          0.8514      0.9565
dynotears_vanilla                            0.8514      0.9565
ig_dynotears_fisher_score                    0.8509      0.9558
```

Main effect-ranking result:

```text
method                                      true-edge Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale       0.7520              0.7207
ig_dynotears_fisher_score_no_standardize       0.7195              0.7654
ig_dynotears_fisher_score                      0.6359              0.7218
dynotears_raw_score                            0.6262              0.7084
```

Primary paired comparison:

```text
metric: oracle_spearman_true_edges
comparison: ig_dynotears_fisher_score_original_scale - dynotears_raw_score
n_pairs: 200
mean_delta: 0.1258
95% CI: [0.1092, 0.1422]
win_rate: 0.975
```

Important contrast:

```text
same comparison on support AUPRC:
mean_delta = -0.0982
95% CI = [-0.1220, -0.0745]
```

Interpretation:

```text
Original-scale Fisher improves causal effect ranking,
but raw coefficient methods remain stronger or comparable for binary graph recovery.
```

Compact paper emphasis:

```text
Main text should compare only:
  ig_dynotears_fisher_score_original_scale
  dynotears_raw_score
  ig_dynotears_family_aware_optimizer_v0

Other variants are controls or supplementary diagnostics, not the main storyline.
```

## 5. S6 Stress Test

S6 deliberately makes raw coefficient magnitude a weak proxy for `theta^*_{i -> j}`.

S6 true-edge oracle Spearman:

```text
ig_dynotears_fisher_score_original_scale   0.7535
ig_dynotears_fisher_score_no_standardize   0.6372
ig_dynotears_fisher_score                  0.5152
dynotears_raw_score                        0.5097
```

Most important reviewer-facing figures:

```text
results/mixed_family_effect_recovery_large30_figures/s6_oracle_rank_vs_method_rank.pdf
results/mixed_family_effect_recovery_large30_figures/s6_true_edge_score_vs_oracle.pdf
results/mixed_family_effect_recovery_large30_figures/support_vs_effect_tradeoff.pdf
```

## 6. PCMCI and PCMCI+ Status

PCMCI/PCMCI+ were run in all-model and robustness runs, but they were not included in the final
paper tables because the paper tables focus on causal effect ranking.

They should be included in **binary edge-testing** tables, not in Fisher/KL effect-ranking tables.
Their MCI statistic or `-log p` can be reported only as a weak ranking statistic, not as a calibrated
distributional effect.

Relevant source:

```text
results/mixed_family_large30_all_models/aggregate_metrics.csv
```

Binary support comparison from `mixed_family_large30_all_models`:

```text
method                     AUPRC   AUROC   best F1
dynotears_raw_score        0.8710  0.9572  0.8301
ig_dynotears_fisher_score  0.8704  0.9565  0.8374
pcmci_plus                 0.8580  0.9526  0.5791
pcmci                      0.8558  0.9508  0.5557
conditional_var_granger    0.8620  0.9539  0.8081
transfer_entropy           0.1868  0.6233  0.1312
```

Recommended wording:

```text
PCMCI and PCMCI+ are binary edge-testing baselines.
They are not distributional-effect baselines because their scores are not calibrated as Fisher/KL
effect estimates.
```

## 7. Family-Aware v0 Negative Result

First family-aware method:

```text
ig_dynotears_family_aware_v0
```

It is a post-selection NLL/KL-gain scorer:

```text
Gaussian target  -> Gaussian NLL
Bernoulli target -> logistic NLL
Poisson target   -> clipped-rate Poisson NLL
```

It did not improve the main effect metric:

```text
source:
results/mixed_family_family_aware_v0/

method                                      true-edge Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale       0.6866              0.6563
ig_dynotears_fisher_score                      0.5326              0.6204
dynotears_raw_score                            0.5277              0.6128
ig_dynotears_family_aware_v0                   0.5172              0.6075
```

Conclusion:

```text
Native family NLL post-selection scoring alone is not sufficient.
```

## 8. Family-Aware Optimizer v0 Follow-Up

New method implemented after the negative result:

```text
ig_dynotears_family_aware_optimizer_v0
```

Implementation status:

```text
lagged-only
target-wise optimizer
Gaussian/Bernoulli/Poisson NLL
L1 penalty via positive/negative coefficient splitting
source-lag NLL gain scores after fitting
no contemporaneous acyclicity yet
no hidden-confounder correction
```

Focused benchmark source:

```text
results/mixed_family_family_aware_optimizer_v0/
results/mixed_family_family_aware_optimizer_v0_stats/
results/mixed_family_family_aware_optimizer_v0_figures/
```

Design:

```text
regimes = S3, S4, S6
n_vars = 30
n_points = 1000
n_graphs = 50 per regime
methods =
  ig_dynotears_fisher_score_original_scale
  dynotears_raw_score
  ig_dynotears_family_aware_v0
  ig_dynotears_family_aware_optimizer_v0
```

Result:

```text
method                                      AUPRC   AUROC   true-edge Spearman  EffectWeightedAUPRC
ig_dynotears_fisher_score_original_scale    0.7138  0.9442  0.6866              0.6563
ig_dynotears_family_aware_optimizer_v0      0.8289  0.9487  0.5319              0.6210
dynotears_raw_score                         0.8271  0.9495  0.5277              0.6128
ig_dynotears_family_aware_v0                0.8085  0.9454  0.5172              0.6075
```

Paired deltas for optimizer v0:

```text
metric: oracle_spearman_true_edges

optimizer v0 - old family-aware v0:
mean_delta = +0.0147
95% CI = [0.0087, 0.0231]
win_rate = 0.7333

optimizer v0 - dynotears_raw_score:
mean_delta = +0.0042
95% CI = [0.0009, 0.0075]
win_rate = 0.5867

optimizer v0 - original-scale Fisher:
mean_delta = -0.1547
95% CI = [-0.1761, -0.1340]
win_rate = 0.0467
```

Interpretation:

```text
Family-aware optimization improves over the old post-selection family-aware v0,
but still does not replace original-scale Fisher scoring.

Next method step:
add Fisher/KL-aware scoring or Fisher-aware regularization inside the family-aware optimizer.
```

## 9. Robustness Benchmarks

### DREAM4 Size100

DREAM4 Size100 is now the first external large-graph robustness benchmark.

Sources:

```text
data/DREAM4/
results/dream4_size100_v1_model_comparison/
results/dream4_size100_v1_model_comparison_report.md
docs/experiments/dream4_protocol.md
```

Data shape:

```text
5 networks
X = (10 trajectories, 21 time points, 100 variables)
directed gold-standard graphs
```

Mean graph-recovery results:

```text
method                                      AUPRC   AUROC   best F1   SHD
ig_dynotears_fisher_score                  0.0818  0.6390  0.0578  3890.4
ig_dynotears_family_aware_optimizer_v0     0.0816  0.6395  0.1335   568.4
ig_dynotears_fisher_score_original_scale   0.0619  0.6331  0.0505  5337.6
dynotears_raw_score                        0.0508  0.6338  0.0950  1281.4
pcmci_plus                                 0.0436  0.5858  0.0474  5372.2
pcmci                                      0.0279  0.5188  0.0406  9676.2
```

Interpretation:

```text
DREAM4 is external graph-recovery robustness evidence only.
It does not validate theta^*_{i -> j} effect ranking in the current pass.
IG-DYNOTEARS Fisher and the family-aware optimizer are competitive on 100-node graph recovery.
```

Tigramite warning to preserve:

```text
Each DREAM4 trajectory has shape (21, 100), i.e. many more variables than time points.
PCMCI/PCMCI+ completed, but this short-trajectory setting should be reported as a caveat.
```

CausalDynamics and TimeGraph are robustness evidence, not the main novelty proof.

Sources:

```text
results/causaldynamics_baselines_full/
results/timegraph_baselines_full/
```

CausalDynamics support AUPRC:

```text
pcmci                      0.8808
pcmci_plus                 0.8685
dynotears_raw_score        0.8610
ig_dynotears_fisher_score  0.8356
```

TimeGraph support AUPRC:

```text
ig_dynotears_fisher_score  0.5046
dynotears_raw_score        0.4930
pcmci_plus                 0.4835
pcmci                      0.4806
```

Recommended interpretation:

```text
These datasets test graph-support robustness under external benchmark formats.
They do not decide the Fisher/KL causal effect ranking claim.
```

## 10. Current Tests and Validation

Latest test result after DREAM4 paper-narrative stabilization:

```text
45 passed, 3 warnings
```

Common validation command:

```bash
source .venv/bin/activate
make test
```

Known environment note:

```text
git status --short currently reports:
fatal: not a git repository
```

The files are present and usable, but the checkout/root detection appears unusual.

## 11. What to Ask GPT-5.5 Pro Extended To Do

Good next asks:

```text
1. Review whether the Dynamic Causal Discovery with Causal Effect Ranking framing is defensible.
2. Suggest the cleanest paper framing around theta^*_{i -> j} and distributional effects.
3. Decide how to include PCMCI/PCMCI+ without confusing binary edge testing and effect ranking.
4. Tighten the compact paper narrative without reintroducing every ablation into the main text.
5. Propose a family-aware Fisher/KL optimizer v1.
6. Identify reviewer objections and preemptive limitations.
```

Avoid asking it to:

```text
1. Reframe the method as universally better graph recovery.
2. Turn the project back into IG-SMap-CD/CaSCA.
3. Treat CausalDynamics/TimeGraph as the central novelty proof.
4. Ignore the negative support-AUPRC delta for original-scale Fisher.
5. Move all aliases and ablations back into the main paper narrative.
```

## 12. Future benchmark model set

For the next experiment, require every method to expose:

```text
\hat G_k for graph recovery
\hat S_k for effect ranking
```

Recommended v1 methods:

```text
DYNOTEARS raw coefficient
Conditional VAR-Granger with DeltaNLL ranking
PCMCI / PCMCI+ as binary graph baselines, with MCI or -log p as weak ranking statistics
PCMCI+ + CausalEffects as a graph-first direct/total effect baseline
Transfer Entropy / conditional TE as an information-flow baseline
Family-aware GLM-DBN with coefficient, DeltaNLL, and Fisher/KL scores
IG-DYNOTEARS original-scale Fisher
```

Recommended v2 nonlinear methods:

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

## 13. Minimal Attachment Set

If only a small bundle can be sent, attach or paste:

```text
docs/paper/gpt55_pro_extended_handoff.md
docs/paper/ig_dynotears_experiment.pdf
docs/paper/ig_dynotears_computational_experiment_walkthrough.ipynb
docs/paper/figure_manifest.md
docs/paper/tables/
results/mixed_family_effect_recovery_large30_stats/statistical_report.md
results/mixed_family_family_aware_optimizer_v0_stats/statistical_report.md
```

If code review is needed, also attach:

```text
src/ig_dynotears/model.py
src/ig_dynotears/baselines.py
src/ig_dynotears/datasets/synthetic.py
src/ig_dynotears/experiments/run_mixed_family.py
src/ig_dynotears/experiments/statistical_report_mixed_family.py
```
