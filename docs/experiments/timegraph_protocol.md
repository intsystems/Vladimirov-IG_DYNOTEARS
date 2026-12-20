# TimeGraph benchmark protocol for IG-SMap-CD

Status: implementation-ready protocol for Codex.
Project boundary: IG-SMap-CD is the core method. CaSCA is not part of this benchmark except as legacy context. External GC / Neural-GC / cMLP / cLSTM baselines are intentionally excluded.

## 1. Goal

Use TimeGraph as a robustness benchmark for IG-SMap-CD on synthetic time-series causal discovery tasks with known target graphs.

The primary objective is graph recovery:

```math
\widehat G \approx G^\star,
```

where `G_star` is the TimeGraph ground-truth directed temporal graph or its summary directed graph, and `G_hat` is the graph recovered from IG-SMap-CD edge scores.

Prediction quality is only a secondary diagnostic. The benchmark should answer:

1. Does IG-SMap-CD recover the known directed graph?
2. Does the information-geometric statistical-state representation help under nonlinear, nonstationary, irregular, noisy, or missing-data conditions?
3. Which failure modes appear under latent confounding and missingness?

## 2. Dataset facts to preserve in the project documentation

TimeGraph is a synthetic benchmark suite for robust time-series causal discovery. It is designed around known causal ground truths and realistic temporal complications: linear and nonlinear dependencies, trends, seasonality, heterogeneous noise, irregular sampling, missingness, and latent confounders.

TimeGraph variants are grouped as follows:

| Family | Variant IDs | Main property |
|---|---|---|
| Linear regular complete | A1, A1C | linear SEM, regular sampling, with/without latent confounder |
| Linear irregular complete | A2, A2C | linear SEM, irregular sampling, with/without latent confounder |
| Nonlinear polynomial | B1, B1C | polynomial nonlinearities, regular sampling, with/without latent confounder |
| Nonlinear mixed-noise irregular | B2, B2C | polynomial nonlinearities, mixed Gaussian/Laplace noise, irregular sampling |
| Trend and seasonality | C1, C1C | trigonometric trend/seasonality, regular sampling, with/without confounder |
| Trend/seasonality irregular | C2, C2C | C1-like dynamics with irregular timestamps |
| Linear with MCAR missingness | D1, D1C | random missing values, with/without confounder |
| Nonlinear with block missingness | D2, D2C | contiguous missing blocks, irregular sampling, with/without confounder |
| Mixed errors and mixed missingness | D3, D3C | trend/seasonality + mixed noise + irregularity + MCAR/block missingness |

TimeGraph paper baselines include FGES, PC, PCMCI+, and LPCMCI. The paper reports TPR, FDR, and SHD. For this project, use those metrics for comparability but keep AUPRC as the main ranking metric.

Source notes for humans:

- Paper: `TimeGraph: Synthetic Benchmark Datasets for Robust Time-Series Causal Discovery`, KDD 2025, arXiv:2506.01361.
- Repository: `https://github.com/hferdous/TimeGraph`.
- TimeGraph currently appears as generation scripts and pre-generated datasets, not as a mature pip package. The adapter must therefore support both local generated files and optional generator-script integration.

## 3. Why TimeGraph is useful for IG-SMap-CD

CausalDynamics is a natural benchmark for dynamical systems with multivariate causal units. TimeGraph is different: it is primarily a stress-test for scalar multivariate time series with temporal complications.

Therefore, the TimeGraph benchmark should test a different claim:

```text
IG-SMap-CD can recover directed temporal graphs when scalar variables are lifted into local statistical-state trajectories through causal lag-window covariance states.
```

This is especially relevant for TimeGraph variants with:

- nonlinear polynomial dependencies;
- trigonometric trend/seasonality;
- irregular sampling;
- heavy-tailed or mixed noise;
- MCAR and block missingness;
- latent confounders.

The intended success regime is not the easiest linear A1 case. In A1, PC/FGES/PCMCI+ may be strong. The intended IG-SMap-CD advantage should appear in nonlinear and nonstationary variants, especially B1/B2/C1/C2 and selected D variants after careful missing-data handling.

## 4. Representation of TimeGraph variables as IG-SMap-CD statistical states

TimeGraph variables are usually scalar:

```math
x_i(t) \in \mathbb R, \quad i=1,\ldots,p.
```

IG-SMap-CD needs a statistical-state trajectory for each causal unit. For TimeGraph, define each scalar variable's state through a causal delay-window covariance.

### 4.1 Causal delay embedding per variable

For each variable `i`, construct a causal lag vector:

```math
e_i(t) = [x_i(t), x_i(t-\delta), x_i(t-2\delta), \ldots, x_i(t-(E-1)\delta)]^\top \in \mathbb R^E.
```

Use only past and present values. No centered windows.

### 4.2 Local covariance state

For a causal window of length `L`, define:

```math
C_i(t) = \operatorname{Cov}\{e_i(s): s=t-L+1,\ldots,t\} + \lambda I_E \in SPD(E).
```

Default shrinkage:

```math
\lambda = \epsilon \cdot \operatorname{tr}(C_i(t))/E,
```

with `epsilon` in `{1e-6, 1e-4, 1e-3}`.

### 4.3 Log-Euclidean tangent representation

Default geometry:

```math
z_i(t) = \operatorname{vech}(\log C_i(t)).
```

Default distance:

```math
d_{LE}(C_i(t), C_i(s)) = \|\log C_i(t) - \log C_i(s)\|_F.
```

Target velocity:

```math
v_j(t) = z_j(t + \Delta) - z_j(t).
```

Initial setting:

```text
E = 4 or 6
L = 25 or 50
Delta = 1
candidate_lags = {1, 2, 3}
```

Use `max_lag` from the TimeGraph dataset/generator whenever available.

## 5. IG-SMap-CD edge scoring protocol

For each candidate directed edge `i -> j`, estimate whether the history of source statistical state `i` improves prediction of target velocity `v_j(t)` beyond target self-history.

### 5.1 Pairwise screening score

Self model:

```math
v_j(t) = B_j(t) \Phi_j(t) + \varepsilon_t.
```

Full model for source `i` and lag `tau`:

```math
v_j(t) = B_j(t) \Phi_j(t) + A_{i\to j}^{(\tau)}(t)\Phi_i(t-\tau) + \varepsilon_t.
```

Score:

```math
S_{i\to j}(\tau) = 1 - \frac{\mathcal L_{full}(j \mid j,i,\tau)}{\mathcal L_{self}(j \mid j)}.
```

Aggregate over lags:

```math
w_{i\to j} = \max_{\tau \in \mathcal T} S_{i\to j}(\tau).
```

The selected lag is:

```math
\widehat\tau_{i\to j} = \arg\max_{\tau \in \mathcal T} S_{i\to j}(\tau).
```

### 5.2 Conditional score for direct graph recovery

Pairwise screening can over-detect indirect links. For direct graph recovery, use conditional scoring.

Base model excluding source `i`:

```math
v_j(t) = B_j(t)\Phi_j(t) + \sum_{k\neq i,j} A_{k\to j}(t)\Phi_k(t-\tau_k) + \varepsilon_t.
```

Full model including source `i`:

```math
v_j(t) = B_j(t)\Phi_j(t) + \sum_{k\neq j} A_{k\to j}(t)\Phi_k(t-\tau_k) + \varepsilon_t.
```

Conditional score:

```math
S^{cond}_{i\to j} = 1 - \frac{\mathcal L_{full}}{\mathcal L_{\setminus i}}.
```

For the first smoke implementation, pairwise screening is acceptable. Conditional scoring should be added as the main paper-style mode.

### 5.3 S-map locality

Use local weighted ridge regression. For target time `t`, weight neighbor time `s` by a geometry-aware kernel:

```math
K(t,s) = \exp\left(-\theta \frac{d(z(t), z(s))}{\bar d_t + \eta}\right).
```

Default `theta` grid:

```text
0, 0.5, 1, 2, 4, 8
```

`theta = 0` is the global linear ablation. Larger values make the model local.

## 6. TimeGraph-specific handling of irregular sampling and missingness

### 6.1 Start with complete regular variants

First implementation should use:

```text
A1, B1, C1
```

These avoid the most difficult engineering details and isolate linearity/nonlinearity/nonstationarity.

### 6.2 Irregular sampling variants

For:

```text
A2, B2, C2, D2, D3
```

support two modes:

1. `regularize_causal`: resample to a regular grid using only past information, for example forward fill or causal rolling interpolation.
2. `time_aware`: preserve timestamps and include `delta_t` features in local state construction.

First implementation may support only `regularize_causal`, but it must explicitly document that no future values are used.

Never use centered interpolation or smoothing for graph recovery, because that leaks future information.

### 6.3 Missing-data variants

For:

```text
D1, D1C, D2, D2C, D3, D3C
```

support these modes:

| Mode | Description | First-stage status |
|---|---|---|
| `drop_windows` | discard windows containing missing values | simple but may reduce data severely |
| `causal_ffill` | forward-fill using past observed values only | good first implementation |
| `causal_rolling_median` | fill from previous rolling median | optional |
| `mask_augmented` | add missingness mask features | optional ablation |

Report the missing-data policy in `run_config.yaml` and in result metadata.

## 7. Benchmark scenarios

### 7.1 Smoke scenarios

Use small settings first.

| Scenario | Variants | n_vars | n_points | max_lag | noise | Purpose |
|---|---|---:|---:|---:|---|---|
| TG-S1-linear | A1 | 4 | 500 | 2 | gaussian | sanity check |
| TG-S2-nonlinear | B1 | 4 | 500 | 2 | gaussian | nonlinear polynomial recovery |
| TG-S3-trend-seasonality | C1 | 4 | 500 | 2 | gaussian | nonstationarity stress test |

### 7.2 Main scenarios

| Scenario | Variants | n_vars | n_points | max_lag | Purpose |
|---|---|---:|---:|---:|---|
| TG-M1-linear-scale | A1 | 4, 6, 8 | 500, 1000, 3000 | 2, 3 | scalability and easy baseline |
| TG-M2-nonlinear | B1 | 4, 6, 8 | 500, 1000, 3000 | 2, 3 | nonlinear advantage |
| TG-M3-trend-seasonal | C1 | 4, 6, 8 | 500, 1000, 3000 | 2, 3 | nonstationary robustness |
| TG-M4-irregular | A2, B2, C2 | 4, 6 | 1000, 3000 | 2, 3 | sampling irregularity |
| TG-M5-missing | D1, D2 | 4, 6 | 1000, 3000 | 2, 3 | missingness robustness |
| TG-M6-mixed-hard | D3 | 4, 6 | 1000, 3000 | 2, 3 | mixed noise + missingness + irregularity |

### 7.3 Confounding stress-test scenarios

Confounded variants should be treated as limitation/stress tests, not as the main success criterion.

| Scenario | Variants | Purpose |
|---|---|---|
| TG-C1-linear-confounded | A1C, A2C | false-positive control under hidden common cause |
| TG-C2-nonlinear-confounded | B1C, B2C | nonlinear hidden confounding |
| TG-C3-trend-confounded | C1C, C2C | nonstationary hidden confounding |
| TG-C4-missing-confounded | D1C, D2C, D3C | hardest setting |

Expected result: hidden confounding should increase false positives for most observational methods. Do not overclaim causal identification in confounded variants.

## 8. Methods to compare

### 8.1 Core method

```text
IG-SMap-CD
```

Default settings:

```text
state_type: lag_covariance_spd
geometry: log_euclidean
smap_theta: selected on validation or fixed grid
ridge_alpha: selected on validation or fixed grid
score_mode: pairwise for smoke, conditional for main benchmark
window_policy: causal only
```

### 8.2 Required internal ablations

These are more important than adding many external baselines.

| Method | Purpose |
|---|---|
| IG-SMap-CD | full method |
| Raw S-map-CD | no statistical-state lift; uses raw delay vectors |
| Euclidean lag-cov S-map-CD | covariance states but no SPD log geometry |
| Global tangent linear screen | log-tangent states but no S-map locality; `theta = 0` |
| IG-SMap-CD without target conditioning | diagnostic for autocorrelation-driven false positives |
| Wrong-window leakage check | centered windows only as a negative-control diagnostic, not as a valid method |

Do not call the global linear ablation `Granger` in this project, because GC baselines are excluded from the planned comparison.

### 8.3 External baselines to allow

Use these if the implementation budget permits:

| Baseline | Status | Notes |
|---|---|---|
| PCMCI+ | recommended | Time-series conditional-independence baseline |
| LPCMCI | recommended for confounded variants | useful because TimeGraph includes latent confounders |
| PC on lag-expanded variables | optional | aligns with TimeGraph paper baseline |
| FGES on lag-expanded variables | optional | aligns with TimeGraph paper baseline |
| DYNOTEARS | optional | score-based dynamic graph baseline |
| TCDF | optional later | neural temporal baseline, but not cLSTM; skip in first stage |

Explicitly excluded:

```text
VAR-Granger
standard Granger causality baseline
Neural-GC
cMLP/cLSTM Neural Granger models
any cLSTM baseline
```

## 9. Metrics

### 9.1 Primary metric

Use AUPRC as the primary metric:

```math
AUPRC(\widehat W, G^\star).
```

Reason: causal graphs are sparse, so AUROC can look deceptively good when true negatives dominate.

### 9.2 Secondary ranking metrics

```text
AUROC
Precision@|E*|
Recall@|E*|
```

Where `|E*|` is the number of true directed edges in the relevant target graph.

### 9.3 Thresholded metrics

```text
F1
precision
recall
TPR
FDR
SHD
```

Use TPR, FDR, and SHD for comparability with TimeGraph.

Thresholding policy:

1. Do not tune thresholds on test graph labels.
2. For smoke runs, allow a fixed top-k policy: predict the top `|E*|` edges only for diagnostic `Precision@|E*|`.
3. For paper-style runs, choose threshold or sparsity on validation graph instances, then freeze it for test instances.

### 9.4 Temporal vs summary graph metrics

TimeGraph has lagged temporal dependencies. Evaluate both:

1. Summary graph:

```text
i -> j is true if any lagged edge i(tau) -> j exists.
```

2. Temporal graph:

```text
(i, tau) -> j is true only if the source, target, and lag match.
```

Report:

```text
summary_auprc
summary_auroc
summary_f1
summary_shd
temporal_auprc
temporal_auroc
temporal_f1
temporal_shd
lag_mae
lag_hit_rate
```

Lag hit tolerance:

```text
abs(tau_hat - tau_true) <= 1
```

For first smoke runs, summary graph metrics are enough. Temporal metrics should be added before paper-style experiments.

### 9.5 Predictive diagnostics

Secondary only:

```math
\Delta_{pred}^{(j)} = 1 - \frac{\mathcal L_{full}^{(j)}}{\mathcal L_{self}^{(j)}}.
```

For log-Euclidean states:

```math
\mathcal L_{geo} = \sum_t \|z_j(t+\Delta) - \widehat z_j(t+\Delta)\|_2^2.
```

Do not use predictive gain as the main claim.

## 10. Fair comparison protocol

### 10.1 Replication unit

The unit of replication is a generated graph/dataset instance, not an individual edge.

Report:

```text
mean ± std over graph instances
95% bootstrap CI over graph instances
paired bootstrap or Wilcoxon signed-rank vs strongest baseline
```

### 10.2 Hyperparameter selection

Use validation instances, not test labels.

IG-SMap-CD grid:

| Parameter | Grid |
|---|---|
| delay dimension E | 3, 4, 6 |
| covariance window L | 25, 50, 100 |
| ridge alpha | 1e-4, 1e-3, 1e-2, 1e-1, 1 |
| S-map theta | 0, 0.5, 1, 2, 4, 8 |
| shrinkage epsilon | 1e-6, 1e-4, 1e-3 |
| candidate lags | `{1, ..., max_lag}` |

Selection criterion:

1. Default: validation graph AUPRC if benchmark labels are allowed for tuning.
2. Conservative alternative: validation predictive geodesic loss, then report graph metrics only on test.

For the first implementation, use fixed defaults and avoid complex tuning.

### 10.3 Data splits

Do not randomly shuffle time points.

Recommended:

```text
Split by generated dataset instances:
  development instances
  validation instances
  test instances

Within each time series:
  use chronological splits only when estimating predictive diagnostics.
```

Graph recovery methods may use the full series for a given instance, but thresholds and hyperparameters must be fixed outside the test instances.

## 11. Expected outcomes and interpretation

Expected behavior:

| Variant | Expected behavior |
|---|---|
| A1 | PC/FGES/PCMCI+ may be very strong; IG-SMap-CD should be competitive, not necessarily best |
| B1/B2 | IG-SMap-CD should benefit from local S-map and nonlinear state representation |
| C1/C2 | IG-SMap-CD should be robust if trend/seasonality is captured in local statistical states; detrending ablation may be useful |
| D1/D2/D3 | performance depends strongly on missing-data policy; report policy clearly |
| C variants | latent confounding should increase false positives; use as limitation/stress test |

Main claim to test:

```text
IG-SMap-CD is most useful when causal information is expressed through local statistical-state dynamics rather than through simple linear lagged associations.
```

Do not claim universal dominance on linear clean data.

## 12. Required implementation scaffold

Add or update:

```text
src/ig_smap_cd/data/timegraph.py
src/ig_smap_cd/evaluation/graph_metrics.py
scripts/run_timegraph_ig_smap.py
scripts/evaluate_timegraph_graphs.py
scripts/aggregate_timegraph_results.py
configs/timegraph/tg_s1_a1_linear_smoke.yaml
configs/timegraph/tg_s2_b1_nonlinear_smoke.yaml
configs/timegraph/tg_s3_c1_trend_seasonality_smoke.yaml
tests/test_timegraph_adapter.py
tests/test_timegraph_metrics.py
```

Optional later:

```text
scripts/run_timegraph_baselines.py
configs/timegraph/tg_main_grid.yaml
configs/timegraph/tg_missing_data.yaml
configs/timegraph/tg_confounding_stress.yaml
```

## 13. Required adapter behavior

The TimeGraph adapter should support two data sources:

1. Local pre-generated TimeGraph files.
2. Local generator scripts cloned from the TimeGraph repository.

It should not require internet access at runtime.

Recommended adapter API:

```python
@dataclass
class TimeGraphDataset:
    graph_id: str
    variant_id: str
    X: np.ndarray                 # shape: (n_time, n_vars)
    variable_names: list[str]
    time_index: np.ndarray | None # shape: (n_time,)
    summary_graph: np.ndarray     # shape: (n_vars, n_vars), directed, no self-loops
    temporal_graph: np.ndarray | None # shape: (n_lags, n_vars, n_vars)
    max_lag: int
    metadata: dict
```

Important:

- Exclude self-loops from graph metrics unless explicitly evaluating autoregressive self-links.
- Preserve lag metadata when available.
- Preserve missingness masks when available.
- Store source file paths and generation parameters in metadata.

## 14. Output formats

### 14.1 Edge scores

Write:

```text
results/timegraph/<scenario>/edge_scores.csv
```

Required columns:

```text
graph_id
scenario
variant_id
method
source
target
lag
score
is_edge_pred
runtime_sec
n_points
n_vars
max_lag
noise_type
missing_policy
irregular_policy
confounded
```

### 14.2 Metrics

Write:

```text
results/timegraph/<scenario>/graph_metrics.csv
```

Required columns:

```text
scenario
variant_id
method
graph_id
summary_auprc
summary_auroc
summary_f1
summary_precision
summary_recall
summary_tpr
summary_fdr
summary_shd
precision_at_true_edges
temporal_auprc
temporal_auroc
temporal_f1
temporal_shd
lag_mae
lag_hit_rate
runtime_sec
n_points
n_vars
max_lag
missing_policy
irregular_policy
confounded
```

### 14.3 Config snapshot

Write:

```text
results/timegraph/<scenario>/run_config.yaml
```

## 15. First Codex prompt

Use this prompt for the first TimeGraph implementation task:

```text
You are working in the IG-SMap-CD project.

Before editing code, read:
- AGENTS.md
- docs/codex/CODEX_CONTEXT.md
- docs/theory/01_method_spec.md
- docs/theory/06_algorithm_contract.md
- docs/experiments/timegraph_protocol.md

Important boundary:
- The core method is IG-SMap-CD.
- Do not convert this project into CaSCA.
- Do not implement or add GC, Neural-GC, cMLP, or cLSTM baselines.
- External baselines are optional later: PCMCI+, LPCMCI, PC, FGES, DYNOTEARS.

Task:
Implement the first TimeGraph smoke benchmark scaffold for IG-SMap-CD.

Scope:
1. Add a TimeGraph dataset adapter.
2. Support local pre-generated TimeGraph files and a mock/synthetic fallback for tests.
3. Add configs for A1, B1, and C1 smoke scenarios.
4. Convert scalar TimeGraph variables into causal lag-window SPD covariance states.
5. Run IG-SMap-CD edge scoring over candidate lags.
6. Evaluate summary graph recovery metrics.
7. Save edge_scores.csv, graph_metrics.csv, and run_config.yaml.
8. Add tests for adapter shapes, no-self-loop metric behavior, and metric correctness.

Required files:
- src/ig_smap_cd/data/timegraph.py
- src/ig_smap_cd/evaluation/graph_metrics.py
- scripts/run_timegraph_ig_smap.py
- scripts/evaluate_timegraph_graphs.py
- scripts/aggregate_timegraph_results.py
- configs/timegraph/tg_s1_a1_linear_smoke.yaml
- configs/timegraph/tg_s2_b1_nonlinear_smoke.yaml
- configs/timegraph/tg_s3_c1_trend_seasonality_smoke.yaml
- tests/test_timegraph_adapter.py
- tests/test_timegraph_metrics.py

Implementation details:
- Treat each TimeGraph variable as a causal unit.
- Build causal delay embeddings per variable.
- Build causal sliding-window SPD covariance states from those embeddings.
- Use log-Euclidean tangent representation by default.
- Use pairwise edge scoring for the smoke version.
- Aggregate lagged scores using max over candidate lags.
- Exclude self-loops from graph metrics.
- Use AUPRC as the primary graph metric.
- Include TPR, FDR, and SHD for comparability with TimeGraph.
- Use causal windows only. Never use centered windows.
- Do not use future values for interpolation, imputation, smoothing, or detrending.

Acceptance criteria:
- `make test` passes.
- The smoke command runs:
  `python scripts/run_timegraph_ig_smap.py --config configs/timegraph/tg_s1_a1_linear_smoke.yaml`
- Evaluation runs:
  `python scripts/evaluate_timegraph_graphs.py --results-dir results/timegraph/tg_s1_a1_linear_smoke`
- Outputs are saved under:
  `results/timegraph/<scenario>/`
- Outputs include:
  `edge_scores.csv`, `graph_metrics.csv`, `run_config.yaml`.
- No GC/cLSTM baseline files or configs are introduced.
```

## 16. AGENTS.md appendix

Append this to AGENTS.md if helpful:

```text
## TimeGraph benchmark instructions

For TimeGraph experiments:
- Treat graph recovery as the primary objective.
- Primary metric: AUPRC.
- Secondary metrics: AUROC, F1, precision, recall, TPR, FDR, SHD, Precision@|E|.
- Evaluate both summary graphs and temporal lagged graphs when lag metadata is available.
- Exclude self-loops from cross-variable graph metrics.
- Do not tune thresholds on test graph labels.
- Use causal delay windows and causal sliding windows only.
- Do not use centered windows or future-leaking interpolation.
- For missing data, document the missingness policy explicitly.
- For irregular sampling, document the resampling/time-aware policy explicitly.
- Do not implement GC, Neural-GC, cMLP, or cLSTM baselines.
- Do not replace IG-SMap-CD with CaSCA.
```

## 17. Short implementation order

1. Implement `TimeGraphDataset` dataclass and loader from local CSV/graph files.
2. Add synthetic fallback that mimics A1/B1/C1 with a tiny known graph for tests.
3. Implement scalar-to-lag-covariance SPD state construction.
4. Wire IG-SMap-CD pairwise scores to TimeGraph data.
5. Implement summary graph metrics.
6. Add smoke configs.
7. Add tests.
8. Add temporal-lag metrics.
9. Add missing/irregular variants.
10. Add PCMCI+/LPCMCI/PC/FGES/DYNOTEARS baselines if needed, but not GC/cLSTM.

## 18. Non-goals for the first implementation

Do not implement in the first TimeGraph task:

- GC / Neural-GC / cMLP / cLSTM baselines;
- full missing-data methodology beyond simple causal forward fill or drop-window mode;
- advanced irregular timestamp kernels;
- all TimeGraph variants at once;
- paper-quality plots;
- threshold tuning on test labels;
- CaSCA integration.
