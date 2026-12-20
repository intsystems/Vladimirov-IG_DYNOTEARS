# IG-DYNOTEARS

## Paper and conference materials

- [Journal manuscript (PDF)](docs/paper/journal-2026-12-14/vladimirovea-manuscript.pdf) for «Информатика и её применения» and [LaTeX source](docs/paper/journal-2026-12-14/vladimirovea-manuscript.tex), with figures in the same directory.
- [Conference paper (PDF)](docs/ioi-2026/vladimirovea_ig_dynotears_ioi_2026.pdf) and [LaTeX source](docs/ioi-2026/vladimirovea_ig_dynotears_ioi_2026.tex).
- [Conference slides (PDF)](slides/ig_dynotears_rus_target_format.pdf) and [LaTeX source](slides/ig_dynotears_rus_target_format.tex).

**IG-DYNOTEARS** is a self-contained Python implementation of an information-geometric extension of DYNOTEARS for time-series causal discovery.

The project intentionally focuses on IG-DYNOTEARS only. The former IG-SMAP-CD / SPD-state / BCI scaffold has been removed from the executable core.

The intended novelty claim is narrow: IG-DYNOTEARS should be evaluated as a **Fisher/KL
distributional-effect extension of DYNOTEARS**, not as the first information-geometric causal
discovery method and not as the first dynamic NOTEARS method. The key distinction is that final edge
selection can use local Fisher/KL effect size rather than raw coefficient magnitude.

## Method in one paragraph

IG-DYNOTEARS fits a dynamic structural model

```text
X_t ≈ X_t W + [X_{t-1}, ..., X_{t-L}] B + b
```

where `W` is the optional contemporaneous graph and `B` contains lagged edges. If contemporaneous edges are enabled, `W` is constrained with the NOTEARS smooth acyclicity constraint

```text
h(W) = trace(expm(W ∘ W)) - d = 0.
```

The implemented v0 uses a Gaussian conditional likelihood, Fisher-weighted sparsity and Fisher-scaled edge strength. Thus the final reported edge score is not only the raw coefficient magnitude, but the distributional effect of the edge in local Gaussian/Fisher geometry.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick smoke run

```bash
python -m pytest
python -m ig_dynotears.experiments.smoke
```

Smoke outputs are written to `results/smoke/`:

```text
W_contemporaneous.csv
A_lagged.npy
edge_strength_lagged.npy
prediction_summary_score.csv
prediction_summary_fisher_score.csv
prediction_binary_adj.csv
edge_scores_lagged.csv
edge_scores_summary.csv
diagnostics.json
metrics.json
config.json
```

## Mixed-family novelty benchmark

The primary novelty experiment is a controlled synthetic DBN benchmark with Gaussian, Bernoulli and
Poisson conditional families. It is designed to test whether Fisher/KL edge effects are more stable
than raw coefficient scores under unequal scale, mixed outcome families and context shift.

```bash
python -m ig_dynotears.experiments.run_mixed_family \
  --out results/mixed_family_novelty \
  --regimes S1_unequal_scale_gaussian S3_distributional_effect_equalized S4_coefficient_equalized S6_anti_coefficient_effect \
  --methods ig_dynotears_fisher_score ig_dynotears_raw_score ig_dynotears_fisher_score_original_scale dynotears_vanilla dynotears_raw_score kl_gain_post_selection conditional_var_granger \
  --n-graphs 10 \
  --n-points 1000 \
  --n-vars 8 \
  --max-lag 2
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

Use `leaderboard.csv` for binary graph-support recovery and
`effect_recovery_leaderboard.csv` for distributional-effect recovery. The latter is the more direct
diagnostic for the Fisher/KL novelty claim. The first 30-node effect-recovery findings are summarized
in `docs/experiments/effect_recovery_findings.md`; the fuller experiment narrative is in
`docs/experiments/main_experiment_report.md`.

## Core API

```python
from ig_dynotears import IGDynoTears

model = IGDynoTears(
    max_lag=2,
    include_contemporaneous=False,
    lambda_l1=0.01,
    fisher_weighted=True,
    standardize=True,
    max_iter=100,
    random_state=0,
)

model.fit(X)  # X shape: (T, d) or (N, T, d)
result = model.to_result()

W = result.W                         # contemporaneous graph, shape (d, d)
A = result.A                         # lagged graph, shape (L, d, d)
raw_scores = result.summary_score
fisher_scores = result.summary_fisher_score
adj = result.binary_summary_adj(threshold=0.05, use_fisher=True)
```

Multiple trajectories are supported and lag windows never cross trajectory boundaries.

## CausalDynamics robustness benchmark

Place local CausalDynamics `.nc` files under `data/CausalDynamics`, then run:

```bash
python -m ig_dynotears.experiments.run_causaldynamics \
  --data-dir data/CausalDynamics \
  --out results/causaldynamics \
  --max-files 20 \
  --max-lag 1 \
  --lambda-grid 0.001 0.01 0.05 0.1 \
  --threshold-grid 0.01 0.03 0.05 0.1 \
  --include-contemporaneous false \
  --use-fisher-score true
```

The loader uses `xarray` and expects `time_series` plus either `adjacency_matrix_summary` or `adjacency_matrix`. It records skipped or failed cases in `results/causaldynamics/skipped.yaml`.

## TimeGraph robustness benchmark

Place the TimeGraph repository or generated datasets under `data/TimeGraph`, then run:

```bash
python -m ig_dynotears.experiments.run_timegraph \
  --data-dir data/TimeGraph \
  --out results/timegraph \
  --dataset-ids a1 a1c b1 b1c b2 c1 d1 \
  --max-files-per-id 5 \
  --max-lag 3 \
  --lambda-grid 0.001 0.01 0.05 0.1 \
  --threshold-grid 0.01 0.03 0.05 0.1 \
  --include-contemporaneous false \
  --use-fisher-score true
```

The TimeGraph adapter loads numeric CSV columns, drops obvious time/index columns, excludes hidden confounder columns by default, and tries to load ground truth from adjacency files first. If no adjacency file is available, it conservatively parses structural-equation `.txt` files. PNG graph images are never used as ground truth.

## Important limitations

- v0 implements the Gaussian IG-DYNOTEARS objective. Bernoulli/Poisson/categorical exponential-family extensions are not included yet.
- The method does not solve hidden confounding. Confounded benchmark cases should be treated as stress tests.
- Irregular sampling is not modeled as continuous time in v0; data are processed in the given sequence order.
- For very large contemporaneous graphs, the matrix exponential in the NOTEARS constraint can become expensive.

## Repository layout

```text
src/ig_dynotears/
  acyclicity.py          # NOTEARS h(W) and gradient
  preprocessing.py       # standardization and lag windows
  fisher.py              # Fisher weights and edge strength
  model.py               # IGDynoTears estimator
  metrics.py             # graph metrics
  datasets/              # CausalDynamics, TimeGraph, synthetic loaders
  experiments/           # smoke and benchmark CLIs

tests/                   # pytest suite
configs/                 # example benchmark configs
results/                 # generated artifacts, not committed except .gitkeep
```
