# DREAM4 Size100 protocol

## Role

DREAM4 Size100 is an external large-graph robustness benchmark for IG-DYNOTEARS.
It evaluates binary directed graph recovery only:

```text
primary:   AUPRC, AUROC
secondary: best F1, SHD, Precision@|E|
```

It is not used as evidence for `theta^*_{i -> j}` causal-effect ranking in the current pass,
because the adapter uses the DREAM4 gold-standard graph but does not construct validated oracle
distributional effects from the underlying GNW kinetic model.

## Data installation

Preferred local path:

```text
data/DREAM4
```

Automatic installation:

```bash
source .venv/bin/activate
python -m ig_dynotears.datasets.dream4 --download --out data/DREAM4
```

The downloader uses the public GNW archive:

```text
https://gnw.sourceforge.net/resources/DREAM4%20in%20silico%20challenge.zip
```

If automatic download fails, download and extract the archive manually under `data/DREAM4`.
The expected Size100 files include:

```text
data/DREAM4/DREAM4 in-silico challenge/Size 100/DREAM4 training data/insilico_size100_1/insilico_size100_1_timeseries.tsv
data/DREAM4/DREAM4 in-silico challenge/Size 100/DREAM4 gold standards/insilico_size100_1_goldstandard.tsv
```

Raw DREAM4 files should not be committed.

## Adapter convention

Each DREAM4 Size100 network is loaded as one case:

```text
X.shape = (n_trajectories, T, d)
```

The 10 DREAM4 perturbation trajectories are kept separate. They are not concatenated, because
concatenation would create artificial transitions across independent trajectories.

Gold-standard rows are parsed as directed source-to-target edges:

```text
G_source    G_target    1
```

Self-loops are excluded from graph metrics.

## Smoke run

```bash
python -m ig_dynotears.experiments.run_baseline_comparison \
  --dataset dream4 \
  --data-dir data/DREAM4 \
  --out results/dream4_size100_smoke \
  --methods ig_dynotears_fisher_score_original_scale dynotears_raw_score conditional_var_granger pcmci pcmci_plus \
  --max-files 1 \
  --max-lag 2 \
  --lambda-l1 0.01 \
  --threshold-grid 0.01 0.03 0.05 0.1 \
  --include-contemporaneous false \
  --max-iter 100 \
  --max-outer-iter 8 \
  --pc-alpha 0.2
```

## Bounded Size100 run

```bash
python -m ig_dynotears.experiments.run_baseline_comparison \
  --dataset dream4 \
  --data-dir data/DREAM4 \
  --out results/dream4_size100_v1_model_comparison \
  --methods \
    ig_dynotears_fisher_score_original_scale \
    ig_dynotears_fisher_score \
    dynotears_raw_score \
    conditional_var_granger \
    pcmci \
    pcmci_plus \
    transfer_entropy \
    ig_dynotears_family_aware_optimizer_v0 \
  --max-files 5 \
  --max-lag 2 \
  --lambda-l1 0.01 \
  --threshold-grid 0.01 0.03 0.05 0.1 \
  --include-contemporaneous false \
  --max-iter 100 \
  --max-outer-iter 8 \
  --pc-alpha 0.2 \
  --te-history 1 \
  --te-bins 6
```
