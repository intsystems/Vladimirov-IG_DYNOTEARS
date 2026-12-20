from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ig_dynotears.datasets.dream4 import iter_dream4, load_dream4_case


def _write_dream4_fixture(root: Path, *, reordered_gold: bool = False) -> Path:
    case_dir = (
        root
        / "DREAM4 in-silico challenge"
        / "Size 100"
        / "DREAM4 training data"
        / "insilico_size100_1"
    )
    gold_dir = root / "DREAM4 in-silico challenge" / "Size 100" / "DREAM4 gold standards"
    case_dir.mkdir(parents=True)
    gold_dir.mkdir(parents=True)
    ts = case_dir / "insilico_size100_1_timeseries.tsv"
    ts.write_text(
        "\t".join(['"Time"', '"G2"', '"G1"', '"G3"'])
        + "\n\n"
        + "0\t0.2\t0.1\t0.3\n"
        + "1\t0.4\t0.2\t0.6\n"
        + "2\t0.8\t0.3\t0.9\n\n"
        + "0\t0.3\t0.2\t0.4\n"
        + "1\t0.5\t0.4\t0.7\n"
        + "2\t0.9\t0.5\t1.0\n",
        encoding="utf-8",
    )
    gold_rows = ["G1\tG2\t1\n", "G2\tG3\t1\n", "G3\tG3\t1\n"]
    if reordered_gold:
        gold_rows = ["G2\tG3\t1\n", "G1\tG2\t1\n"]
    (gold_dir / "insilico_size100_1_goldstandard.tsv").write_text(
        "".join(gold_rows),
        encoding="utf-8",
    )
    return ts


def test_dream4_adapter_loads_trajectories_and_goldstandard(tmp_path: Path):
    ts = _write_dream4_fixture(tmp_path)
    bundle = load_dream4_case(ts, root=tmp_path)
    assert bundle.name == "insilico_size100_1"
    assert bundle.X.shape == (2, 3, 3)
    assert bundle.variable_names == ["G2", "G1", "G3"]
    assert bundle.true_summary_adj is not None
    assert bundle.true_summary_adj.shape == (3, 3)
    # Gold-standard edges align by gene name rather than file column order.
    assert bundle.true_summary_adj[1, 0] == 1  # G1 -> G2
    assert bundle.true_summary_adj[0, 2] == 1  # G2 -> G3
    assert np.all(np.diag(bundle.true_summary_adj) == 0)
    assert bundle.metadata["n_trajectories"] == 2
    assert bundle.metadata["n_time_points"] == 3


def test_dream4_iter_limits_files_and_handles_reordered_gold(tmp_path: Path):
    _write_dream4_fixture(tmp_path, reordered_gold=True)
    bundles = iter_dream4(tmp_path, max_files=1)
    assert len(bundles) == 1
    assert bundles[0].X.shape == (2, 3, 3)
    assert int(bundles[0].true_summary_adj.sum()) == 2


def test_dream4_adapter_fails_without_goldstandard(tmp_path: Path):
    ts = _write_dream4_fixture(tmp_path)
    for gold in tmp_path.rglob("*goldstandard.tsv"):
        gold.unlink()
    with pytest.raises(FileNotFoundError, match="Missing DREAM4 gold standard"):
        load_dream4_case(ts, root=tmp_path)


def test_run_baseline_comparison_dream4_fixture(tmp_path: Path):
    data_root = tmp_path / "data"
    _write_dream4_fixture(data_root)
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ig_dynotears.experiments.run_baseline_comparison",
            "--dataset",
            "dream4",
            "--data-dir",
            str(data_root),
            "--out",
            str(out),
            "--methods",
            "lagged_correlation",
            "--max-files",
            "1",
            "--max-lag",
            "1",
        ],
        check=True,
    )
    for name in ["aggregate_metrics.csv", "edge_scores.csv", "leaderboard.csv", "skipped.yaml"]:
        assert (out / name).exists()
