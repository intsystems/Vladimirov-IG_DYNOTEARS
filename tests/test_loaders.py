from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ig_dynotears.datasets.causaldynamics import load_causaldynamics_file
from ig_dynotears.datasets.timegraph import load_timegraph_case


def test_causaldynamics_mock_nc(tmp_path: Path):
    ts = np.random.default_rng(0).normal(size=(10, 2, 3))  # time, sample, node
    adj = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    ds = xr.Dataset(
        {
            "time_series": (("time", "sample", "node"), ts),
            "adjacency_matrix": (("node", "node2"), adj),
        }
    )
    path = tmp_path / "case.nc"
    ds.to_netcdf(path)
    bundle = load_causaldynamics_file(path)
    assert bundle.X.shape == (2, 10, 3)
    assert bundle.true_summary_adj is not None
    assert bundle.true_summary_adj.shape == (3, 3)


def test_causaldynamics_case_name_uses_scenario_folder(tmp_path: Path):
    case_dir = tmp_path / "simple" / "noise=0.00_confounder=False" / "data"
    case_dir.mkdir(parents=True)
    ts = np.random.default_rng(0).normal(size=(10, 2, 3))
    adj = np.zeros((3, 3), dtype=int)
    ds = xr.Dataset(
        {
            "time_series": (("time", "sample", "node"), ts),
            "adjacency_matrix": (("node", "node2"), adj),
        }
    )
    path = case_dir / "case.nc"
    ds.to_netcdf(path)
    bundle = load_causaldynamics_file(path)
    assert bundle.name == "noise=0.00_confounder=False__case"


def test_timegraph_mock_csv_and_equations(tmp_path: Path):
    case = tmp_path / "a1"
    case.mkdir()
    pd.DataFrame({"time": [0, 1, 2, 3], "X1": [0, 1, 2, 3], "X2": [1, 2, 3, 4]}).to_csv(
        case / "series.csv", index=False
    )
    (case / "equations.txt").write_text("X2[t] = 0.8 * X1[t-1]\n", encoding="utf-8")
    bundle = load_timegraph_case(case)
    assert bundle.X.shape == (4, 2)
    assert bundle.name == "a1"
    assert bundle.true_summary_adj is not None
    assert bundle.true_summary_adj[0, 1] == 1


def test_timegraph_csv_case_uses_parent_dir_name(tmp_path: Path):
    case = tmp_path / "a1" / "case_001"
    case.mkdir(parents=True)
    pd.DataFrame({"time": [0, 1, 2, 3], "X1": [0, 1, 2, 3], "X2": [1, 2, 3, 4]}).to_csv(
        case / "series.csv", index=False
    )
    (case / "equations.txt").write_text("X2[t] = 0.8 * X1[t-1]\n", encoding="utf-8")
    bundle = load_timegraph_case(case / "series.csv")
    assert bundle.name == "case_001"
