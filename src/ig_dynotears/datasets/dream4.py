from __future__ import annotations

import argparse
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

DREAM4_URL = "https://gnw.sourceforge.net/resources/DREAM4%20in%20silico%20challenge.zip"


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X: FloatArray
    true_summary_adj: FloatArray | None = None
    true_lagged_adj: FloatArray | None = None
    variable_names: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_gene_name(value: object) -> str:
    text = str(value).strip().strip('"').strip("'")
    match = re.fullmatch(r"[Gg]_?0*(\d+)", text)
    if match:
        return f"G{int(match.group(1))}"
    return text


def _network_id_from_path(path: Path) -> str:
    match = re.search(r"(insilico_size\d+(?:_multifactorial)?_\d+)", path.as_posix(), re.I)
    return match.group(1).lower() if match else path.stem.lower().replace("_timeseries", "")


def _split_timeseries_blocks(path: Path) -> tuple[list[str], list[list[list[float]]], list[float]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header: list[str] | None = None
    blocks: list[list[list[float]]] = []
    current: list[list[float]] = []
    times: list[float] = []
    current_times: list[float] = []
    previous_time: float | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            if current:
                blocks.append(current)
                if not times:
                    times = current_times
                current = []
                current_times = []
                previous_time = None
            continue
        parts = [part.strip().strip('"').strip("'") for part in line.split("\t")]
        if header is None:
            header = parts
            continue
        try:
            row = [float(part) for part in parts]
        except ValueError:
            continue
        time = row[0]
        if previous_time is not None and time <= previous_time and current:
            blocks.append(current)
            if not times:
                times = current_times
            current = []
            current_times = []
        current.append(row[1:])
        current_times.append(time)
        previous_time = time

    if current:
        blocks.append(current)
        if not times:
            times = current_times

    if header is None:
        raise ValueError(f"{path} has no header.")
    if len(header) < 2:
        raise ValueError(f"{path} has no gene columns.")
    if not blocks:
        raise ValueError(f"{path} has no numeric time-series blocks.")
    lengths = {len(block) for block in blocks}
    if len(lengths) != 1:
        raise ValueError(f"{path} has unequal trajectory lengths: {sorted(lengths)}")
    n_genes = len(header) - 1
    bad_widths = {len(row) for block in blocks for row in block if len(row) != n_genes}
    if bad_widths:
        raise ValueError(f"{path} has rows that do not match {n_genes} gene columns.")
    return [_normalize_gene_name(name) for name in header[1:]], blocks, times


def load_dream4_timeseries(path: str | Path) -> tuple[FloatArray, list[str], dict[str, Any]]:
    """Load one DREAM4 ``*_timeseries.tsv`` file as separate trajectories.

    DREAM4 time-series files contain multiple trajectories separated by blank lines.
    They must not be concatenated, otherwise the final time point of one perturbation
    would leak into the start of the next perturbation.
    """
    p = Path(path)
    genes, blocks, times = _split_timeseries_blocks(p)
    X = np.asarray(blocks, dtype=float)
    metadata = {
        "timeseries_path": str(p),
        "n_trajectories": int(X.shape[0]),
        "n_time_points": int(X.shape[1]),
        "n_variables": int(X.shape[2]),
        "time_points": [float(x) for x in times],
    }
    return X, genes, metadata


def load_dream4_goldstandard(
    path: str | Path,
    variable_names: list[str],
) -> FloatArray:
    """Load DREAM4 directed gold-standard TSV into a summary adjacency matrix."""
    p = Path(path)
    name_to_idx = {_normalize_gene_name(name): idx for idx, name in enumerate(variable_names)}
    adj = np.zeros((len(variable_names), len(variable_names)), dtype=int)
    seen = 0
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line)
            if len(parts) < 2:
                continue
            source = _normalize_gene_name(parts[0])
            target = _normalize_gene_name(parts[1])
            flag = 1.0
            if len(parts) >= 3:
                try:
                    flag = float(parts[2])
                except ValueError:
                    flag = 0.0
            if flag <= 0:
                continue
            if source not in name_to_idx or target not in name_to_idx:
                raise ValueError(
                    f"{p} references gene {source}->{target} not present in time series."
                )
            i = name_to_idx[source]
            j = name_to_idx[target]
            if i == j:
                continue
            adj[i, j] = 1
            seen += 1
    if seen == 0:
        raise ValueError(f"{p} has no positive gold-standard edges.")
    np.fill_diagonal(adj, 0)
    return adj


def _find_goldstandard(root: Path, network_id: str) -> Path:
    candidates = sorted(root.rglob(f"{network_id}_goldstandard.tsv"))
    candidates = [
        p
        for p in candidates
        if "gold standards" in p.as_posix().lower() or "goldstandard" in p.as_posix().lower()
    ]
    if not candidates:
        raise FileNotFoundError(f"Missing DREAM4 gold standard for {network_id} under {root}.")
    return candidates[0]


def load_dream4_case(timeseries_path: str | Path, root: str | Path | None = None) -> DatasetBundle:
    ts_path = Path(timeseries_path)
    search_root = Path(root) if root is not None else ts_path.parents[min(3, len(ts_path.parents) - 1)]
    X, genes, metadata = load_dream4_timeseries(ts_path)
    network_id = _network_id_from_path(ts_path)
    gold_path = _find_goldstandard(search_root, network_id)
    adj = load_dream4_goldstandard(gold_path, genes)
    metadata.update(
        {
            "network_id": network_id,
            "size": int(len(genes)),
            "goldstandard_path": str(gold_path),
            "dataset": "dream4",
        }
    )
    return DatasetBundle(
        name=network_id,
        X=X,
        true_summary_adj=adj,
        true_lagged_adj=None,
        variable_names=genes,
        metadata=metadata,
    )


def iter_dream4(
    data_dir: str | Path,
    max_files: int | None = None,
    size: int = 100,
) -> list[DatasetBundle]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"DREAM4 data directory not found: {root}. "
            "Run `python -m ig_dynotears.datasets.dream4 --download --out data/DREAM4` "
            "or install the DREAM4 archive manually."
        )
    pattern = f"insilico_size{int(size)}_*_timeseries.tsv"
    files = sorted(
        p
        for p in root.rglob(pattern)
        if "training data" in p.as_posix().lower() and "multifactorial" not in p.name.lower()
    )
    if max_files is not None:
        files = files[: int(max_files)]
    return [load_dream4_case(path, root=root) for path in files]


def download_dream4(out_dir: str | Path, url: str = DREAM4_URL, overwrite: bool = False) -> Path:
    """Download and extract the public GNW DREAM4 in-silico challenge archive."""
    out = Path(out_dir)
    marker = out / ".dream4_download_complete"
    if marker.exists() and not overwrite:
        return out
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "DREAM4_in_silico_challenge.zip"
    if overwrite or not archive.exists():
        try:
            urllib.request.urlretrieve(url, archive)
        except Exception as exc:
            raise RuntimeError(
                "Could not download DREAM4 automatically. Manual install:\n"
                f"1. Download {url}\n"
                f"2. Extract it under {out}\n"
                "3. Ensure files like "
                "`DREAM4 in-silico challenge/Size 100/DREAM4 training data/"
                "insilico_size100_1/insilico_size100_1_timeseries.tsv` and "
                "`DREAM4 in-silico challenge/Size 100/DREAM4 gold standards/"
                "insilico_size100_1_goldstandard.tsv` exist."
            ) from exc
    with zipfile.ZipFile(archive) as zf:
        root = out.resolve()
        for member in zf.infolist():
            target = (out / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe DREAM4 archive member: {member.filename}")
        zf.extractall(out)
    marker.write_text(f"url: {url}\narchive: {archive}\n", encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download or inspect DREAM4 benchmark data.")
    parser.add_argument("--download", action="store_true", help="Download and extract DREAM4.")
    parser.add_argument("--out", default="data/DREAM4")
    parser.add_argument("--url", default=DREAM4_URL)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.out)
    if args.download:
        download_dream4(root, url=args.url, overwrite=args.overwrite)
    bundles = iter_dream4(root, max_files=args.max_files)
    if not bundles:
        raise RuntimeError(f"No DREAM4 Size100 time-series cases found under {root}.")
    for bundle in bundles:
        print(
            f"{bundle.name}: X={bundle.X.shape}, "
            f"edges={int(np.sum(bundle.true_summary_adj)) if bundle.true_summary_adj is not None else 'NA'}"
        )


if __name__ == "__main__":
    main()
