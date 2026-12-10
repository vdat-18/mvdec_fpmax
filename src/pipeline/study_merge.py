"""Merge FP-Max study output directories written by shards of one run.

Machines may split a run by binning strategy (``--strategies``); each writes the
same shard file names (``<dataset>__<algorithm>__seeds-<s>.csv`` and its labels).
Merging concatenates the rows of equal file names, drops rows repeated across shards
(every shard fits the same ``none`` baseline), and refuses rows that repeat with
different labels, which would mean the shards did not compute the same thing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.study_runner import done_marker_path

ROW_KEY = ["arm", "seed", "strategy", "n_bins", "min_support"]


def _labels_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".labels.npz")


def _merge_frames(frames: list[pd.DataFrame], name: str) -> pd.DataFrame:
    frame = pd.concat(frames, ignore_index=True)
    hashes = frame.dropna(subset=["labels_hash"]).groupby(ROW_KEY, dropna=False)
    conflicting = hashes["labels_hash"].nunique()
    conflicting = conflicting[conflicting > 1]
    if not conflicting.empty:
        rows = conflicting.index.tolist()[:5]
        msg = f"{name}: shards disagree on the labels of {rows}; do not merge them."
        raise ValueError(msg)
    return frame.drop_duplicates(subset=ROW_KEY, keep="first").reset_index(drop=True)


def _merge_labels(paths: list[Path], name: str) -> dict[str, np.ndarray]:
    merged: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                labels = archive[key]
                if key in merged and not np.array_equal(merged[key], labels):
                    msg = f"{name}: shards disagree on labels {key!r}."
                    raise ValueError(msg)
                merged[key] = labels
    return merged


def merge_result_dirs(inputs: list[Path], out_dir: Path) -> list[Path]:
    """Merge every shard file name found in ``inputs`` into ``out_dir``.

    A merged group gets a completion marker only when every input that holds it
    finished it. Returns the merged CSV paths.
    """

    out_dir = Path(out_dir)
    if any(Path(path).resolve() == out_dir.resolve() for path in inputs):
        msg = "The output directory must not be one of the inputs."
        raise ValueError(msg)
    names = sorted(
        {csv.name for folder in inputs for csv in Path(folder).glob("*.csv")}
    )
    if not names:
        msg = f"No result CSVs found in {inputs}."
        raise FileNotFoundError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in names:
        csv_paths = [
            Path(path) / name for path in inputs if (Path(path) / name).exists()
        ]
        frame = _merge_frames([pd.read_csv(path) for path in csv_paths], name)
        label_paths = [_labels_path(p) for p in csv_paths if _labels_path(p).exists()]
        labels = _merge_labels(label_paths, name)
        csv_out = out_dir / name
        np.savez_compressed(_labels_path(csv_out), **labels)
        frame.to_csv(csv_out, index=False)
        if all(done_marker_path(path).exists() for path in csv_paths):
            done_marker_path(csv_out).write_text("done", encoding="utf-8")
        written.append(csv_out)
    return written
