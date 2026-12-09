"""Pool per-seed MvDEC Kaggle results and locate the Table 2 rows inside them.

Inputs are the ``per_seed_metrics.csv`` files the Kaggle notebooks write (one row
per seed: fused, View1 and View2 ACC/NMI, sometimes an ``arm`` column) and,
optionally, the ``trajectory_checkpoints.csv`` files of the label-trajectory
observer. Labels are used only to place the paper's numbers inside the
run-to-run distribution; nothing here feeds back into a protocol.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROWS = ("view1", "view2", "fused")
METRICS = tuple(f"{row}_{metric}" for row in ROWS for metric in ("acc", "nmi"))
# MvDEC 2025 Table 2 (ACC, NMI) per dataset.
PAPER_TABLE2 = {
    "REUTERS": {
        "view1": (0.7642, 0.5999),
        "view2": (0.6501, 0.5129),
        "fused": (0.7813, 0.6141),
    },
    "RCV1": {
        "view1": (0.6212, 0.3598),
        "view2": (0.6235, 0.3659),
        "fused": (0.7193, 0.4885),
    },
    "20NEWS": {
        "view1": (0.4120, 0.4376),
        "view2": (0.4086, 0.4032),
        "fused": (0.4163, 0.4543),
    },
}
PAPER_REUTERS = PAPER_TABLE2["REUTERS"]
FUSED_EQUALS_VIEW1_TOLERANCE = 1e-3


def load_per_seed(labelled_paths: list[tuple[str, Path]]) -> tuple[pd.DataFrame, int]:
    """Read per-seed CSVs into one table keyed by (arm, seed).

    ``label`` names the arm of a CSV that has no ``arm`` column. A repeated
    (arm, seed) keeps its first occurrence; the count of dropped repeats is
    returned so reruns are visible rather than double-counted.
    """

    frames = []
    for label, path in labelled_paths:
        frame = pd.read_csv(path)
        missing = [column for column in ("seed", *METRICS) if column not in frame]
        if missing:
            raise ValueError(f"{path} lacks columns: {', '.join(missing)}.")
        if "arm" not in frame:
            frame.insert(0, "arm", label)
        frame["source"] = str(path)
        frames.append(frame[["arm", "seed", *METRICS, "source"]])
    if not frames:
        raise ValueError("No per-seed CSV given.")
    pooled = pd.concat(frames, ignore_index=True)
    repeated = pooled.duplicated(["arm", "seed"], keep="first")
    pooled = pooled.loc[~repeated].sort_values(["arm", "seed"], ignore_index=True)
    return pooled, int(repeated.sum())


def summarize_arms(
    pooled: pd.DataFrame,
    paper: dict[str, tuple[float, float]] = PAPER_REUTERS,
) -> pd.DataFrame:
    """One line per (arm, row): spread, and seeds reaching the paper's numbers."""

    records = []
    for arm, group in pooled.groupby("arm", sort=True):
        fused_equals_view1 = int(
            (
                (group["fused_nmi"] - group["view1_nmi"]).abs()
                < FUSED_EQUALS_VIEW1_TOLERANCE
            ).sum()
        )
        for row in ROWS:
            acc, nmi = group[f"{row}_acc"], group[f"{row}_nmi"]
            paper_acc, paper_nmi = paper[row]
            reach_acc, reach_nmi = acc >= paper_acc, nmi >= paper_nmi
            records.append(
                {
                    "arm": arm,
                    "row": row,
                    "seeds": len(group),
                    "acc_mean": acc.mean(),
                    "acc_std": acc.std(),
                    "acc_max": acc.max(),
                    "nmi_mean": nmi.mean(),
                    "nmi_std": nmi.std(),
                    "nmi_max": nmi.max(),
                    "paper_acc": paper_acc,
                    "paper_nmi": paper_nmi,
                    "seeds_reaching_acc": int(reach_acc.sum()),
                    "seeds_reaching_nmi": int(reach_nmi.sum()),
                    "seeds_reaching_both": int((reach_acc & reach_nmi).sum()),
                    "fused_equals_view1": fused_equals_view1,
                }
            )
    return pd.DataFrame.from_records(records)


def closest_to_paper(
    pooled: pd.DataFrame,
    row: str = "fused",
    paper: dict[str, tuple[float, float]] = PAPER_REUTERS,
    top: int = 5,
) -> pd.DataFrame:
    """Seeds with the smallest worst-metric shortfall from the paper's row."""

    paper_acc, paper_nmi = paper[row]
    shortfall = pd.concat(
        [
            (paper_acc - pooled[f"{row}_acc"]).clip(lower=0),
            (paper_nmi - pooled[f"{row}_nmi"]).clip(lower=0),
        ],
        axis=1,
    ).max(axis=1)
    ranked = pooled.assign(shortfall=shortfall).sort_values(
        ["shortfall", f"{row}_nmi"], ascending=[True, False]
    )
    return ranked[["arm", "seed", f"{row}_acc", f"{row}_nmi", "shortfall"]].head(top)


def load_trajectory(paths: list[Path]) -> pd.DataFrame:
    """Read the label-trajectory checkpoint CSVs (one row per K-Means refresh)."""

    if not paths:
        return pd.DataFrame()
    frames = [pd.read_csv(path) for path in paths]
    for path, frame in zip(paths, frames, strict=True):
        missing = [
            c
            for c in ("arm", "seed", "step", "fused_acc", "fused_nmi")
            if c not in frame
        ]
        if missing:
            raise ValueError(f"{path} lacks columns: {', '.join(missing)}.")
    return pd.concat(frames, ignore_index=True)


def summarize_trajectory(
    trajectory: pd.DataFrame,
    paper: dict[str, tuple[float, float]] = PAPER_REUTERS,
) -> pd.DataFrame:
    """Per (arm, seed): checkpoints, best fused metrics, checkpoints reaching both."""

    paper_acc, paper_nmi = paper["fused"]
    reaches = (trajectory["fused_acc"] >= paper_acc) & (
        trajectory["fused_nmi"] >= paper_nmi
    )
    return (
        trajectory.assign(reaches_both=reaches)
        .groupby(["arm", "seed"], sort=True)
        .agg(
            checkpoints=("step", "size"),
            best_fused_acc=("fused_acc", "max"),
            best_fused_nmi=("fused_nmi", "max"),
            checkpoints_reaching_both=("reaches_both", "sum"),
        )
        .reset_index()
    )
