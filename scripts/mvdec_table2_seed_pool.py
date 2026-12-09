"""Pool MvDEC Kaggle per-seed results against MvDEC Table 2 and save the evidence.

Example (O = artifacts/kaggle_out; one --per-seed per CSV, --trajectory optional):

    python scripts/mvdec_table2_seed_pool.py \
        --per-seed run_a=$O/fused/mvdec-figure2-head-fused/per_seed_metrics.csv \
        --per-seed x=$O/no-l1-full-batch/<run>/per_seed_metrics.csv \
        --trajectory $O/<run>/<run>/trajectory_checkpoints.csv \
        --output docs/audit_evidence/mvdec_reuters_2026-12-08

``LABEL=PATH``: LABEL names the arm only when the CSV has no ``arm`` column.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline.mvdec_seed_pool import (
    PAPER_TABLE2,
    closest_to_paper,
    load_per_seed,
    load_trajectory,
    summarize_arms,
    summarize_trajectory,
)


def labelled_path(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise argparse.ArgumentTypeError("Use LABEL=PATH.")
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--per-seed", type=labelled_path, action="append", required=True
    )
    parser.add_argument("--trajectory", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(PAPER_TABLE2), default="REUTERS")
    args = parser.parse_args()
    paper = PAPER_TABLE2[args.dataset]

    pooled, repeated = load_per_seed(args.per_seed)
    summary = summarize_arms(pooled, paper=paper)
    closest = closest_to_paper(pooled, paper=paper)
    args.output.mkdir(parents=True, exist_ok=True)
    pooled.drop(columns="source").to_csv(
        args.output / "per_seed_pooled.csv", index=False
    )
    summary.to_csv(args.output / "arm_summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"{len(pooled)} (arm, seed) rows; {repeated} repeated rows dropped")
        print(summary.round(4).to_string(index=False))
        print(
            "\nClosest seeds to the paper's fused row (shortfall = worst metric gap):"
        )
        print(closest.round(4).to_string(index=False))
        if args.trajectory:
            trajectory = summarize_trajectory(
                load_trajectory(args.trajectory), paper=paper
            )
            trajectory.to_csv(args.output / "trajectory_summary.csv", index=False)
            reaching = trajectory["checkpoints_reaching_both"]
            seeds_with_one = int((reaching > 0).sum())
            print(
                f"\nTrajectory: {int(reaching.sum())} checkpoints reach the fused row "
                f"together; seeds with one: {seeds_with_one}/{len(trajectory)}"
            )
            print(trajectory.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
