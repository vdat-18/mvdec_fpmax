"""Run one (dataset, algorithm) group of the FP-Max study.

One process per group, so groups can be sharded across background processes.
"""

import argparse
import dataclasses
from pathlib import Path

from pipeline.study_arms import ALGORITHMS
from pipeline.study_config import (
    DEFAULT_STUDY_CONFIG_PATH,
    PROJECT_DIR,
    StudyConfig,
    load_study_config,
)
from pipeline.study_data import (
    StudyData,
    load_application_dekm_bundle,
    load_application_study_data,
    load_dekm_study_bundle,
    load_uci_study_data,
    tfidf_backbone,
)
from pipeline.study_runner import run_group, shard_suffix


def load_named_dataset(
    name: str,
    study: StudyConfig,
    report_seed: int | None = None,
) -> StudyData:
    """Build StudyData for a configured UCI, application or DEKM dataset.

    A DEKM dataset has one embedding per report seed, so it needs ``report_seed``.
    """

    if name in study.dekm.study_names:
        if report_seed is None:
            msg = f"{name} has one embedding per seed; run it one seed at a time."
            raise ValueError(msg)
        path = (
            PROJECT_DIR
            / study.dekm.bundle_dir
            / study.dekm.bundle_name(name, report_seed)
        )
        if name in study.dekm.application_study_names:
            return load_application_dekm_bundle(path)
        return load_dekm_study_bundle(path, n_rows=study.dekm.n_rows[name])
    if name in study.uci_datasets:
        return load_uci_study_data(name, PROJECT_DIR / study.uci_data_dir)
    if name in study.applications:
        spec = study.applications[name]
        return load_application_study_data(
            name, PROJECT_DIR / spec.csv_path, spec.n_clusters, spec.scaling
        )
    known = sorted([*study.uci_datasets, *study.applications, *study.dekm.study_names])
    msg = f"Unknown dataset {name!r}; configured datasets: {known}."
    raise ValueError(msg)


def parse_seed_subset(text: str, allowed: tuple[int, ...]) -> tuple[int, ...]:
    """Parse ``"0,3"`` into seeds that must all be configured report seeds."""

    try:
        seeds = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as error:
        msg = f"--seeds must be comma-separated integers, got {text!r}."
        raise ValueError(msg) from error
    unknown = sorted(set(seeds) - set(allowed))
    if not seeds or unknown or len(set(seeds)) != len(seeds):
        msg = f"--seeds must be unique configured report seeds {allowed}; got {text!r}."
        raise ValueError(msg)
    return seeds


def _grid_subset(chosen: list, configured: tuple, flag: str) -> tuple:
    """``chosen`` in grid order; it must be unique configured values."""

    unknown = sorted(set(chosen) - set(configured))
    if unknown or len(set(chosen)) != len(chosen):
        msg = f"{flag} must be unique configured values {configured}; got {chosen}."
        raise ValueError(msg)
    return tuple(value for value in configured if value in chosen)


def restrict_strategies(study: StudyConfig, strategies: list[str]) -> StudyConfig:
    """The study with only ``strategies`` of its FP-Max binning grid (one grid shard).

    Lets machines split one run by binning strategy; the shards' results are merged
    with ``merge_fpmax_study.py``.
    """

    kept = _grid_subset(strategies, study.fpmax_strategies, "--strategies")
    return dataclasses.replace(study, fpmax_strategies=kept)


def restrict_n_bins(study: StudyConfig, n_bins: list[int]) -> StudyConfig:
    """The study with only ``n_bins`` of its FP-Max bin counts (one grid shard)."""

    kept = _grid_subset(n_bins, study.fpmax_n_bins, "--n-bins")
    return dataclasses.replace(study, fpmax_n_bins=kept)


def restrict_min_supports(study: StudyConfig, min_supports: list[float]) -> StudyConfig:
    """The study with only ``min_supports`` of its FP-Max supports (one grid shard)."""

    kept = _grid_subset(min_supports, study.fpmax_min_supports, "--min-supports")
    return dataclasses.replace(study, fpmax_min_supports=kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--report-seeds",
        type=int,
        default=None,
        help="Use only the first N report seeds (smoke runs).",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated subset of the report seeds (one shard of the group).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Run only these FP-Max binning strategies (one shard of the grid).",
    )
    parser.add_argument(
        "--n-bins",
        nargs="+",
        type=int,
        default=None,
        help="Run only these FP-Max bin counts (one shard of the grid).",
    )
    parser.add_argument(
        "--min-supports",
        nargs="+",
        type=float,
        default=None,
        help="Run only these FP-Max minimum supports (one shard of the grid).",
    )
    parser.add_argument(
        "--tfidf",
        action="store_true",
        help="Cluster a DEKM dataset's rows on their tf-idf vectors instead of the "
        "embedding (the traditional K-Means baseline); kmeans only.",
    )
    parser.add_argument(
        "--no-ffs",
        action="store_true",
        help="Skip the fpmax_ffs arm (forward feature selection); fpmax only.",
    )
    parser.add_argument(
        "--none-only",
        action="store_true",
        help="Fit only the none baseline (no itemset mining or FP-Max arms).",
    )
    args = parser.parse_args()
    if args.tfidf and args.algorithm != "kmeans":
        parser.error("--tfidf is the K-Means baseline; use --algorithm kmeans.")

    study = load_study_config(args.config)
    try:
        if args.strategies is not None:
            study = restrict_strategies(study, args.strategies)
        if args.n_bins is not None:
            study = restrict_n_bins(study, args.n_bins)
        if args.min_supports is not None:
            study = restrict_min_supports(study, args.min_supports)
    except ValueError as error:
        parser.error(str(error))
    suffix = ""
    if args.seeds is not None:
        seeds = parse_seed_subset(args.seeds, study.report_seeds)
        study = dataclasses.replace(study, report_seeds=seeds)
        suffix = shard_suffix(seeds)
    if args.report_seeds is not None:
        if args.report_seeds < 1:
            parser.error("--report-seeds must be at least 1.")
        study = dataclasses.replace(
            study, report_seeds=study.report_seeds[: args.report_seeds]
        )
    single_seed = study.report_seeds[0] if len(study.report_seeds) == 1 else None
    data = load_named_dataset(args.dataset, study, single_seed)
    if args.tfidf:
        data = tfidf_backbone(data)
    path = run_group(
        data,
        args.algorithm,
        study,
        args.out_dir,
        stem_suffix=suffix,
        ffs=not args.no_ffs,
        none_only=args.none_only,
    )
    print(path)


if __name__ == "__main__":
    main()
