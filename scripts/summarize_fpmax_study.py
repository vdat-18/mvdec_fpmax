"""Summarise the FP-Max study results into CSV tables."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np

from pipeline.study_config import PROJECT_DIR, load_study_config
from pipeline.study_data import canonical_row_order
from pipeline.study_stats import (
    EXTERNAL_METRICS,
    load_results,
    method_rows,
    method_summary,
    per_seed_table,
    primary_table,
    setting_table,
    stability_table,
    status_table,
)

REFERENCE_METRICS = ("ref_silhouette", "ref_purity")
LABELLED_METRICS = ("acc", "nmi", "ari")


def dekm_row_order(dataset: str, seed: int) -> np.ndarray | None:
    """Common row order of a DEKM text or image dataset's bundles; else ``None``."""

    dekm = load_study_config().dekm
    if dataset not in (*dekm.text_study_names, *dekm.image_study_names):
        return None
    return _bundle_row_order(PROJECT_DIR / dekm.bundle_dir / dekm.bundle_name(dataset, seed))


@cache
def _bundle_row_order(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as bundle:
        return canonical_row_order(bundle["reference"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(args.results_dir)
    methods = method_rows(results, oracle_metric="ari")

    tables = {
        "status.csv": status_table(results),
        "primary_external.csv": primary_table(results, EXTERNAL_METRICS),
        "primary_reference.csv": primary_table(results, REFERENCE_METRICS),
        "stability.csv": stability_table(args.results_dir, results, dekm_row_order),
        "methods.csv": method_summary(methods, (*LABELLED_METRICS, *REFERENCE_METRICS)),
        "per_seed_tests.csv": per_seed_table(methods, LABELLED_METRICS),
    }
    for metric in (*EXTERNAL_METRICS, *REFERENCE_METRICS):
        tables[f"settings_{metric}.csv"] = setting_table(results, metric)
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
