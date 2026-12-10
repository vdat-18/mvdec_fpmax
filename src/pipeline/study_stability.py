"""Subsample stability of a K-Prototypes partition (Ben-Hur et al., 2002).

A partition that is a property of the data should reappear when a fifth of the
rows is left out. Each repeat refits K-Prototypes on a random subset of rows and
scores the new labels against the stored partition of those same rows with the
adjusted Rand index. The score depends only on partitions, so it is comparable
between settings whose feature tables have different numbers of columns.
"""

import dataclasses

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from pipeline.study_arms import STATUS_OK, fit_arm
from pipeline.study_config import StudyConfig
from pipeline.study_data import StudyData

# Far from the report-seed restarts (seed * n_init + restart), so a repeat never
# reuses a start that produced the stored partition.
STABILITY_SEED_BASE = 1000
SEED_STRIDE = 100


def pick_settings(results: pd.DataFrame, n_settings: int) -> pd.DataFrame:
    """Rows of ``n_settings`` distinct FP-Max itemset tables, spread by their size.

    Only settings that mined itemsets count, and a table mined twice counts once.
    Labels are never read, so the pick is label-free.
    """

    mined = results[(results["arm"] == "fpmax") & (results["status"] == STATUS_OK)]
    distinct = mined.drop_duplicates("itemset_signature")
    distinct = distinct.sort_values("n_itemsets", kind="stable").reset_index(drop=True)
    if len(distinct) <= n_settings:
        return distinct
    positions = np.unique(
        np.linspace(0, len(distinct) - 1, n_settings).round().astype(int)
    )
    return distinct.iloc[positions].reset_index(drop=True)


def _rows(data: StudyData, rows: np.ndarray) -> StudyData:
    return dataclasses.replace(
        data,
        numeric=data.numeric.iloc[rows].reset_index(drop=True),
        categorical=data.categorical.iloc[rows].reset_index(drop=True),
        labels=None,
        reference_df=data.reference_df.iloc[rows].reset_index(drop=True),
    )


def subsample_stability(
    data: StudyData,
    itemsets: pd.DataFrame | None,
    reference_labels: np.ndarray,
    report_seed: int,
    study: StudyConfig,
    repeats: int,
    fraction: float,
) -> list[float]:
    """Adjusted Rand index of each refit against ``reference_labels``.

    A repeat whose fit fails or gives an invalid partition is left out, so the list
    can be shorter than ``repeats``.
    """

    if not 0.0 < fraction < 1.0:
        msg = f"fraction must lie strictly between 0 and 1, got {fraction}."
        raise ValueError(msg)
    n_rows = data.n_rows
    size = max(2, round(fraction * n_rows))
    scores = []
    for repeat in range(repeats):
        rows = np.sort(
            np.random.default_rng([report_seed, repeat]).choice(
                n_rows, size=size, replace=False
            )
        )
        block = None if itemsets is None else itemsets.iloc[rows].reset_index(drop=True)
        fit = fit_arm(
            _rows(data, rows),
            "kprototypes",
            block,
            STABILITY_SEED_BASE + report_seed * SEED_STRIDE + repeat,
            study,
        )
        if fit.status == STATUS_OK:
            scores.append(
                float(adjusted_rand_score(reference_labels[rows], fit.labels))
            )
    return scores
