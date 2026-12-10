"""Forward selection of FP-Max itemsets for the study arms.

The selection criterion is the balanced neighbour purity of a partition on a fixed
neighbour graph of the original attributes (``reference_evaluation``), which never
contains the itemsets under test. It steers selection only and must never be
reported as clustering quality; reported scores come from ``reference_evaluation``.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.reference_evaluation import neighbour_purity_score
from pipeline.study_arms import STATUS_OK, fit_arm
from pipeline.study_config import StudyConfig
from pipeline.study_data import StudyData

# A column is accepted only if its score beats this quantile of the scores reached
# by the same column with its rows shuffled (same density, no structure).
NULL_QUANTILE = 0.95
NULL_SEED = 0
SHUFFLED_SUFFIX = "__shuffled"

# Fits of one (dataset, algorithm) run, shared by every setting and step: key is
# (seed, restarts, sorted column fingerprints), value the labels or None (failed).
FitCache = dict[tuple[int, int, tuple[str, ...]], np.ndarray | None]


@dataclass(frozen=True)
class FfsResult:
    """Selected itemset columns and the labels of the final accepted step."""

    selected: list[str]
    labels: np.ndarray
    n_candidates_evaluated: int
    final_score: float
    baseline_valid: bool = True


def column_fingerprint(column: pd.Series) -> str:
    """Hash of a 0/1 column's values; equal columns get equal fingerprints."""

    bits = np.packbits(column.to_numpy(dtype=bool))
    digest = hashlib.sha256(len(column).to_bytes(8, "little") + bits.tobytes())
    return digest.hexdigest()[:16]


def _fit_set(
    data: StudyData,
    algorithm: str,
    columns: pd.DataFrame,
    seed: int,
    study: StudyConfig,
    restarts: int | None,
    cache: FitCache,
) -> np.ndarray | None:
    """Labels of ``algorithm`` on the data plus ``columns``, or None if the fit failed.

    The columns are put in a fixed order (by fingerprint) before fitting, so a set
    of columns gives one fit whatever order or names it arrives with; that fit is
    cached and reused whenever the same set comes back, in any setting or step.
    """

    fingerprints = [column_fingerprint(columns[name]) for name in columns.columns]
    order = np.argsort(fingerprints, kind="stable")
    n_restarts = study.intuitive.restarts if restarts is None else restarts
    key = (seed, n_restarts, tuple(fingerprints[i] for i in order))
    if key not in cache:
        fit = fit_arm(
            data, algorithm, columns.iloc[:, order], seed, study, restarts=restarts
        )
        ok = fit.status == STATUS_OK and fit.labels is not None
        cache[key] = np.asarray(fit.labels, dtype=np.int16) if ok else None
    labels = cache[key]
    return None if labels is None else labels.astype(int)


def _beats_shuffled(
    data: StudyData,
    algorithm: str,
    itemsets: pd.DataFrame,
    selected: list[str],
    name: str,
    score: float,
    seed: int,
    study: StudyConfig,
    neighbours: np.ndarray,
    cache: FitCache,
) -> bool:
    """Whether ``score`` beats the NULL_QUANTILE of ``name`` with its rows shuffled.

    Each shuffle keeps the column's density but breaks its link to the documents;
    ``selected`` plus the shuffled column is fitted and scored like a candidate.
    With no valid shuffled fit the column is rejected; with zero shuffles configured
    the test is off. The shuffles are fixed by the seed and the step, so their fits
    go through ``cache`` like any other: a resumed selection replays them for free.
    """

    if study.ffs_null_shuffles == 0:
        return True
    values = itemsets[name].to_numpy()
    null_scores = []
    for shuffle in range(study.ffs_null_shuffles):
        rng = np.random.default_rng([NULL_SEED, seed, len(selected), shuffle])
        candidate = itemsets[selected].assign(
            **{f"{name}{SHUFFLED_SUFFIX}": values[rng.permutation(len(values))]}
        )
        labels = _fit_set(
            data, algorithm, candidate, seed, study, study.ffs_restarts, cache
        )
        if labels is None:
            continue
        null_score = neighbour_purity_score(neighbours, labels, data.n_clusters)
        if not np.isnan(null_score):
            null_scores.append(null_score)
    return bool(null_scores) and score > np.quantile(null_scores, NULL_QUANTILE)


def forward_select_itemsets(
    data: StudyData,
    algorithm: str,
    itemsets: pd.DataFrame,
    seed: int,
    study: StudyConfig,
    baseline_labels: np.ndarray,
    neighbours: np.ndarray,
    cache: FitCache | None = None,
) -> FfsResult:
    """Greedily add the itemset that most raises the balanced neighbour purity.

    Each round fits every remaining itemset on top of the selected ones and takes the
    best. It is accepted only when it beats the current score by more than
    ``study.ffs_min_improvement`` and beats the same column with shuffled rows
    (``_beats_shuffled``); otherwise selection stops. Failed or invalid fits never
    win. Cost caps: only the first ``ffs_max_candidates`` itemsets (highest support)
    are considered and at most ``ffs_max_steps`` are accepted (``None``: no cap), and
    fits use ``ffs_restarts`` Intuitive restarts. ``cache`` (shared across settings
    of one run) reuses the fit of any column set already fitted for this seed. A
    non-empty Intuitive selection is refit once with the full restart count; if that
    refit is invalid the last accepted labels are kept. With nothing accepted the
    result carries ``baseline_labels`` unchanged.
    """

    if algorithm == "kmeans":
        msg = "Forward selection needs an algorithm that uses itemsets."
        raise ValueError(msg)
    cache = {} if cache is None else cache

    current_labels = np.asarray(baseline_labels)
    current_score = neighbour_purity_score(neighbours, current_labels, data.n_clusters)
    baseline_valid = not np.isnan(current_score)
    selected: list[str] = []
    remaining = list(itemsets.columns[: study.ffs_max_candidates])  # None: all
    n_evaluated = 0

    while (
        remaining
        and (study.ffs_max_steps is None or len(selected) < study.ffs_max_steps)
        and baseline_valid
    ):
        best_name: str | None = None
        best_score = -np.inf
        best_labels: np.ndarray | None = None
        for name in remaining:
            labels = _fit_set(
                data,
                algorithm,
                itemsets[selected + [name]],
                seed,
                study,
                study.ffs_restarts,
                cache,
            )
            n_evaluated += 1
            if labels is None:
                continue
            score = neighbour_purity_score(neighbours, labels, data.n_clusters)
            if not np.isnan(score) and score > best_score:
                best_name, best_score, best_labels = name, score, labels
        if (
            best_name is None
            or best_labels is None
            or best_score <= current_score + study.ffs_min_improvement
            or not _beats_shuffled(
                data,
                algorithm,
                itemsets,
                selected,
                best_name,
                best_score,
                seed,
                study,
                neighbours,
                cache,
            )
        ):
            break
        selected.append(best_name)
        remaining.remove(best_name)
        current_score, current_labels = best_score, best_labels

    if (
        selected
        and algorithm == "intuitive"
        and study.ffs_restarts < study.intuitive.restarts
    ):
        refit = _fit_set(data, algorithm, itemsets[selected], seed, study, None, cache)
        if refit is not None:
            current_labels = refit

    return FfsResult(
        selected=selected,
        labels=current_labels,
        n_candidates_evaluated=n_evaluated,
        final_score=float(current_score),
        baseline_valid=baseline_valid,
    )
