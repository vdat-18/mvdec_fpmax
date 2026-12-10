"""Tests for the study forward selection."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from pipeline import reference_evaluation, study_ffs
from pipeline.reference_evaluation import build_neighbour_graph
from pipeline.study_arms import ArmFit
from pipeline.study_config import DEFAULT_STUDY_CONFIG_PATH, load_study_config
from pipeline.study_data import StudyData
from pipeline.study_ffs import (
    SHUFFLED_SUFFIX,
    column_fingerprint,
    forward_select_itemsets,
)

STUDY = dataclasses.replace(
    load_study_config(DEFAULT_STUDY_CONFIG_PATH),
    ffs_null_shuffles=0,
    ffs_min_improvement=0.0,
)
GOOD = np.repeat([0, 1], 20)
OTHER = np.tile([0, 1], 20)
NEIGHBOURS = np.zeros((40, 1), dtype=int)  # unused when the score is scripted


def _data(labels=True) -> StudyData:
    rng = np.random.default_rng(0)
    num = pd.DataFrame({"x": GOOD * 0.8 + rng.normal(0, 0.05, 40), "y": rng.random(40)})
    cat = pd.DataFrame({"c": np.where(GOOD == 0, "u", "v")})
    return StudyData(
        name="toy",
        backbone="raw",
        numeric=num,
        categorical=cat,
        labels=GOOD if labels else None,
        n_clusters=2,
        reference_df=pd.concat([num, cat], axis=1),
        reference_metric="gower",
    )


def _itemsets(names=("a", "b", "c")) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({name: rng.integers(0, 2, 40) for name in names})


class Script:
    """Scripted fits and scores keyed by the set of candidate columns.

    ``plan`` maps a frozenset of column names to a score, or to None for a failed
    fit; sets not in the plan score ``default``. A name ending in the shuffled
    suffix counts as ``"<name>*"``. Every fit returns its own valid partition, so
    the score is looked up from the labels.
    """

    def __init__(self, monkeypatch, plan, baseline=0.4, default=0.0):
        self.plan = plan
        self.baseline = baseline
        self.default = default
        self.fits: list[tuple[frozenset, int | None]] = []
        self._scores: dict[bytes, float] = {OTHER.tobytes(): baseline}
        monkeypatch.setattr(study_ffs, "fit_arm", self.fit)
        monkeypatch.setattr(
            reference_evaluation, "balanced_neighbour_purity", self.score
        )

    @staticmethod
    def names(candidate) -> frozenset:
        return frozenset(
            name.replace(SHUFFLED_SUFFIX, "*") for name in candidate.columns
        )

    def fit(self, data, algorithm, candidate, seed, study, restarts=None):
        key = self.names(candidate)
        self.fits.append((key, restarts))
        score = self.plan.get(key, self.default)
        if score is None:
            return ArmFit(None, "invalid_partition", float("nan"), "boom", 0.0, None)
        # a distinct valid partition per fit: two clusters of 20 at random rows
        labels = np.random.default_rng(len(self.fits)).permutation(GOOD)
        self._scores[labels.tobytes()] = score
        return ArmFit(labels, "ok", 1.0, None, 0.0, "init")

    def score(self, neighbours, labels):
        return self._scores[np.asarray(labels).tobytes()]


def S(*names):
    return frozenset(names)


def _run(study=STUDY, algorithm="kprototypes", data=None, cache=None, items=None):
    return forward_select_itemsets(
        data or _data(),
        algorithm,
        _itemsets() if items is None else items,
        0,
        study,
        baseline_labels=OTHER,
        neighbours=NEIGHBOURS,
        cache=cache,
    )


def test_ffs_accepts_best_candidate_then_stops(monkeypatch):
    Script(monkeypatch, {S("a"): 0.41, S("b"): 0.45, S("c"): 0.43})

    result = _run()

    assert result.selected == ["b"]
    assert result.final_score == pytest.approx(0.45)


def test_ffs_keeps_adding_while_the_score_rises(monkeypatch):
    plan = {
        S("a"): 0.5,
        S("b"): 0.45,
        S("c"): 0.41,
        S("a", "b"): 0.55,
        S("a", "c"): 0.6,
        S("a", "c", "b"): 0.58,
    }
    Script(monkeypatch, plan)

    result = _run()

    assert result.selected == ["a", "c"]
    assert result.final_score == pytest.approx(0.6)


def test_ffs_stops_when_gain_is_not_above_threshold(monkeypatch):
    Script(monkeypatch, {S("a"): 0.404, S("b"): 0.402, S("c"): 0.401})

    result = _run(dataclasses.replace(STUDY, ffs_min_improvement=0.005))

    assert result.selected == []


def test_ffs_with_no_improvement_returns_baseline_labels(monkeypatch):
    Script(monkeypatch, {S("a"): 0.1, S("b"): 0.2, S("c"): 0.3})

    result = _run()

    assert result.selected == []
    assert np.array_equal(result.labels, OTHER)
    assert result.final_score == pytest.approx(0.4)
    assert result.n_candidates_evaluated == 3


def test_ffs_skips_failed_candidates(monkeypatch):
    Script(monkeypatch, {S("a"): None, S("b"): None, S("c"): 0.5})

    assert _run().selected == ["c"]


def test_ffs_rejects_kmeans():
    with pytest.raises(ValueError, match="itemsets"):
        _run(algorithm="kmeans")


def test_ffs_runs_without_labels(monkeypatch):
    Script(monkeypatch, {S("a"): 0.5})

    assert _run(data=_data(labels=False)).selected == ["a"]


def test_ffs_flags_an_invalid_baseline():
    singleton = np.zeros(40, dtype=int)
    singleton[0] = 1

    result = forward_select_itemsets(
        _data(), "kprototypes", _itemsets(), 0, STUDY, singleton, NEIGHBOURS
    )

    assert result.baseline_valid is False
    assert result.selected == []
    assert result.n_candidates_evaluated == 0


def test_ffs_only_considers_the_first_candidates(monkeypatch):
    script = Script(monkeypatch, {S("a"): 0.1, S("b"): 0.1, S("c"): 0.9})

    result = _run(dataclasses.replace(STUDY, ffs_max_candidates=2))

    assert result.selected == []
    assert {name for key, _ in script.fits for name in key} == {"a", "b"}


def test_ffs_stops_after_max_steps(monkeypatch):
    plan = {S("a"): 0.5, S("a", "b"): 0.6, S("a", "b", "c"): 0.7}
    Script(monkeypatch, plan)

    result = _run(dataclasses.replace(STUDY, ffs_max_steps=2))

    assert result.selected == ["a", "b"]


def test_shuffled_column_that_scores_as_high_blocks_acceptance(monkeypatch):
    # "a*" is column a with shuffled rows: it reaches the same score, so a is luck.
    Script(monkeypatch, {S("a"): 0.5, S("a*"): 0.5})
    study = dataclasses.replace(STUDY, ffs_null_shuffles=5)

    assert _run(study).selected == []


def test_column_beating_its_shuffles_is_accepted(monkeypatch):
    script = Script(monkeypatch, {S("a"): 0.5, S("a*"): 0.42})
    study = dataclasses.replace(STUDY, ffs_null_shuffles=5)

    result = _run(study)

    assert result.selected == ["a"]
    assert sum(key == S("a*") for key, _ in script.fits) == 5


def test_null_test_rejects_when_every_shuffled_fit_fails(monkeypatch):
    Script(monkeypatch, {S("a"): 0.5, S("a*"): None})
    study = dataclasses.replace(STUDY, ffs_null_shuffles=3)

    assert _run(study).selected == []


def test_same_column_set_is_fitted_once_in_any_order(monkeypatch):
    plan = {S("a"): 0.5, S("a", "b"): 0.6}
    script = Script(monkeypatch, plan)
    cache: study_ffs.FitCache = {}

    first = _run(cache=cache)
    n_first = len(script.fits)
    # a second setting mining the same itemsets, listed in another order
    second = _run(cache=cache, items=_itemsets()[["c", "b", "a"]])

    assert len(script.fits) == n_first
    assert first.selected == second.selected == ["a", "b"]


def test_equal_columns_under_other_names_share_a_fit(monkeypatch):
    calls = []

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        calls.append(tuple(candidate.columns))
        return ArmFit(GOOD, "ok", 1.0, None, 0.0, "init")

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    cache: study_ffs.FitCache = {}
    items = _itemsets()
    renamed = items.rename(columns={"a": "fp|x", "b": "fp|y"})

    first = study_ffs._fit_set(
        _data(), "kprototypes", items[["a", "b"]], 0, STUDY, 1, cache
    )
    second = study_ffs._fit_set(
        _data(), "kprototypes", renamed[["fp|y", "fp|x"]], 0, STUDY, 1, cache
    )

    assert len(calls) == 1
    assert np.array_equal(first, second)


def test_cache_separates_seeds_and_failed_fits_are_remembered(monkeypatch):
    calls = []

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        calls.append(seed)
        return ArmFit(None, "invalid_partition", float("nan"), "x", 0.0, None)

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    cache: study_ffs.FitCache = {}
    cols = _itemsets()[["a"]]

    for seed in (0, 0, 1):
        assert (
            study_ffs._fit_set(_data(), "kprototypes", cols, seed, STUDY, 1, cache)
            is None
        )

    assert calls == [0, 1]


def test_fit_set_gives_the_algorithm_a_fixed_column_order(monkeypatch):
    seen = []

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        seen.append([column_fingerprint(candidate[c]) for c in candidate.columns])
        return ArmFit(GOOD, "ok", 1.0, None, 0.0, "init")

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    items = _itemsets()

    study_ffs._fit_set(_data(), "kprototypes", items[["c", "a", "b"]], 0, STUDY, 1, {})

    assert seen[0] == sorted(seen[0])


def test_intuitive_candidates_use_reduced_restarts_and_final_refit_uses_full(
    monkeypatch,
):
    script = Script(monkeypatch, {S("a"): 0.9})
    study = dataclasses.replace(STUDY, ffs_restarts=1)

    result = _run(study, algorithm="intuitive")

    assert result.selected == ["a"]
    assert {r for _, r in script.fits[:-1]} == {1}
    assert script.fits[-1] == (S("a"), None)


def test_intuitive_refit_failure_keeps_last_labels(monkeypatch):
    study = dataclasses.replace(STUDY, ffs_restarts=1)
    labels_seen = []

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        if restarts is None:
            return ArmFit(None, "invalid_partition", float("nan"), "x", 0.0, None)
        labels_seen.append(GOOD)
        return ArmFit(GOOD, "ok", 1.0, None, 0.0, "init")

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    monkeypatch.setattr(
        reference_evaluation,
        "balanced_neighbour_purity",
        lambda neighbours, labels: 0.9 if np.array_equal(labels, GOOD) else 0.4,
    )

    result = _run(study, algorithm="intuitive")

    assert result.selected
    assert np.array_equal(result.labels, GOOD)


def test_real_selection_keeps_a_structured_column_and_drops_noise():
    """End to end with K-Prototypes and the real criterion and null test."""

    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1], 30)
    # The embedding is noise; the reference space (graph) holds the true structure.
    numeric = pd.DataFrame({"e0": rng.normal(0, 1, 60), "e1": rng.normal(0, 1, 60)})
    reference = pd.DataFrame(
        {"r0": truth * 3.0 + rng.normal(0, 0.3, 60), "r1": rng.normal(0, 0.3, 60)}
    )
    data = StudyData(
        name="toy_real",
        backbone="dekm",
        numeric=numeric,
        categorical=pd.DataFrame(index=numeric.index),
        labels=truth,
        n_clusters=2,
        reference_df=reference,
        reference_metric="euclidean",
    )
    itemsets = pd.DataFrame({"fp|signal": truth, "fp|noise": rng.integers(0, 2, 60)})
    neighbours = build_neighbour_graph(reference, "euclidean")
    baseline = study_ffs.fit_arm(data, "kprototypes", None, 0, STUDY).labels
    study = dataclasses.replace(STUDY, ffs_null_shuffles=10)

    result = forward_select_itemsets(
        data, "kprototypes", itemsets, 0, study, baseline, neighbours
    )

    assert result.selected == ["fp|signal"]


def test_null_threshold_is_the_95th_percentile_of_mixed_null_scores(monkeypatch):
    # 20 shuffles scoring 0.0, 0.01, ..., 0.19: the 95th percentile is 0.1805.
    scores = iter(np.arange(20) / 100)
    script = Script(monkeypatch, {S("a"): 0.18})
    original = script.fit

    def fit(data, algorithm, candidate, seed, study, restarts=None):
        if "a*" in script.names(candidate):
            script.plan[S("a*")] = next(scores)
        return original(data, algorithm, candidate, seed, study, restarts)

    monkeypatch.setattr(study_ffs, "fit_arm", fit)
    study = dataclasses.replace(STUDY, ffs_null_shuffles=20)

    assert _run(study).selected == []  # 0.18 is not above 0.1805


def test_shuffled_columns_are_deterministic_and_keep_density(monkeypatch):
    shuffled = []

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        for name in candidate.columns:
            if name.endswith(SHUFFLED_SUFFIX):
                shuffled.append(candidate[name].to_numpy().copy())
        return ArmFit(GOOD, "ok", 1.0, None, 0.0, "init")

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    items = _itemsets()
    study = dataclasses.replace(STUDY, ffs_null_shuffles=3)

    for _ in range(2):
        study_ffs._beats_shuffled(
            _data(), "kprototypes", items, [], "a", 1.0, 0, study, NEIGHBOURS, {}
        )

    assert len(shuffled) == 6
    assert all(
        np.array_equal(a, b) for a, b in zip(shuffled[:3], shuffled[3:], strict=True)
    )
    assert all(column.sum() == items["a"].sum() for column in shuffled)
    assert not all(np.array_equal(shuffled[0], other) for other in shuffled[1:3])


def test_intuitive_refit_labels_replace_the_candidate_labels(monkeypatch):
    study = dataclasses.replace(STUDY, ffs_restarts=1)
    refit_labels = np.tile([1, 1, 0, 0], 10)

    def fake_fit(data, algorithm, candidate, seed, study, restarts=None):
        labels = refit_labels if restarts is None else GOOD
        return ArmFit(labels, "ok", 1.0, None, 0.0, "init")

    monkeypatch.setattr(study_ffs, "fit_arm", fake_fit)
    monkeypatch.setattr(
        reference_evaluation,
        "balanced_neighbour_purity",
        lambda neighbours, labels: 0.4 if np.array_equal(labels, OTHER) else 0.9,
    )

    result = _run(study, algorithm="intuitive")

    assert result.selected
    assert np.array_equal(result.labels, refit_labels)


def test_shuffled_fits_are_cached_so_a_resumed_selection_replays_them(monkeypatch):
    study = dataclasses.replace(STUDY, ffs_null_shuffles=3)
    script = Script(monkeypatch, {S("a"): 0.5, S("*", "a"): 0.1})
    cache: study_ffs.FitCache = {}

    study_ffs._beats_shuffled(
        _data(), "kprototypes", _itemsets(), [], "a", 0.5, 0, study, NEIGHBOURS, cache
    )
    n_first = len(script.fits)
    study_ffs._beats_shuffled(
        _data(), "kprototypes", _itemsets(), [], "a", 0.5, 0, study, NEIGHBOURS, cache
    )

    assert n_first == 3
    assert len(script.fits) == n_first
