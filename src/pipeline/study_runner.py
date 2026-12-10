"""Run one (dataset, algorithm) group of the FP-Max study and write long-format CSV.

Every FP-Max grid setting is its own arm on every report seed; nothing is selected
from the grid, so the whole distribution of outcomes is reported.
"""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline.clustering import labels_hash
from pipeline.external_metrics import compute_external_metrics
from pipeline.reference_evaluation import (
    ReferenceSpace,
    build_neighbour_graph,
    build_reference_distance,
    neighbour_purity_score,
    score_internal,
)
from pipeline.study_arms import ALGORITHMS, STATUS_OK, ArmFit, fit_arm
from pipeline.study_config import StudyConfig
from pipeline.study_data import StudyData
from pipeline.study_ffs import FitCache, forward_select_itemsets
from pipeline.study_fit_cache import PersistentFitCache
from pipeline.study_itemsets import (
    STATUS_TOO_MANY,
    FpmaxSetting,
    ItemsetBlock,
    build_itemset_block,
)

STUDY_COLUMNS = (
    "dataset",
    "backbone",
    "algorithm",
    "arm",
    "seed",
    "strategy",
    "n_bins",
    "min_support",
    "n_itemsets",
    "itemset_signature",
    "n_selected",
    "status",
    "error",
    "acc",
    "nmi",
    "ari",
    "ref_silhouette",
    "ref_purity",
    "ref_davies_bouldin",
    "ref_calinski_harabasz",
    "ffs_candidates",
    "fit_seconds",
    "labels_hash",
)
STATUS_SKIPPED_AFTER_TOO_MANY = "skipped_after_too_many_itemsets"
STATUS_BASELINE_UNAVAILABLE = "baseline_unavailable"
STATUS_FFS_BASELINE_INVALID = "ffs_baseline_invalid"


def build_grid_blocks(
    data: StudyData,
    study: StudyConfig,
) -> dict[FpmaxSetting, ItemsetBlock]:
    """Mine every grid setting once, in grid order.

    Supports run high to low for each (strategy, bins) pair. Once a setting exceeds
    the itemset cap, lower supports are not mined (their count and mining time only
    grow) and are recorded with status ``skipped_after_too_many_itemsets``. Data with
    no numeric attributes uses a single (strategy, bins) pair.
    """

    blocks: dict[FpmaxSetting, ItemsetBlock] = {}
    # Binning only affects numeric attributes; without any, every strategy and bin
    # count mines identical itemsets, so only the first pair is kept.
    has_numeric = data.numeric.shape[1] > 0
    strategies = study.fpmax_strategies if has_numeric else study.fpmax_strategies[:1]
    bin_counts = study.fpmax_n_bins if has_numeric else study.fpmax_n_bins[:1]
    for strategy in strategies:
        for n_bins in bin_counts:
            skipping = False
            for support in study.fpmax_min_supports:
                setting = FpmaxSetting(strategy, n_bins, support)
                if skipping:
                    blocks[setting] = ItemsetBlock(
                        pd.DataFrame(index=range(data.n_rows)),
                        STATUS_SKIPPED_AFTER_TOO_MANY,
                        0,
                    )
                    continue
                block = build_itemset_block(data, setting, study.max_itemsets)
                blocks[setting] = block
                skipping = block.status == STATUS_TOO_MANY
    return blocks


def itemset_signature(block: ItemsetBlock) -> str:
    """Short hash of the itemset columns' names and values.

    Names alone are not enough: the same itemset name over another binning marks
    other rows, and such blocks must not be taken for identical ones.
    """

    digest = hashlib.sha256()
    for name in sorted(block.columns.columns):
        digest.update(name.encode("utf-8") + b"|")
        digest.update(np.packbits(block.columns[name].to_numpy(dtype=bool)).tobytes())
    return digest.hexdigest()[:12]


def _evaluate(
    data: StudyData,
    reference: ReferenceSpace,
    neighbours: np.ndarray,
    labels: np.ndarray | None,
) -> dict:
    """External metrics (only when true labels exist) and reference-space scores.

    ``ref_purity`` is the label-free criterion FFS optimises and the summary uses to
    pick a grid setting; ``neighbours`` is its fixed reference-space neighbour graph.
    """

    if labels is None:
        return {}
    scores = score_internal(reference, labels)
    values = {
        "ref_silhouette": scores.silhouette,
        "ref_purity": neighbour_purity_score(neighbours, labels, data.n_clusters),
        "ref_davies_bouldin": scores.davies_bouldin,
        "ref_calinski_harabasz": scores.calinski_harabasz,
        "labels_hash": labels_hash(labels),
    }
    if data.labels is not None:
        external = compute_external_metrics(
            data.labels,
            labels,
            n_clusters=data.n_clusters,
            allow_missing_clusters=True,
        )
        values.update(acc=external.acc, nmi=external.nmi, ari=external.ari)
    return values


def _row(
    data: StudyData,
    algorithm: str,
    arm: str,
    seed: int | None,
    status: str,
    *,
    setting: FpmaxSetting | None = None,
    **values,
) -> dict:
    row = dict.fromkeys(STUDY_COLUMNS, np.nan)
    row.update(
        dataset=data.name,
        backbone=data.backbone,
        algorithm=algorithm,
        arm=arm,
        seed=seed,
        status=status,
        error="",
    )
    if setting is not None:
        row.update(
            strategy=setting.strategy,
            n_bins=setting.n_bins,
            min_support=setting.min_support,
        )
    row.update(values)
    return row


def _fit_row(
    data: StudyData,
    reference: ReferenceSpace,
    neighbours: np.ndarray,
    algorithm: str,
    arm: str,
    seed: int,
    fit: ArmFit,
    *,
    setting: FpmaxSetting | None = None,
    **values,
) -> dict:
    return _row(
        data,
        algorithm,
        arm,
        seed,
        fit.status,
        setting=setting,
        error=fit.error or "",
        fit_seconds=fit.fit_seconds,
        **_evaluate(data, reference, neighbours, fit.labels),
        **values,
    )


def _labels_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}.labels.npz"


def _write_outputs(
    rows: list[dict],
    saved_labels: dict[str, np.ndarray],
    out_dir: Path,
    stem: str,
) -> Path:
    """Write labels, then the CSV, each through a temporary file and a rename.

    The CSV is written last, so every row it holds has its labels on disk even if
    the process stops between the two writes.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = _labels_path(out_dir, stem)
    labels_tmp = labels_path.with_name(f"{labels_path.stem}.tmp.npz")
    np.savez_compressed(labels_tmp, **saved_labels)
    labels_tmp.replace(labels_path)
    csv_path = out_dir / f"{stem}.csv"
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    pd.DataFrame(rows, columns=list(STUDY_COLUMNS)).to_csv(csv_tmp, index=False)
    csv_tmp.replace(csv_path)
    return csv_path


def row_setting(row: dict) -> FpmaxSetting | None:
    """The FP-Max setting a result row was fitted with (``None`` for the baseline)."""

    if pd.isna(row["strategy"]):
        return None
    return FpmaxSetting(
        str(row["strategy"]), int(row["n_bins"]), float(row["min_support"])
    )


def label_key(row: dict) -> str:
    """Name under which a result row's labels are stored in the ``.labels.npz``."""

    setting = row_setting(row)
    if setting is None:
        return f"{row['arm']}__{int(row['seed'])}"
    return f"{row['arm']}__{_setting_key(setting)}__{int(row['seed'])}"


def _has_labels(row: dict) -> bool:
    return not pd.isna(row["seed"]) and not pd.isna(row["labels_hash"])


def _load_partial(
    out_dir: Path,
    stem: str,
    data: StudyData,
    algorithm: str,
    seeds: tuple[int, ...],
    ffs: bool,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Rows and labels of an unfinished earlier run of this group, to resume from.

    A setting is kept only when every one of its scored rows has its labels; the
    ``none`` stage only when every report seed has a row and not every fit failed
    (a systemic failure is retried). With ``ffs``, a setting saved without its
    fpmax_ffs rows (by a ``ffs=False`` run) is also redone.
    """

    csv_path = out_dir / f"{stem}.csv"
    labels_path = _labels_path(out_dir, stem)
    if not csv_path.exists() or not labels_path.exists():
        return [], {}
    frame = pd.read_csv(csv_path, dtype={"seed": "Int64", "n_bins": "Int64"})
    frame["error"] = frame["error"].fillna("")
    if not frame.empty and (
        set(frame["dataset"]) != {data.name} or set(frame["algorithm"]) != {algorithm}
    ):
        msg = f"{csv_path} belongs to another dataset or algorithm; remove it."
        raise ValueError(msg)
    rows = [
        {key: (np.nan if value is pd.NA else value) for key, value in row.items()}
        for row in frame.to_dict("records")
    ]
    with np.load(labels_path, allow_pickle=False) as archive:
        labels = {key: archive[key] for key in archive.files}

    none_rows = [row for row in rows if row["arm"] == "none"]
    if (
        {int(row["seed"]) for row in none_rows} != set(seeds)
        or all(row["status"] == "error" for row in none_rows)
        or any(_has_labels(row) and label_key(row) not in labels for row in none_rows)
    ):
        return [], {}
    incomplete = {
        row_setting(row)
        for row in rows
        if row["arm"] != "none" and _has_labels(row) and label_key(row) not in labels
    }
    if ffs:
        with_ffs = {row_setting(row) for row in rows if row["arm"] == "fpmax_ffs"}
        incomplete |= {
            row_setting(row)
            for row in rows
            if row["arm"] == "fpmax"
            and not pd.isna(row["seed"])
            and row_setting(row) not in with_ffs
        }
    kept = [row for row in rows if row_setting(row) not in incomplete]
    keys = {label_key(row) for row in kept if _has_labels(row)}
    return kept, {key: value for key, value in labels.items() if key in keys}


def done_marker_path(csv_path: Path) -> Path:
    """Marker file written when a group finished; a bare CSV may be partial."""

    return csv_path.with_suffix(".done")


def shard_suffix(seeds: tuple[int, ...]) -> str:
    """File-name suffix identifying a seed shard."""

    return "__seeds-" + "-".join(str(seed) for seed in seeds)


def _setting_key(setting: FpmaxSetting) -> str:
    return f"{setting.strategy}-{setting.n_bins}-{setting.min_support}"


def _fit_fingerprint(data: StudyData, study: StudyConfig) -> str:
    """What the saved selection fits depend on besides their key.

    The data and every option that changes a fit; not the grid, so a shard restricted
    to some bins or supports can resume the fits of the run it continues.
    """

    return repr(
        (
            data.name,
            data.n_rows,
            study.ffs_restarts,
            study.ffs_null_shuffles,
            study.kprototypes_init_methods,
            study.intuitive,
        )
    )


def _log(message: str) -> None:
    """One timestamped progress line, flushed so a log file shows it at once."""

    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def _run_setting(
    data: StudyData,
    algorithm: str,
    study: StudyConfig,
    reference: ReferenceSpace,
    setting: FpmaxSetting,
    block: ItemsetBlock,
    none_fits: dict[int, ArmFit],
    rows: list[dict],
    saved_labels: dict[str, np.ndarray],
    ffs: bool,
    neighbours: np.ndarray,
    fit_cache: FitCache,
) -> None:
    """Add the fpmax (and, with ``ffs``, fpmax_ffs) rows of one grid setting.

    ``neighbours`` is the fixed neighbour graph of the label-free criterion;
    ``fit_cache`` holds the selection fits shared by settings.
    """

    key = _setting_key(setting)
    shared = {
        "setting": setting,
        "n_itemsets": block.n_itemsets,
        "itemset_signature": itemset_signature(block),
    }
    for seed in study.report_seeds:
        fit = fit_arm(data, algorithm, block.columns, seed, study)
        rows.append(
            _fit_row(
                data, reference, neighbours, algorithm, "fpmax", seed, fit, **shared
            )
        )
        if fit.labels is not None:
            saved_labels[f"fpmax__{key}__{seed}"] = fit.labels
        if not ffs:
            continue

        baseline = none_fits[seed]
        if baseline.labels is None:
            rows.append(
                _row(
                    data,
                    algorithm,
                    "fpmax_ffs",
                    seed,
                    STATUS_BASELINE_UNAVAILABLE,
                    **shared,
                )
            )
            continue
        selection = forward_select_itemsets(
            data,
            algorithm,
            block.columns,
            seed,
            study,
            baseline.labels,
            neighbours=neighbours,
            cache=fit_cache,
        )
        ffs_fit = ArmFit(
            labels=selection.labels,
            status=(
                STATUS_OK if selection.baseline_valid else STATUS_FFS_BASELINE_INVALID
            ),
            cost=float("nan"),
            error=None,
            fit_seconds=float("nan"),
            init=None,
        )
        rows.append(
            _fit_row(
                data,
                reference,
                neighbours,
                algorithm,
                "fpmax_ffs",
                seed,
                ffs_fit,
                n_selected=len(selection.selected),
                ffs_candidates=selection.n_candidates_evaluated,
                **shared,
            )
        )
        saved_labels[f"fpmax_ffs__{key}__{seed}"] = selection.labels


def _reuse_identical_setting(
    setting: FpmaxSetting,
    signature: str,
    rows: list[dict],
    saved_labels: dict[str, np.ndarray],
) -> bool:
    """Copy the rows of an earlier setting that mined the same itemsets.

    The same itemset columns give the same fits, so a setting whose
    ``itemset_signature`` was already fitted (in this run or a resumed one) is not
    fitted again: its fpmax and fpmax_ffs rows and labels are copied under its own
    strategy, bins and support. A source with a failed fit is not reused, so the
    failure is retried. Returns whether the rows were copied.
    """

    source = next(
        (
            row_setting(row)
            for row in rows
            if row["arm"] == "fpmax"
            and row.get("itemset_signature") == signature
            and row_setting(row) not in (None, setting)
        ),
        None,
    )
    if source is None:
        return False
    source_rows = [
        row for row in rows if row["arm"] != "none" and row_setting(row) == source
    ]
    if any(row["status"] == "error" for row in source_rows):
        return False
    for row in source_rows:
        copy = {
            **row,
            "strategy": setting.strategy,
            "n_bins": setting.n_bins,
            "min_support": setting.min_support,
        }
        rows.append(copy)
        if _has_labels(row):
            saved_labels[label_key(copy)] = saved_labels[label_key(row)]
    return True


def _setting_summary(rows: list[dict], setting: FpmaxSetting) -> str:
    """Progress-log scores of one setting's rows: one bracket per arm and seed."""

    parts = []
    for row in rows:
        if row_setting(row) != setting or pd.isna(row["seed"]):
            continue
        label = f"{row['arm']} s{int(row['seed'])}"
        if row["status"] != STATUS_OK:
            parts.append(f"[{label}: {row['status']}]")
            continue
        scores = [
            f"{name}={row[key]:.4f}"
            for name, key in (("ACC", "acc"), ("NMI", "nmi"), ("Pur", "ref_purity"))
            if not pd.isna(row[key])
        ]
        if row["arm"] == "fpmax_ffs":
            scores.append(f"kept {int(row['n_selected'])}")
        parts.append(f"[{label}: {', '.join(scores)}]")
    return "".join(f" {part}" for part in parts)


def run_group(
    data: StudyData,
    algorithm: str,
    study: StudyConfig,
    out_dir: Path,
    stem_suffix: str = "",
    ffs: bool = True,
    none_only: bool = False,
) -> Path:
    """Run every arm on every report seed and write the CSV plus a labels archive.

    With ``none_only`` just the ``none`` baseline is fitted and no completion marker
    is written, so a later full run in the same directory still mines and fits the
    grid (it reuses the saved baseline).

    ``stem_suffix`` distinguishes the files of seed shards of one (dataset, algorithm).
    The seedless status rows of settings without itemsets repeat in every shard; the
    results loader drops those duplicates.

    Arms: ``none`` (no itemsets) and, per grid setting, ``fpmax`` (all itemsets) and
    ``fpmax_ffs`` (forward-selected itemsets; skipped when ``ffs`` is False).
    ``kmeans`` only has ``none``. A setting
    that mined nothing, too much, or was skipped gets one seedless row with its
    status. Files are rewritten after each stage so a later failure keeps earlier rows,
    and a rerun of an unfinished group resumes after its last saved setting.
    """

    if algorithm not in ALGORITHMS:
        msg = f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}."
        raise ValueError(msg)
    reference = build_reference_distance(
        data.reference_df,
        metric=data.reference_metric,
    )
    neighbours = build_neighbour_graph(data.reference_df, data.reference_metric)
    out_dir = Path(out_dir)
    stem = f"{data.name}__{algorithm}{stem_suffix}"
    rows, saved_labels = _load_partial(
        out_dir, stem, data, algorithm, study.report_seeds, ffs
    )
    done_settings = {row_setting(row) for row in rows} - {None}
    _log(f"Start {stem}: {data.n_rows} rows, seeds {list(study.report_seeds)}")
    if rows:
        _log(f"Resuming {stem}: {len(done_settings)} grid settings already done.")

    none_fits: dict[int, ArmFit] = {}
    if rows:
        for row in rows:
            if row["arm"] == "none":
                seed = int(row["seed"])
                none_fits[seed] = ArmFit(
                    labels=saved_labels.get(f"none__{seed}"),
                    status=str(row["status"]),
                    cost=float("nan"),
                    error=row["error"] or None,
                    fit_seconds=float(row["fit_seconds"]),
                    init=None,
                )
    else:
        for seed in study.report_seeds:
            fit = fit_arm(data, algorithm, None, seed, study)
            none_fits[seed] = fit
            rows.append(
                _fit_row(data, reference, neighbours, algorithm, "none", seed, fit)
            )
            if fit.labels is not None:
                saved_labels[f"none__{seed}"] = fit.labels
        _write_outputs(rows, saved_labels, out_dir, stem)
        _log(f"Baseline (no itemsets) done: {[r['status'] for r in rows]}")

    if algorithm != "kmeans" and not none_only:
        fit_cache = PersistentFitCache(
            out_dir / f"{stem}.fitcache", _fit_fingerprint(data, study)
        )
        started = perf_counter()
        blocks = build_grid_blocks(data, study)
        n_ok = sum(block.status == "ok" for block in blocks.values())
        _log(
            f"Mined {len(blocks)} settings in {perf_counter() - started:.0f}s: "
            f"{n_ok} with itemsets"
        )
        for index, (setting, block) in enumerate(blocks.items(), start=1):
            if setting in done_settings:
                continue
            progress = f"[{index}/{len(blocks)}] {_setting_key(setting)}"
            if block.status != "ok":
                _log(f"{progress}: {block.status}")
                rows.append(
                    _row(
                        data,
                        algorithm,
                        "fpmax",
                        None,
                        block.status,
                        setting=setting,
                        n_itemsets=block.n_itemsets,
                    )
                )
                continue
            started = perf_counter()
            if _reuse_identical_setting(
                setting, itemset_signature(block), rows, saved_labels
            ):
                _write_outputs(rows, saved_labels, out_dir, stem)
                _log(
                    f"{progress}: same itemsets as an earlier setting, reused"
                    f"{_setting_summary(rows, setting)}"
                )
                continue
            _run_setting(
                data,
                algorithm,
                study,
                reference,
                setting,
                block,
                none_fits,
                rows,
                saved_labels,
                ffs,
                neighbours,
                fit_cache,
            )
            _write_outputs(rows, saved_labels, out_dir, stem)
            fit_cache.discard_saved()  # the setting is saved; its fits are redundant
            _log(
                f"{progress}: ok, {block.n_itemsets} itemsets, "
                f"{perf_counter() - started:.0f}s{_setting_summary(rows, setting)}"
            )

    shutil.rmtree(out_dir / f"{stem}.fitcache", ignore_errors=True)
    csv_path = _write_outputs(rows, saved_labels, out_dir, stem)
    none_rows = [r for r in rows if r["arm"] == "none"]
    if none_rows and all(r["status"] == "error" for r in none_rows):
        # Every baseline fit failed: a systemic problem (config or code), not data.
        msg = f"All {algorithm} fits on {data.name} failed: {none_rows[0]['error']}"
        raise RuntimeError(msg)
    # The CSV is rewritten after every stage, so only this marker proves completion.
    if not none_only:
        done_marker_path(csv_path).write_text("done", encoding="utf-8")
    _log(f"Done {stem}")
    return csv_path
