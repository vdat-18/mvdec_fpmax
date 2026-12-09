"""Uniform input for the FP-Max study: one object for every backbone."""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.clustering import minmax_scale_block
from pipeline.public_artifacts import load_public_artifact
from pipeline.public_data import TWENTY_NEWS_SKLEARN_SOURCE, load_dekm_public_dataset
from pipeline.study_config import dekm_study_name

BACKBONES = ("raw", "dekm", "tfidf")


@dataclass(frozen=True)
class StudyData:
    """Numeric and categorical blocks, optional labels and the reference data.

    ``numeric`` is min-max scaled to [0, 1] for tabular data and kept unscaled for
    DEKM embeddings (DEKM clusters the raw embedding). ``categorical`` holds the
    original categorical attributes as strings; either may have zero columns.
    ``labels`` are true labels used only for external evaluation. ``reference_df``
    holds the original attributes that define the fixed scoring space, which never
    contains a method's own FP-Max columns. All frames use the index ``0..n-1``.
    """

    name: str
    backbone: str
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    labels: np.ndarray | None
    n_clusters: int
    reference_df: pd.DataFrame
    reference_metric: str

    @property
    def n_rows(self) -> int:
        """Number of objects."""

        return len(self.numeric)


def _scaled_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.shape[1] == 0:
        return frame.reset_index(drop=True)
    return minmax_scale_block(frame.reset_index(drop=True))


def load_uci_study_data(key: str, data_dir: Path) -> StudyData:
    """Load one paper UCI table from the sandbox manifest."""

    data_dir = Path(data_dir)
    with (data_dir / "manifest.json").open(encoding="utf-8") as file:
        manifest = {row["key"]: row for row in json.load(file)}
    if key not in manifest:
        msg = f"Dataset {key!r} is missing from {data_dir / 'manifest.json'}."
        raise ValueError(msg)
    meta = manifest[key]
    frame = pd.read_csv(data_dir / Path(meta["processed_csv"].replace("\\", "/")))
    numeric = _scaled_numeric(frame[meta["numeric_cols"]])
    categorical = frame[meta["categorical_cols"]].astype(str).reset_index(drop=True)
    reference_df = pd.concat([numeric, categorical], axis=1)
    return StudyData(
        name=key,
        backbone="raw",
        numeric=numeric,
        categorical=categorical,
        labels=frame[meta["target_col"]].astype(str).to_numpy(),
        n_clusters=int(meta["n_clusters"]),
        reference_df=reference_df,
        reference_metric="gower",
    )


def load_application_frame(csv_path: Path, scaling: str) -> pd.DataFrame:
    """Read an application CSV and scale its columns.

    ``minmax`` maps each column to [0, 1], ``zscore`` standardizes each column on
    these rows (a constant column becomes 0.0) and ``none`` keeps the stored values.
    """

    frame = pd.read_csv(csv_path).astype(float).reset_index(drop=True)
    if scaling == "minmax":
        return _scaled_numeric(frame)
    if scaling == "zscore":
        std = frame.std(ddof=0).replace(0.0, 1.0)
        return (frame - frame.mean()) / std
    if scaling == "none":
        return frame
    msg = f"Unknown application scaling {scaling!r}."
    raise ValueError(msg)


def load_application_study_data(
    name: str,
    csv_path: Path,
    n_clusters: int,
    scaling: str,
) -> StudyData:
    """Load an unlabeled numeric application dataset.

    It is scored with Euclidean distances on its scaled original columns, the
    distance the K-Means baseline uses, so the baseline is never disadvantaged.
    """

    numeric = load_application_frame(csv_path, scaling)
    return StudyData(
        name=name,
        backbone="raw",
        numeric=numeric,
        categorical=pd.DataFrame(index=numeric.index),
        labels=None,
        n_clusters=int(n_clusters),
        reference_df=numeric,
        reference_metric="euclidean",
    )


DEKM_BUNDLE_KEYS = (
    "embedding",
    "reference",
    "labels",
    "row_index",
    "dataset",
    "n_clusters",
    "source_sha256",
    "embedding_seed",
)


def write_dekm_study_bundle(
    artifact_path: Path,
    dataset_name: str,
    dataset_root: Path,
    out_path: Path,
    n_rows: int,
    row_seed: int = 0,
    twenty_news_source: str = TWENTY_NEWS_SKLEARN_SOURCE,
) -> Path:
    """Save the study rows of one DEKM or MvDEC run as a self-contained ``.npz``.

    A DEKM artifact contributes its ``embedding``; an MvDEC artifact contributes
    its fused embedding ``h_fused`` (Eq. 4), so both backbones share one format.
    The backbone is trained on every row; the study clusters a fixed sample of ``n_rows``
    rows drawn with ``row_seed`` and without labels, so every embedding seed and
    every arm sees the same objects. The bundle holds those rows' embedding, their
    tf-idf vectors (the fixed cosine scoring space) and their true labels, so the
    study needs neither the text sources nor pickles on the machine that runs it.
    """

    artifact = load_public_artifact(Path(artifact_path))
    embedding, embedding_seed = artifact_embedding(artifact, artifact_path)
    dataset = load_dekm_public_dataset(
        dataset_name,
        Path(dataset_root),
        twenty_news_source=twenty_news_source,
    )
    if artifact.get("source_sha256") != dataset.source_sha256:
        msg = "DEKM artifact was not produced from the loaded dataset source."
        raise ValueError(msg)
    n_total = len(dataset.y)
    if len(embedding) != n_total:
        msg = (
            f"DEKM artifact rows ({len(embedding)}) do not match the dataset "
            f"({n_total})."
        )
        raise ValueError(msg)
    true_labels = artifact.get("true_labels")
    if true_labels is not None and not np.array_equal(true_labels, dataset.y):
        msg = "MvDEC artifact labels are not in the dataset's row order."
        raise ValueError(msg)
    if not 1 <= n_rows <= n_total:
        msg = f"n_rows must lie in [1, {n_total}], got {n_rows}."
        raise ValueError(msg)
    rows = np.sort(
        np.random.default_rng(row_seed).choice(n_total, size=n_rows, replace=False)
    )
    reference = dataset.X[rows]
    if hasattr(reference, "toarray"):
        reference = reference.toarray()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embedding=embedding[rows],
        reference=np.asarray(reference, dtype=np.float32),
        labels=np.asarray(dataset.y)[rows],
        row_index=rows,
        dataset=np.array(dataset.spec.name),
        n_clusters=np.array(int(dataset.spec.n_clusters)),
        source_sha256=np.array(str(dataset.source_sha256)),
        embedding_seed=np.array(embedding_seed),
    )
    return out_path


def write_study_bundle_like(
    artifact_path: Path, reference_bundle: Path, out_path: Path
) -> Path:
    """Save an artifact's embedding on the rows of an existing study bundle.

    The new bundle keeps the reference bundle's rows, tf-idf scoring space and
    labels, so two backbones trained on the same source are scored on identical
    objects without reloading the text source. The artifact must come from the
    same source (``source_sha256``) as the reference bundle.
    """

    artifact = load_public_artifact(Path(artifact_path))
    embedding, embedding_seed = artifact_embedding(artifact, artifact_path)
    with np.load(Path(reference_bundle), allow_pickle=False) as bundle:
        values = {key: bundle[key] for key in DEKM_BUNDLE_KEYS}
    if artifact.get("source_sha256") != str(values["source_sha256"]):
        msg = f"Artifact source differs from the reference bundle {reference_bundle}."
        raise ValueError(msg)
    rows = values["row_index"]
    true_labels = artifact.get("true_labels")
    if true_labels is not None and not np.array_equal(
        np.asarray(true_labels)[rows], values["labels"]
    ):
        msg = "Artifact labels do not match the reference bundle's rows."
        raise ValueError(msg)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        **{**values, "embedding": embedding[rows], "embedding_seed": np.array(embedding_seed)},
    )
    return out_path


def artifact_embedding(artifact: object, path: Path) -> tuple[np.ndarray, int]:
    """Embedding and seed of a DEKM (``embedding``) or MvDEC (``h_fused``) artifact."""

    if isinstance(artifact, dict) and "embedding" in artifact:
        seed = artifact.get("random_seed")
        embedding = artifact["embedding"]
    elif isinstance(artifact, dict) and "h_fused" in artifact:
        seed = artifact.get("config", {}).get("seed")
        embedding = artifact["h_fused"]
    else:
        msg = f"Artifact has no DEKM or MvDEC embedding: {path}."
        raise ValueError(msg)
    return np.asarray(embedding, dtype=np.float32), int(seed if seed is not None else -1)


def load_dekm_study_bundle(path: Path, n_rows: int | None = None) -> StudyData:
    """Load a bundle written by ``write_dekm_study_bundle`` (cosine scoring space).

    The embedding is kept unscaled, as DEKM itself clusters it.
    """

    with np.load(Path(path), allow_pickle=False) as bundle:
        missing = sorted(set(DEKM_BUNDLE_KEYS) - set(bundle.files))
        if missing:
            msg = f"DEKM study bundle {path} lacks {missing}."
            raise ValueError(msg)
        values = {key: bundle[key] for key in DEKM_BUNDLE_KEYS}
    embedding = values["embedding"]
    n = len(embedding)
    if len(values["reference"]) != n or len(values["labels"]) != n:
        msg = f"DEKM study bundle {path} has inconsistent row counts."
        raise ValueError(msg)
    if n_rows is not None and n != n_rows:
        msg = f"DEKM study bundle {path} has {n} rows, the config expects {n_rows}."
        raise ValueError(msg)
    numeric = pd.DataFrame(np.asarray(embedding, dtype=float))
    numeric.columns = [f"emb_{index}" for index in range(numeric.shape[1])]
    return StudyData(
        name=dekm_study_name(str(values["dataset"])),
        backbone="dekm",
        numeric=numeric,
        categorical=pd.DataFrame(index=numeric.index),
        labels=np.asarray(values["labels"]),
        n_clusters=int(values["n_clusters"]),
        reference_df=pd.DataFrame(np.asarray(values["reference"], dtype=float)),
        reference_metric="cosine",
    )


APPLICATION_BUNDLE_KEYS = (
    "embedding",
    "reference",
    "reference_columns",
    "dataset",
    "n_clusters",
    "source_sha256",
    "embedding_seed",
)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_application_dekm_bundle(
    out_path: Path,
    dataset: str,
    embedding: np.ndarray,
    reference: pd.DataFrame,
    n_clusters: int,
    source_sha256: str,
    embedding_seed: int,
) -> Path:
    """Save one DEKM run on an application dataset as a self-contained ``.npz``.

    Every row is kept. ``reference`` is the scaled table DEKM was trained on; it is
    the Euclidean scoring space, shared by every arm of that dataset.
    """

    embedding = np.asarray(embedding, dtype=np.float32)
    if embedding.ndim != 2 or len(embedding) != len(reference):
        msg = "The embedding must have one row per reference row."
        raise ValueError(msg)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embedding=embedding,
        reference=reference.to_numpy(dtype=np.float64),
        reference_columns=np.array([str(column) for column in reference.columns]),
        dataset=np.array(dataset),
        n_clusters=np.array(int(n_clusters)),
        source_sha256=np.array(source_sha256),
        embedding_seed=np.array(int(embedding_seed)),
    )
    return out_path


def load_application_dekm_bundle(path: Path) -> StudyData:
    """Load a bundle written by ``write_application_dekm_bundle`` (no labels)."""

    with np.load(Path(path), allow_pickle=False) as bundle:
        missing = sorted(set(APPLICATION_BUNDLE_KEYS) - set(bundle.files))
        if missing:
            msg = f"DEKM application bundle {path} lacks {missing}."
            raise ValueError(msg)
        values = {key: bundle[key] for key in APPLICATION_BUNDLE_KEYS}
    numeric = pd.DataFrame(np.asarray(values["embedding"], dtype=float))
    numeric.columns = [f"emb_{index}" for index in range(numeric.shape[1])]
    reference = pd.DataFrame(
        np.asarray(values["reference"], dtype=float),
        columns=[str(column) for column in values["reference_columns"]],
    )
    if len(reference) != len(numeric):
        msg = f"DEKM application bundle {path} has inconsistent row counts."
        raise ValueError(msg)
    return StudyData(
        name=dekm_study_name(str(values["dataset"])),
        backbone="dekm",
        numeric=numeric,
        categorical=pd.DataFrame(index=numeric.index),
        labels=None,
        n_clusters=int(values["n_clusters"]),
        reference_df=reference,
        reference_metric="euclidean",
    )


def canonical_row_order(reference: np.ndarray) -> np.ndarray:
    """Indices that sort rows by a hash of their content.

    Image bundles list the images in a different order for every embedding seed.
    ``labels[canonical_row_order(reference)]`` puts the labels of any seed into the
    same order, so labellings of different seeds can be compared row by row.
    """

    rows = np.ascontiguousarray(reference)
    digests = np.array([hashlib.sha1(row.tobytes()).digest() for row in rows])
    return np.argsort(digests, kind="stable")


def tfidf_backbone(data: StudyData) -> StudyData:
    """The same DEKM study rows, clustered on their tf-idf vectors instead.

    This is the traditional K-Means baseline of the DEKM paper: identical rows,
    labels and scoring space, with the DEKM embedding replaced by the input it
    was learned from.
    """

    if data.backbone != "dekm":
        msg = f"tfidf_backbone needs DEKM study rows, got backbone {data.backbone!r}."
        raise ValueError(msg)
    numeric = data.reference_df.copy()
    numeric.columns = [f"tfidf_{index}" for index in range(numeric.shape[1])]
    return dataclasses.replace(
        data,
        name=data.name.replace("dekm_", "tfidf_", 1),
        backbone="tfidf",
        numeric=numeric,
    )
