"""Fixed reference-space scoring for clustering results.

Every method (with or without FP-Max) is scored in the same distance space, built
once from the dataset's original attributes. The space never contains a method's own
FP-Max columns, so scores are comparable across methods and cannot be inflated by
adding features that mirror the clustering.
"""

from dataclasses import dataclass

import gower
import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from pipeline.clustering import is_valid_partition

REFERENCE_METRICS = ("gower", "cosine", "euclidean")
EMBEDDING_DIMENSIONS = 10
# Neighbour graph of the forward-selection criterion: 10 neighbours, and cosine data
# (tf-idf) reduced to 100 LSA dimensions, as validated offline on saved study labels.
NEIGHBOUR_COUNT = 10
GRAPH_DIMENSIONS = 100
GRAPH_SVD_SEED = 0


@dataclass(frozen=True)
class ReferenceSpace:
    """Pairwise distances, a Euclidean embedding and the rows they describe."""

    distance: np.ndarray
    embedding: np.ndarray
    row_index: np.ndarray
    n_rows: int


@dataclass(frozen=True)
class InternalScores:
    """Label-free quality scores in the reference space (nan if invalid)."""

    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float


def _classical_mds(distance: np.ndarray, n_components: int) -> np.ndarray:
    """Embed a distance matrix with classical (Torgerson) multidimensional scaling."""

    # Double centering by row and column means (no n x n centering matrices) and
    # only the top eigenpairs, so a few thousand rows or more stay cheap in memory.
    gram = np.square(distance)
    gram -= gram.mean(axis=0, keepdims=True)
    gram -= gram.mean(axis=1, keepdims=True)
    gram *= -0.5
    values, vectors = eigsh(gram, k=n_components, which="LA")
    order = np.argsort(values)[::-1]
    top_values = np.clip(values[order], 0.0, None)
    return vectors[:, order] * np.sqrt(top_values)


def gower_distance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Gower distances for mixed numeric and text columns."""

    # gower cannot interpret pandas' extension string dtype; plain object works.
    text_columns = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    prepared = df.reset_index(drop=True).astype(
        {column: object for column in text_columns}
    )
    return np.asarray(gower.gower_matrix(prepared), dtype=float)


def build_reference_distance(
    df: pd.DataFrame,
    max_rows: int | None = None,
    random_state: int = 0,
    metric: str = "gower",
) -> ReferenceSpace:
    """Build the reference space, subsampling rows above ``max_rows`` (default: all).

    ``metric="gower"`` handles mixed columns; ``"cosine"`` needs a numeric frame
    (tf-idf rows) and ignores row scale; ``"euclidean"`` is the K-Means distance
    for an all-numeric frame.
    """

    if metric not in REFERENCE_METRICS:
        msg = f"metric must be one of {REFERENCE_METRICS}, got {metric!r}."
        raise ValueError(msg)
    n_rows = len(df)
    if max_rows is not None and n_rows > max_rows:
        rng = np.random.default_rng(random_state)
        row_index = np.sort(rng.choice(n_rows, size=max_rows, replace=False))
    else:
        row_index = np.arange(n_rows)
    sample = df.iloc[row_index].reset_index(drop=True)
    if metric == "cosine":
        distance = np.asarray(cosine_distances(sample.to_numpy(dtype=float)))
        np.fill_diagonal(distance, 0.0)
    elif metric == "euclidean":
        distance = np.asarray(euclidean_distances(sample.to_numpy(dtype=float)))
        np.fill_diagonal(distance, 0.0)
    else:
        distance = gower_distance_matrix(sample)
    embedding = _classical_mds(distance, min(EMBEDDING_DIMENSIONS, len(sample) - 1))
    return ReferenceSpace(
        distance=distance,
        embedding=embedding,
        row_index=row_index,
        n_rows=n_rows,
    )


def score_internal(space: ReferenceSpace, labels: np.ndarray) -> InternalScores:
    """Score a labelling of all rows; invalid partitions give nan for every score."""

    labels = np.asarray(labels)
    if len(labels) != space.n_rows:
        msg = f"labels must cover all {space.n_rows} rows, got {len(labels)}."
        raise ValueError(msg)
    sample_labels = labels[space.row_index]
    # Cluster count comes from the full labelling: a cluster lost by subsampling
    # must make the score nan, not silently score a smaller partition.
    n_clusters = len(np.unique(labels))
    if n_clusters < 2 or not is_valid_partition(sample_labels, n_clusters):
        return InternalScores(np.nan, np.nan, np.nan)
    return InternalScores(
        silhouette=float(
            silhouette_score(space.distance, sample_labels, metric="precomputed")
        ),
        davies_bouldin=float(davies_bouldin_score(space.embedding, sample_labels)),
        calinski_harabasz=float(
            calinski_harabasz_score(space.embedding, sample_labels)
        ),
    )


def pairwise_ari_stability(label_sets: list[np.ndarray]) -> float:
    """Mean adjusted Rand index over all pairs of labellings."""

    if len(label_sets) < 2:
        msg = "At least two labellings are required."
        raise ValueError(msg)
    scores = [
        adjusted_rand_score(label_sets[i], label_sets[j])
        for i in range(len(label_sets))
        for j in range(i + 1, len(label_sets))
    ]
    return float(np.mean(scores))


def build_neighbour_graph(
    df: pd.DataFrame,
    metric: str,
    n_neighbors: int = NEIGHBOUR_COUNT,
) -> np.ndarray:
    """Indices of every row's nearest neighbours in the fixed reference space.

    The graph is built once from the original attributes and never contains a
    method's FP-Max columns. ``cosine`` rows are L2-normalised and, above
    ``GRAPH_DIMENSIONS`` columns, reduced by truncated SVD (LSA) and normalised
    again; ``euclidean`` uses the columns as they are; ``gower`` uses Gower
    distances. A row is never its own neighbour. Returns an ``(n, k)`` int array
    with ``k = min(n_neighbors, n - 1)``.
    """

    if metric not in REFERENCE_METRICS:
        msg = f"metric must be one of {REFERENCE_METRICS}, got {metric!r}."
        raise ValueError(msg)
    n_rows = len(df)
    if n_rows < 2:
        msg = "A neighbour graph needs at least two rows."
        raise ValueError(msg)
    k = min(n_neighbors, n_rows - 1)
    if metric == "gower":
        model = NearestNeighbors(n_neighbors=k, metric="precomputed")
        model.fit(gower_distance_matrix(df))
    else:
        values = df.to_numpy(dtype=float)
        if metric == "cosine":
            values = normalize(values)
            if values.shape[1] > GRAPH_DIMENSIONS:
                svd = TruncatedSVD(GRAPH_DIMENSIONS, random_state=GRAPH_SVD_SEED)
                values = normalize(svd.fit_transform(values))
        model = NearestNeighbors(n_neighbors=k).fit(values)
    # Querying the fitted rows themselves (X=None) leaves each row out of its list.
    return model.kneighbors(return_distance=False)


def balanced_neighbour_purity(neighbours: np.ndarray, labels: np.ndarray) -> float:
    """Mean over clusters of the share of a row's neighbours in the row's cluster.

    Each row scores the fraction of its neighbours (from ``build_neighbour_graph``)
    that carry its own label; rows are averaged within each cluster and clusters are
    averaged with equal weight, so large clusters do not dominate. Higher is better,
    in [0, 1]. Labels are cluster assignments, never true classes.
    """

    labels = np.asarray(labels)
    if len(labels) != len(neighbours):
        msg = f"labels must cover all {len(neighbours)} rows, got {len(labels)}."
        raise ValueError(msg)
    same = (labels[neighbours] == labels[:, None]).mean(axis=1)
    return float(np.mean([same[labels == c].mean() for c in np.unique(labels)]))


def neighbour_purity_score(
    neighbours: np.ndarray, labels: np.ndarray, n_clusters: int
) -> float:
    """Balanced neighbour purity; nan if a cluster is empty or a singleton.

    A partition with fewer clusters scores higher by construction (one cluster scores
    1.0), so only valid ``n_clusters`` partitions are scored.
    """

    if not is_valid_partition(labels, n_clusters):
        return float("nan")
    return balanced_neighbour_purity(neighbours, labels)
