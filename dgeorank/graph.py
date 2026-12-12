from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax
from scipy.stats import rankdata

from . import defaults

GRAPH_VIEWS = ("patch", "cls_late")
NEIGHBORS = defaults.NEIGHBORS
TEMPERATURE = defaults.TEMPERATURE


def class_weights(y):
    ids, c, n = np.unique(y, return_inverse=True, return_counts=True)
    return 1 / (len(ids) * n[c])


@dataclass(frozen=True)
class GraphSpace:
    center: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, features, labels):
        x = np.asarray(features, dtype=np.float64)
        mass = class_weights(labels)
        center = mass @ x
        centered = x - center
        covariance = centered.T @ (centered * mass[:, None])
        width = min(defaults.GRAPH_DIMENSION, x.shape[1])
        values, axes = eigh(covariance, subset_by_index=(x.shape[1] - width, x.shape[1] - 1), check_finite=False)
        values, axes = values[::-1], axes[:, ::-1]
        scale = max(defaults.GRAPH_FLOOR, values.mean())
        spectrum = np.maximum(values, 0) / scale + defaults.GRAPH_SPECTRAL_OFFSET
        projection = axes / np.power(spectrum, defaults.GRAPH_SPECTRAL_EXPONENT)
        z = centered @ projection
        projection /= max(defaults.GRAPH_FLOOR, np.sqrt(mass @ np.square(z).sum(1) / width))
        return cls(center, projection)

    def project(self, features):
        return (features - self.center) @ self.projection


def graph_coordinates(bank, spaces):
    blocks = []
    for name in sorted(spaces):
        projected = spaces[name].project(bank[name])
        weight = np.sqrt((1 / len(spaces)) / projected.shape[1])
        blocks.append(projected * weight)
    return np.ascontiguousarray(np.column_stack(blocks), dtype=np.float32)


def neighbors(x, reference, k, identical=False):
    if not 0 < k < len(reference) or identical and len(x) != len(reference):
        raise ValueError("Invalid number of neighbors or self-query")
    dist = np.empty((len(x), k), dtype=np.float32)
    index = np.empty((len(x), k), dtype=np.int32)
    rnorm = np.einsum("ij,ij->i", reference, reference)
    for start in range(0, len(x), 192):
        end = min(start + 192, len(x))
        rows = x[start:end]
        ranked = rows @ reference.T
        ranked *= -2
        ranked += rnorm + np.square(rows).sum(1)[:, None]
        if identical:
            ranked[np.arange(len(rows)), np.arange(start, end)] = np.inf
        near = np.argpartition(ranked, k - 1, axis=1)[:, :k]
        scored = np.take_along_axis(ranked, near, axis=1)
        order = np.lexsort((near, scored), axis=1)
        index[start:end] = np.take_along_axis(near, order, axis=1)
        dist[start:end] = np.maximum(np.take_along_axis(scored, order, axis=1), defaults.GRAPH_FLOOR)
    return index, dist


def graph_from_neighbors(index, distance, count, mutual=False):
    if not 0 < count <= distance.shape[1] or index.shape != distance.shape:
        raise ValueError("Invalid row-aligned kNN results")
    near = index[:, :count]
    sigma = np.sqrt(distance[:, count - 1])
    weight = np.exp(-distance[:, :count] / np.maximum(sigma[:, None] * sigma[near], defaults.GRAPH_FLOOR))
    rows = np.repeat(np.arange(len(index)), count)
    graph = csr_matrix((weight.reshape(-1), (rows, near.reshape(-1))), shape=(len(index), len(index)))
    result = graph.minimum(graph.T) if mutual else graph.maximum(graph.T)
    result.eliminate_zeros()
    return result.astype(np.float64)


def diffuse(graph, base, strength, anchor=None, tolerance=defaults.DIFFUSION_TOLERANCE):
    if strength < 0:
        raise ValueError("Expected nonnegative graph strength")
    signal = np.asarray(base, dtype=np.float64)
    if strength == 0:
        return signal.copy()
    degree = np.asarray(graph.sum(1)).ravel()
    scale = strength / max(defaults.GRAPH_FLOOR, degree.mean())
    pin = np.ones(len(degree)) if anchor is None else np.asarray(anchor, dtype=np.float64)
    if pin.shape != degree.shape or (pin <= 0).any():
        raise ValueError("Each image node needs positive anchoring")
    inverse = 1 / (pin + scale * degree)
    datum = (inverse * pin)[:, None] * signal
    multiplier = (inverse * scale)[:, None]
    value = signal
    for _ in range(defaults.DIFFUSION_MAX_ITERATIONS):
        next_value = datum + multiplier * (graph @ value)
        change = np.max(np.abs(next_value - value))
        value = next_value
        if change <= tolerance:
            break
    else:
        raise RuntimeError("Graph inference did not converge")
    return value


def conditional_seen(index, distance, labels, seen):
    label = np.searchsorted(seen, labels[index])
    width = distance[:, [-1]] - distance[:, [0]]
    bandwidth = np.maximum(width * defaults.SEEN_VOTE_BANDWIDTH_FRACTION, defaults.SEEN_VOTE_BANDWIDTH_FLOOR)
    weight = softmax(-(distance - distance[:, [0]]) / bandwidth, axis=1)
    p = np.zeros((len(index), len(seen)))
    np.add.at(p, (np.arange(len(index))[:, None], label), weight)
    return p


def margin(probability):
    top = np.partition(probability, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def confidence_ranks(raw, density, preference):
    if raw.shape != density.shape or raw.shape[1] < 2:
        raise ValueError("Anchor evidence needs at least two aligned candidates")
    ordered = np.partition(raw, -2, axis=1)[:, -2:]
    competitor = np.where(raw == ordered[:, [1]], ordered[:, [0]], ordered[:, [1]])
    margin = raw - competitor
    likelihood = rankdata(density, axis=0) / len(raw)
    difference = rankdata(margin, axis=0) / len(raw)
    merit = (1 - preference) * likelihood + preference * difference
    return merit, margin


def choose_anchors(raw, density, graph, count, preference, diverse):
    if len(raw) <= count or not 0 <= preference <= 1:
        raise ValueError("Invalid anchor count or margin preference")
    merit, margin = confidence_ranks(raw, density, preference)
    all_anchors = []
    for c in range(raw.shape[1]):
        priority = merit[:, c] + np.where(margin[:, c] >= 0, defaults.ANCHOR_LEADING_BONUS, 0.0)
        order = np.argsort(-priority, kind="stable")
        restricted = np.zeros(len(raw), dtype=bool)
        anchor = []
        for node in order:
            if not restricted[node]:
                anchor.append(node)
                if len(anchor) == count:
                    break
                if diverse:
                    points = graph.indices[graph.indptr[node] : graph.indptr[node + 1]]
                    restricted[points] = True
        all_anchors.append(np.asarray(anchor, dtype=np.int32))
    return all_anchors


def path_evidence(graph, anchors, exponent):
    if exponent <= 0:
        raise ValueError("Positive edge-cost exponent expected")
    distance = graph.copy().astype(np.float64)
    distance.data = np.power(np.maximum(-np.log(distance.data), defaults.PATH_COST_FLOOR), exponent)
    length = np.column_stack([dijkstra(distance, directed=False, indices=a, min_only=True) for a in anchors])
    finite = np.isfinite(length)
    farthest = np.where(finite, length, 0).max(1)[:, None]
    length = np.where(finite, length, farthest + defaults.UNREACHABLE_PATH_OFFSET)
    return -np.log1p(length)


def rank_rows(value):
    center = value - value.mean(1, keepdims=True)
    return center / np.maximum(center.std(1, keepdims=True), defaults.ROW_STD_FLOOR)


def fuse(raw, path, weight):
    if not 0 <= weight <= 1 or raw.shape != path.shape:
        raise ValueError("Requires aligned unary and path scores with a convex blend")
    return (1 - weight) * rank_rows(raw) + weight * rank_rows(path)


def anchor_budget(n_images, n_candidates, fraction):
    return min(defaults.ANCHOR_CAP, max(1, int(np.ceil(fraction * n_images / n_candidates))))


def smooth_once(graph, probability):
    degree = np.asarray(graph.sum(1)).ravel()
    return np.divide(graph @ probability, degree[:, None],
                     out=probability.copy(), where=degree[:, None] > 0)
