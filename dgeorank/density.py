import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import rankdata

from . import defaults
from .graph import rank_rows

VIEWS = ("foreground_patch", "cls_late", "foreground_residual")
DENSITY_WEIGHTS = defaults.DENSITY_WEIGHTS
SOURCE = Path(__file__).with_name("quantile_warp.c")
NORMAL_GRID = np.array(defaults.NORMAL_KNOTS)
QUADRATURE = np.diff(np.r_[0.0, ndtr((NORMAL_GRID[:-1] + NORMAL_GRID[1:]) / 2), 1.0])


def unit_rows(values):
    values = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Expected finite, nonzero input rows")
    return values / norm


@dataclass(frozen=True)
class Geometry:
    shrinkage: float = 0.5
    dimension: int = defaults.FISHER_DIMENSION
    normalize: bool = False


@dataclass(frozen=True)
class VisualSpace:
    center: np.ndarray
    projection: np.ndarray
    normalize: bool
    class_means: np.ndarray
    counts: np.ndarray

    @classmethod
    def fit(cls, features, labels, geometry):
        x = unit_rows(features) if geometry.normalize else np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(labels) or not np.isfinite(x).all():
            raise ValueError("Invalid training visual features")
        classes, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if len(classes) < 2 or np.min(counts) < 2:
            raise ValueError("Within-class scatter needs two images per training class")
        means = np.zeros((len(classes), x.shape[1]))
        np.add.at(means, ids, x)
        means /= counts[:, None]
        center = means.mean(0)
        residual = x - means[ids]
        weight = 1 / (len(classes) * (counts[ids] - 1))
        within = residual.T @ (residual * weight[:, None])
        values, axes = eigh(within, check_finite=False)
        scale = float(np.mean(values))
        if not np.isfinite(scale) or scale <= 0 or not 0 < geometry.shrinkage <= 1:
            raise ValueError("Invalid covariance scale or shrinkage")
        shrunk = (1 - geometry.shrinkage) * np.maximum(values, 0) + geometry.shrinkage * scale
        whiten = axes / np.sqrt(shrunk)
        class_whitened = (means - center) @ whiten
        _, _, vt = svd(class_whitened, full_matrices=False, check_finite=False)
        dim = min(geometry.dimension, len(classes) - 1, x.shape[1])
        if dim < 1:
            raise ValueError("Invalid visual projection dimension")
        projection = whiten @ vt[:dim].T
        return cls(center, projection, geometry.normalize, (means - center) @ projection, counts)

    def transform(self, features):
        x = unit_rows(features) if self.normalize else np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Invalid query visual features")
        return (x - self.center) @ self.projection


def sem_kernel(a, profile):
    original = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    if profile == "hellinger":
        root = np.sqrt(np.maximum(a, 0))
        transformed = root / np.maximum(np.linalg.norm(root, axis=1, keepdims=True), 1e-8)
        raw_weight, root_weight = defaults.CLS_DESCRIPTOR_WEIGHTS
        return raw_weight * (original @ original.T) + root_weight * (transformed @ transformed.T)
    return original @ original.T


def regression(grids, counts, all_cosines, seen):
    n, d, q = grids.shape
    scale = np.square(grids.mean(2) - grids.mean((0, 2))).mean()
    cov = np.clip(all_cosines[np.ix_(seen, seen)], -1, 1)
    distance = np.maximum(0, 2 - 2 * cov)
    median = max(float(np.median(distance[np.triu_indices(n, 1)])), 1e-8)
    targets = grids.reshape(n, d * q)
    quadrature = np.tile(QUADRATURE, d)
    best = None
    radial_weight = defaults.DENSITY_KERNEL_RADIAL_WEIGHT
    angular_scale = (1 - radial_weight) / 2
    for band in defaults.BANDWIDTH_MULTIPLIERS:
        length = median * band
        kernel = angular_scale * (1 + cov) + radial_weight * np.exp(-distance / (2 * length))
        for signal in defaults.SIGNAL_MULTIPLIERS:
            k_signal = max(1e-8, scale * signal)
            for noise in defaults.NOISE_MULTIPLIERS:
                matrix = k_signal * kernel + np.diag(scale * noise + 1 / counts)
                factors = cho_factor(matrix, lower=True, check_finite=False)
                inverse = cho_solve(factors, np.eye(n), check_finite=False)
                inv_ones = inverse.sum(1)
                center = (inv_ones @ targets) / inv_ones.sum()
                alpha = inverse @ (targets - center)
                prec = inverse.diagonal() - np.square(inv_ones) / inv_ones.sum()
                cost = float(np.mean((np.square(alpha) @ quadrature) / (prec * d) - np.log(prec)))
                if best is None or cost < best[0]:
                    best = cost, center, alpha, k_signal, length
    cost, center, alpha, signal, length = best
    cosine = np.clip(all_cosines[:, seen], -1, 1)
    kernel = angular_scale * (1 + cosine) + radial_weight * np.exp(-np.maximum(0, 2 - 2 * cosine) / (2 * length))
    predicted = (center + (signal * kernel) @ alpha).reshape(-1, d, q)
    predicted[seen] = grids
    return predicted, cost


def monotone(grids):
    slope = np.diff(grids, axis=-1) / np.diff(NORMAL_GRID)
    slope = np.maximum(slope, defaults.QUANTILE_MIN_SLOPE)
    added = np.cumsum(slope * np.diff(NORMAL_GRID), axis=-1)
    new = np.concatenate((np.zeros_like(grids[..., :1]), added), axis=-1)
    new += ((grids - new) @ QUADRATURE)[..., None]
    return new


@lru_cache(maxsize=1)
def warp_function():
    with TemporaryDirectory(prefix="dgeorank-quantile-") as tmp:
        mac = sys.platform == "darwin"
        output = Path(tmp) / ("warp.dylib" if mac else "warp.so")
        link = ["-dynamiclib"] if mac else ["-fPIC", "-shared"]
        subprocess.run(["cc", "-O3", "-ffp-contract=off", "-std=c99", *link, str(SOURCE), "-o", str(output)], check=True)
        lib = ctypes.CDLL(str(output))
    f = lib.warp_sorted
    d = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_size_t] * 3 + [d, i, d, d, d, d, d, d]
    f.restype = None
    return f


@dataclass(frozen=True)
class Distribution:
    grids: np.ndarray
    precision: np.ndarray
    covariance: np.ndarray
    loo: float

    @classmethod
    def fit(cls, x, y, descriptors, profile, dispersion):
        seen, amounts = np.unique(y, return_counts=True)
        points, ranks = [], []
        for category in seen:
            cluster = x[y == category]
            q = np.quantile(cluster, ndtr(NORMAL_GRID), axis=0).T
            q += (cluster.mean(0) - q @ QUADRATURE)[:, None]
            points.append(q)
            transformed = ndtri(rankdata(cluster, axis=0) / (len(cluster) + 1))
            ranks.append((transformed.T @ transformed) / len(transformed))
        points = np.asarray(points)
        empirical = np.mean(ranks, axis=0)
        empirical /= np.sqrt(np.diag(empirical)[:, None] * np.diag(empirical)[None, :])
        empirical_weight, identity_weight = defaults.COPULA_WEIGHTS
        correlation = empirical_weight * empirical + identity_weight * np.eye(x.shape[1])
        precision = solve(correlation, np.eye(len(correlation)), assume_a="pos", check_finite=False)
        predicted, loo = regression(points, amounts, sem_kernel(descriptors, profile), seen)
        distribution = monotone(predicted)
        stage = distribution @ QUADRATURE
        shared = (points - (points @ QUADRATURE)[..., None]).mean(0)
        result = stage[..., None] + dispersion * (distribution - stage[..., None]) + (1 - dispersion) * shared
        return cls(monotone(result), precision, correlation, loo)

    def score(self, features):
        if features.ndim != 2 or features.shape[1] != self.grids.shape[1]:
            raise ValueError("Feature coordinates do not match the fitted density")
        order = np.ascontiguousarray(np.argsort(features.T, axis=1), dtype=np.int64)
        samples = np.ascontiguousarray(np.take_along_axis(features.T, order, axis=1), dtype=np.float64)
        grids = np.ascontiguousarray(self.grids, dtype=np.float64)
        slopes = np.diff(grids, axis=-1) / np.diff(NORMAL_GRID)
        log_slopes = np.log(slopes)
        n_class, d, knots = grids.shape
        n = len(features)
        warp = warp_function()
        z = np.empty_like(samples)
        jacobian = np.zeros(n)
        log_likelihood = np.empty((n, n_class))
        radii = np.empty_like(log_likelihood)
        log_det = 2 * np.log(np.diag(np.linalg.cholesky(self.covariance))).sum()
        const = -0.5 * (d * np.log(2 * np.pi) + log_det)
        for c in range(n_class):
            jacobian.fill(0)
            warp(n, d, knots, samples, order, grids[c], NORMAL_GRID, slopes[c], log_slopes[c], z, jacobian)
            square = np.einsum("ij,ij->j", self.precision @ z, z)
            log_likelihood[:, c] = const - 0.5 * square - jacobian
            radii[:, c] = square
        return log_likelihood, radii


def matched_gaussian_grids(grids):
    knots = NORMAL_GRID
    boundary = np.r_[-np.inf, knots[1:-1], np.inf]
    phi = np.exp(-0.5 * np.square(boundary)) / np.sqrt(2 * np.pi)
    boundary_phi = np.where(np.isfinite(boundary), boundary, 0.0) * phi
    p0 = np.diff(ndtr(boundary))
    p1 = -np.diff(phi)
    p2 = p0 - np.diff(boundary_phi)
    slope = np.diff(grids, axis=-1) / np.diff(knots)
    offset = grids[..., :-1] - slope * knots[:-1]
    mean = np.sum(slope * p1 + offset * p0, axis=-1)
    moment2 = np.sum(np.square(slope) * p2 + 2 * slope * offset * p1 + np.square(offset) * p0, axis=-1)
    deviation = np.sqrt(np.maximum(moment2 - np.square(mean), defaults.MOMENT_VARIANCE_FLOOR))
    return mean[..., None] + deviation[..., None] * knots


def fit_densities(bank, labels, descriptors):
    spaces = {}
    distributions = {}
    for view, profile in zip(VIEWS, ("base", "hellinger", "base"), strict=True):
        space = VisualSpace.fit(bank[view], labels, Geometry(shrinkage=defaults.FISHER_SHRINKAGE))
        distributions[view] = Distribution.fit(
            space.transform(bank[view]), labels, descriptors, profile, defaults.CLASS_SHAPE_WEIGHT
        )
        spaces[view] = space
    return spaces, distributions


def gaussian_marginals(distributions):
    return {view: replace(density, grids=matched_gaussian_grids(density.grids))
            for view, density in distributions.items()}


def view_evidence(bank, spaces, distributions, span, *, atlas_order=False):
    scores, typicality = [], []
    low_weight, central_weight, high_weight = defaults.DENSITY_SCALE_WEIGHTS
    scales = tuple(base ** span for base in defaults.DENSITY_SCALE_BASES)
    for index, view in enumerate(VIEWS):
        x = spaces[view].transform(bank[view])
        model = distributions[view]
        log_density, radius = model.score(x)
        central = log_density + np.log(central_weight)
        low, high = (
            model.score(x / scale)[0] + np.log(weight) - x.shape[1] * np.log(scale)
            for scale, weight in zip(scales, (low_weight, high_weight), strict=True)
        )
        terms = (central, low, high) if atlas_order else (low, central, high)
        mixture = logsumexp(np.stack(terms), axis=0)
        score = rank_rows(mixture)
        if index == 2:
            likelihood_weight, radius_weight = defaults.RESIDUAL_EVIDENCE_WEIGHTS
            score = likelihood_weight * score + radius_weight * rank_rows(-radius)
        scores.append(score)
        typicality.append(mixture / x.shape[1])
    return np.stack(scores), np.stack(typicality)


def aggregate_views(values):
    return sum(weight * view for weight, view in zip(DENSITY_WEIGHTS, values, strict=True))
