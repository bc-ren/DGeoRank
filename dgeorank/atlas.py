"""Two-component visual density transfer and shared-edge reranking."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.special import expit, log_softmax, logsumexp

from .density import VIEWS, view_evidence
from .graph import anchor_budget, choose_anchors, path_evidence, rank_rows

VISUAL_DIM = 24
MODES = 2


def standardize(values):
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), 1e-8)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def shared_basis(x, dim, whitening):
    center = x.mean(axis=0)
    centered = x - center
    energy = centered.T @ centered / len(x)
    val, basis = eigh(energy, subset_by_index=(len(energy)-dim, len(energy)-1))
    basis = basis / np.sqrt(np.maximum(val, 1e-8)+max(float(val[-1])*whitening, 1e-8))
    return center, np.ascontiguousarray(basis)


@dataclass(frozen=True)
class VisualMap:
    views: tuple
    transforms: tuple

    @classmethod
    def fit(cls, bank, views):
        return cls(tuple(views), tuple(shared_basis(unit(np.asarray(bank[k], dtype=np.float32)), VISUAL_DIM, .08)
                                      for k in views))

    def encode(self, bank):
        out = [(unit(np.asarray(bank[k], dtype=np.float32))-m) @ b
               for k, (m, b) in zip(self.views, self.transforms, strict=True)]
        return np.ascontiguousarray(np.column_stack(out), dtype=np.float32)


@dataclass(frozen=True)
class Atlas:
    means: np.ndarray
    log_weights: np.ndarray
    variance: np.ndarray

    @property
    def center(self):
        return np.einsum("ck,ckd->cd", np.exp(self.log_weights), self.means)

    def score(self, x):
        """Gaussian-mixture log densities up to a common class-independent term."""
        q = np.asarray(x, dtype=np.float64) / np.sqrt(self.variance)
        m = self.means.reshape(-1, x.shape[1]).astype(np.float64) / np.sqrt(self.variance)
        evidence = q @ m.T - .5*np.einsum("ij,ij->i", m, m)
        return logsumexp(evidence.reshape(len(x), len(self.means), MODES)+self.log_weights, axis=2)


def fit_atlas(z, y, source, novel, gram):
    """Transfer mixture statistics using only images from the source classes."""
    source, novel = np.asarray(source), np.asarray(novel)
    idx = np.searchsorted(source, y)
    if len(y) == 0 or np.any(idx == len(source)) or not np.array_equal(source[idx], y):
        raise ValueError("The mixture fit expects source-class images only")
    count = np.bincount(idx, minlength=len(source))
    if not np.all(count >= 2) or np.intersect1d(source, novel).size:
        raise ValueError("The atlas needs multiple images per source and source-target separation")
    weight = 1. / (len(source)*count[idx])
    center = np.zeros((len(source), z.shape[1]), dtype=np.float64)
    np.add.at(center, idx, z/count[idx, None])
    r = z-center[idx]
    cov = r.T @ (r*weight[:, None])
    _, vec = eigh(cov, subset_by_index=(len(cov)-1, len(cov)-1))
    direction = vec[:, 0]
    direction *= np.copysign(1., direction[np.abs(direction).argmax()])
    mode = (r @ direction >= 0.).astype(np.int64)
    group = idx*MODES+mode
    amount = np.bincount(group, minlength=len(source)*MODES).reshape(len(source), MODES)
    aggregate = np.zeros((len(source)*MODES, z.shape[1]))
    np.add.at(aggregate, group, r)
    aggregate = aggregate.reshape(len(source), MODES, -1)
    fraction = (amount/count[:, None]).mean(axis=0)
    average = (aggregate/count[:, None, None]).mean(axis=0) / np.maximum(fraction[:, None], 1e-8)
    offset = (aggregate+3.*average[None])/(amount[..., None]+3.)
    centered = r-offset[idx, mode]
    v = np.einsum("i,ij,ij->j", weight, centered, centered)
    variance = np.maximum(.76*v+.24*v.mean(), 1e-5)
    modes = center[:, None]+offset
    prior = modes.mean(axis=0)
    d = np.maximum(0., 2.-2.*gram)
    local = d[np.ix_(source, source)]
    span = max(1e-5, float(np.median(local[np.triu_indices(len(source), 1)])))

    def kernel(i, j):
        return .5*gram[np.ix_(i, j)] + .5*np.exp(-d[np.ix_(i, j)]/(2.*span))

    system = kernel(source, source)+.12*np.eye(len(source))
    weights = cho_solve(cho_factor(system, lower=True, check_finite=False), kernel(source, novel), check_finite=False).T
    shapes = (weights @ (modes-prior).reshape(len(source), -1)).reshape(len(novel), MODES, -1)+prior
    logw = np.log((amount+2.)/(count[:, None]+4.))
    average_logw = logw.mean(axis=0)
    log_weights = log_softmax(average_logw+weights @ (logw-average_logw), axis=1)
    return Atlas(shapes.astype(np.float32), log_weights.astype(np.float32), variance.astype(np.float32))


def empirical_atlas(z, labels, classes, covariance):
    """Build two per-class components from real FIT data in the common chart."""
    idx = np.searchsorted(classes, labels)
    count = np.bincount(idx, minlength=len(classes))
    if (count < 2).any() or not np.array_equal(classes[idx],labels):
        raise ValueError("All empirical classes require disjoint FIT observations")
    centers = np.zeros((len(classes),z.shape[1]))
    np.add.at(centers,idx,z/count[idx,None])
    residual = z-centers[idx]
    cov = residual.T @ (residual/(len(classes)*count[idx,None]))
    _, vec = eigh(cov,subset_by_index=(len(cov)-1,len(cov)-1))
    sign = np.copysign(1.,vec[np.abs(vec).argmax(),0])
    mode = (sign*residual @ vec[:,0] >= 0).astype(np.int64)
    group = 2*idx+mode
    amount = np.bincount(group,minlength=2*len(classes)).reshape(-1,2)
    agg = np.zeros((2*len(classes),z.shape[1]))
    np.add.at(agg,group,residual)
    agg = agg.reshape(len(classes),2,-1)
    share = (amount/count[:,None]).mean(axis=0)
    offset = (agg/count[:,None,None]).mean(axis=0)/np.maximum(share[:,None],1e-8)
    modes = centers[:,None]+(agg+3*offset[None])/(amount[...,None]+3)
    logp = np.log((amount+2.)/(count[:,None]+4.))
    return Atlas(modes.astype(np.float32),logp.astype(np.float32),covariance)


def ridge_transfer(bank, labels, descriptors, seen, unseen, visual_ridge, semantic_ridge):
    normalized = unit(np.asarray(descriptors, dtype=np.float64))
    rooted = unit(np.sqrt(np.maximum(descriptors, 0.0)))
    cosine_seen = .50 * (normalized[seen] @ normalized[seen].T + rooted[seen] @ rooted[seen].T)
    cosine_unseen = .50 * (normalized[seen] @ normalized[unseen].T + rooted[seen] @ rooted[unseen].T)
    distance_seen = np.maximum(0.0, 2.0 - 2.0 * cosine_seen)
    distance_unseen = np.maximum(0.0, 2.0 - 2.0 * cosine_unseen)
    span = max(1e-4, float(np.median(distance_seen[np.triu_indices(len(seen), 1)])))
    kernel_seen = .25 * (1.0 + cosine_seen) + .50 * np.exp(-distance_seen / (2.0 * span))
    kernel_unseen = .25 * (1.0 + cosine_unseen) + .50 * np.exp(-distance_unseen / (2.0 * span))
    transfer = cho_solve(cho_factor(kernel_seen + semantic_ridge * np.eye(len(seen)), lower=True,
                                    check_finite=False), kernel_unseen, check_finite=False)
    index = np.searchsorted(seen, labels)
    count = np.bincount(index, minlength=len(seen))
    mass = 1.0 / (len(seen) * count[index])
    matrices = []
    for view in VIEWS:
        x = unit(np.asarray(bank[view], dtype=np.float64))
        means = np.zeros((len(seen), x.shape[1]))
        np.add.at(means, index, x / count[index, None])
        center = means.mean(axis=0)
        centered = x - center
        covariance = centered.T @ (centered * mass[:, None])
        scale = np.trace(covariance) / len(covariance)
        system = covariance + (visual_ridge * scale + 1e-10) * np.eye(len(covariance))
        mean = (means - center).T @ transfer
        direction = cho_solve(cho_factor(system, lower=True, check_finite=False), mean, check_finite=False)
        norm = np.sqrt(np.maximum(np.einsum("ij,ij->j", mean, direction), 1e-16))
        matrices.append((center, direction / norm))
    return tuple(matrices)


@dataclass(frozen=True)
class AtlasModel:
    chart: VisualMap
    known: Atlas
    novel: Atlas
    ridge: tuple

    @classmethod
    def fit(cls, bank, labels, descriptors, seen, unseen, options):
        chart = VisualMap.fit(bank, VIEWS)
        points = chart.encode(bank)
        attrs = np.asarray(descriptors, dtype=np.float64)
        vectors = np.c_[np.sqrt(.45) * unit(attrs), np.sqrt(.55) * unit(np.sqrt(np.maximum(attrs, 0.)))]
        mixture = fit_atlas(points, labels, seen, unseen, vectors @ vectors.T)
        known = empirical_atlas(points, labels, seen, mixture.variance)
        ridge = ridge_transfer(bank, labels, descriptors, seen, unseen, options.visual_ridge, options.semantic_ridge)
        return cls(chart, known, mixture, ridge)

    def evidence(self, bank, spaces, densities, unseen, options):
        views, _ = view_evidence(bank, spaces, densities, options.span, atlas_order=True)
        fixed = standardize(sum(weight * x[:, unseen] for weight, x in zip(options.view_weights, views, strict=True)))
        if options.ridge_weight:
            responses = (
                standardize((unit(np.asarray(bank[view], dtype=np.float64)) - center) @ direction)
                for view, (center, direction) in zip(VIEWS, self.ridge, strict=True)
            )
            discriminative = standardize(sum(weight * response
                for weight, response in zip(options.view_weights, responses, strict=True)))
            fixed = (1. - options.ridge_weight) * fixed + options.ridge_weight * discriminative
        points = self.chart.encode(bank)
        novel = self.novel.score(points)
        known = self.known.score(points)
        domain = logsumexp(known, axis=1) - logsumexp(novel, axis=1) - np.log(known.shape[1] / novel.shape[1])
        unary = options.image_weight * fixed + (1. - options.image_weight) * standardize(novel)
        return unary, domain, novel


def refine(graph, primary, evidence, geometry, options):
    unary, domain, typical = evidence
    if options.edge_reliability:
        graph = graph.copy()
        row, col = graph.nonzero()
        support = .20 + .80 * expit(-domain / 6.)
        graph.data *= support[row] * support[col]
    count = anchor_budget(*unary.shape, geometry.atlas_fraction)
    seeds = choose_anchors(unary, typical, graph, count, preference=.70, diverse=True)
    paths = rank_rows(path_evidence(graph, seeds, exponent=1.5))
    guide = rank_rows(.35 * rank_rows(unary) + .65 * paths)
    reference = rank_rows(primary)
    difference = guide - reference
    if not options.shortlist:
        return (reference + geometry.atlas_weight * difference).argmax(1)
    eligible = np.argsort(-reference, axis=1, kind="stable")[:, :options.shortlist]
    score = (np.take_along_axis(reference, eligible, axis=1)
             + geometry.atlas_weight * np.take_along_axis(difference, eligible, axis=1))
    return np.where(score == score.max(1, keepdims=True), eligible, reference.shape[1]).min(1)
