from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.special import expit, log_softmax, logsumexp

from . import defaults
from .density import VIEWS, view_evidence
from .graph import anchor_budget, choose_anchors, path_evidence, rank_rows

VISUAL_DIM = defaults.ATLAS_VISUAL_DIMENSION
MODES = defaults.ATLAS_MODES


def standardize(values):
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), defaults.ROW_STD_FLOOR)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def shared_basis(x, dim, whitening):
    center = x.mean(axis=0)
    centered = x - center
    energy = centered.T @ centered / len(x)
    val, basis = eigh(energy, subset_by_index=(len(energy)-dim, len(energy)-1))
    floor = defaults.ATLAS_EIGENVALUE_FLOOR
    basis = basis / np.sqrt(np.maximum(val, floor) + max(float(val[-1]) * whitening, floor))
    return center, np.ascontiguousarray(basis)


@dataclass(frozen=True)
class VisualMap:
    views: tuple
    transforms: tuple

    @classmethod
    def fit(cls, bank, views):
        return cls(tuple(views), tuple(shared_basis(unit(np.asarray(bank[k], dtype=np.float32)), VISUAL_DIM, defaults.ATLAS_WHITENING)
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
        q = np.asarray(x, dtype=np.float64) / np.sqrt(self.variance)
        m = self.means.reshape(-1, x.shape[1]).astype(np.float64) / np.sqrt(self.variance)
        evidence = q @ m.T - .5*np.einsum("ij,ij->i", m, m)
        return logsumexp(evidence.reshape(len(x), len(self.means), MODES)+self.log_weights, axis=2)


def fit_atlas(z, y, source, novel, gram):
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
    prior_count = defaults.ATLAS_MEAN_PSEUDOCOUNT
    offset = (aggregate + prior_count * average[None]) / (amount[..., None] + prior_count)
    centered = r-offset[idx, mode]
    v = np.einsum("i,ij,ij->j", weight, centered, centered)
    empirical_weight, mean_weight = defaults.ATLAS_VARIANCE_WEIGHTS
    variance = np.maximum(empirical_weight * v + mean_weight * v.mean(), defaults.ATLAS_VARIANCE_FLOOR)
    modes = center[:, None]+offset
    prior = modes.mean(axis=0)
    d = np.maximum(0., 2.-2.*gram)
    local = d[np.ix_(source, source)]
    span = max(1e-5, float(np.median(local[np.triu_indices(len(source), 1)])))

    def kernel(i, j):
        return .5*gram[np.ix_(i, j)] + .5*np.exp(-d[np.ix_(i, j)]/(2.*span))

    system = kernel(source, source) + defaults.ATLAS_MIXTURE_TRANSFER_RIDGE * np.eye(len(source))
    weights = cho_solve(cho_factor(system, lower=True, check_finite=False), kernel(source, novel), check_finite=False).T
    shapes = (weights @ (modes-prior).reshape(len(source), -1)).reshape(len(novel), MODES, -1)+prior
    prior_mass = defaults.ATLAS_WEIGHT_PSEUDOCOUNT
    logw = np.log((amount + prior_mass) / (count[:, None] + MODES * prior_mass))
    average_logw = logw.mean(axis=0)
    log_weights = log_softmax(average_logw+weights @ (logw-average_logw), axis=1)
    return Atlas(shapes.astype(np.float32), log_weights.astype(np.float32), variance.astype(np.float32))


def empirical_atlas(z, labels, classes, covariance):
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
    group = MODES * idx + mode
    amount = np.bincount(group, minlength=MODES * len(classes)).reshape(-1, MODES)
    agg = np.zeros((MODES * len(classes), z.shape[1]))
    np.add.at(agg,group,residual)
    agg = agg.reshape(len(classes), MODES, -1)
    share = (amount/count[:,None]).mean(axis=0)
    offset = (agg/count[:,None,None]).mean(axis=0)/np.maximum(share[:,None],1e-8)
    prior_count = defaults.ATLAS_MEAN_PSEUDOCOUNT
    modes = centers[:, None] + (agg + prior_count * offset[None]) / (amount[..., None] + prior_count)
    prior_mass = defaults.ATLAS_WEIGHT_PSEUDOCOUNT
    logp = np.log((amount + prior_mass) / (count[:, None] + MODES * prior_mass))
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
        raw_weight, root_weight = defaults.CLS_DESCRIPTOR_WEIGHTS
        vectors = np.c_[np.sqrt(raw_weight) * unit(attrs),
                        np.sqrt(root_weight) * unit(np.sqrt(np.maximum(attrs, 0.)))]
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
        support_floor, support_span = defaults.ATLAS_EDGE_RELIABILITY_WEIGHTS
        support = support_floor + support_span * expit(-domain / defaults.ATLAS_DOMAIN_TEMPERATURE)
        graph.data *= support[row] * support[col]
    count = anchor_budget(*unary.shape, geometry.atlas_fraction)
    seeds = choose_anchors(unary, typical, graph, count, preference=defaults.ANCHOR_MARGIN_WEIGHT, diverse=True)
    paths = rank_rows(path_evidence(graph, seeds, exponent=defaults.PATH_EXPONENT))
    unary_weight, path_weight = defaults.ATLAS_GUIDE_WEIGHTS
    guide = rank_rows(unary_weight * rank_rows(unary) + path_weight * paths)
    reference = rank_rows(primary)
    difference = guide - reference
    if not options.shortlist:
        return (reference + geometry.atlas_weight * difference).argmax(1)
    eligible = np.argsort(-reference, axis=1, kind="stable")[:, :options.shortlist]
    score = (np.take_along_axis(reference, eligible, axis=1)
             + geometry.atlas_weight * np.take_along_axis(difference, eligible, axis=1))
    return np.where(score == score.max(1, keepdims=True), eligible, reference.shape[1]).min(1)
