from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from . import defaults
from .graph import GRAPH_VIEWS, TEMPERATURE, class_weights, margin, rank_rows

RADII = tuple(rank - 1 for rank in defaults.DENSITY_PROBE_RANKS)


@dataclass(frozen=True)
class GroupOdds:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, blocks, reg=0.08):
        score, target, weight = [], [], []
        for features, y, seen, sw, uw in blocks:
            s_true = np.isin(y, seen)
            good = (sw == y) | (uw == y)
            mass = np.zeros(len(y))
            for side in (s_true, ~s_true):
                mass[side] = 0.5 * class_weights(y[side])
            score.append(features)
            target.append(s_true.astype(np.float64))
            weight.append(mass * (good + defaults.GATE_CORRECTNESS_SMOOTHING) / len(blocks))
        x, y, w = map(np.concatenate, (score, target, weight))
        w = w / w.sum()
        if not (0 < w @ y < 1):
            raise ValueError("Group calibration requires examples in both groups")
        center = w @ x
        scale = np.maximum(np.sqrt(w @ np.square(x - center)), defaults.GATE_STD_FLOOR)
        z = np.c_[(x - center) / scale, np.ones(len(x))]

        def objective(b):
            values = z @ b
            v = b.copy()
            v[-1] = 0
            loss = w @ (np.logaddexp(0, values) - y * values) + reg * 0.5 * (v @ v)
            gradient = z.T @ (w * (expit(values) - y)) + reg * v
            return float(loss), gradient

        fit = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Group odds optimizer failed: {fit.message}")
        return cls(center, scale, fit.x)

    def log_odds(self, features):
        return (features - self.center) / self.scale @ self.coefficients[:-1] + self.coefficients[-1]


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)


def centroid_features(bank):
    blocks = [unit(np.asarray(bank[key], dtype=np.float32)) for key in GRAPH_VIEWS]
    return np.ascontiguousarray(np.column_stack(blocks) / np.sqrt(np.float32(len(blocks))))


def fit_centroids(bank, labels, seen):
    features = centroid_features(bank)
    means = np.zeros((len(seen), features.shape[1]), dtype=features.dtype)
    np.add.at(means, np.searchsorted(seen, labels), features)
    return unit(means)


def nominations(features, centroids, seen, prior):
    cosine = features @ centroids.T
    score = rank_rows(cosine)
    top = np.partition(score, -2, axis=1)[:, -2:]
    index = score.argmax(1)
    rows = np.arange(len(score))
    evidence = np.column_stack((top[:, 1] - top[:, 0],
                                top[:, 1] - logsumexp(score, axis=1) + np.log(len(seen)),
                                np.log(np.maximum(prior[rows, index], defaults.SEEN_NOMINATION_VOTE_FLOOR)),
                                cosine[rows, index]))
    return seen[index], evidence


def novel_confidence(rank):
    z=rank_rows(rank)
    top=np.partition(z,-2,axis=1)[:,-2:]
    return np.column_stack((top[:,1]-top[:,0],top[:,1]-logsumexp(z,axis=1)+np.log(z.shape[1])))


def unary_context(raw, typical, seen, novel, offset, prior):
    s, u = raw[:, seen], raw[:, novel]
    initial = margin(softmax(u / TEMPERATURE, axis=1))
    context = np.c_[offset, s.max(1)-u.max(1), s.max(1), u.max(1), typical[:, seen].max(1),
                    typical[:, novel].max(1), margin(prior), initial,
                    np.log(np.maximum(prior.max(1), defaults.MAX_VOTE_LOG_FLOOR))]
    return context, initial


def density_context(dist, offset, n_train):
    ratio = np.log(dist[:, RADII]) + offset
    farthest = defaults.NEIGHBORS - 1
    mean_log_ratio = np.log(dist[:, [farthest]] / dist[:, :farthest]).mean(1)
    dimension = np.clip(2 / np.maximum(mean_log_ratio, defaults.LOCAL_LOG_DISTANCE_FLOOR),
                        *defaults.LOCAL_DIMENSION_CLIP)
    adjusted = -.50 * dimension[:, None] * ratio + np.log(n_train / len(dist))
    return np.c_[ratio, adjusted[:, [1, 2, 3]] / defaults.LOG_DENSITY_RATIO_DIVISOR,
                 dimension / defaults.LOCAL_DIMENSION_DIVISOR]


def midpoint(score):
    x=np.sort(np.asarray(score,dtype=np.float64))
    n=len(x)
    assert n>=10 and np.isfinite(x).all()
    lower=max(1,int(np.ceil(defaults.COHORT_MIN_CLUSTER_FRACTION * n)))
    part=np.arange(lower,n-lower+1)
    pref=np.cumsum(x)
    lo=pref[part-1]/part
    hi=(pref[-1]-pref[part-1])/(n-part)
    separation=(part/n)*(1-part/n)*(lo-hi)**2
    best=int(np.argmax(separation))
    return float((lo[best]+hi[best])/2.)


def normalized_scale(score):
    l,h=np.quantile(score,[.25,.75])
    return float(max((h - l) / defaults.NORMAL_IQR, defaults.COHORT_IQR_SCALE_FLOOR))


def trigger(score,cuts,seen_candidate,primary_candidate):
    limit=np.atleast_1d(cuts)[:,None]
    equal=seen_candidate<primary_candidate
    return (score[None,:]>limit)|((score[None,:]==limit)&equal[None,:])


def effective(score,cut,ref,offset,alignment):
    return cut+offset*normalized_scale(score)+alignment*(midpoint(score)-ref)
