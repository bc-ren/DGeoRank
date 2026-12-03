"""Refit the reported routing policy using class-disjoint TRAIN folds."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .config import DATASETS, load_config, settings
from .data import read_cache, read_metadata
from .density import sem_kernel
from .gate import GroupOdds, midpoint, trigger
from .graph import class_weights
from .inference import VisualModel, geometry_readouts, routing_features

HOLDOUT = {"AWA2": .20, "CUB": .25, "SUN": .10}
REPEATS = (140, 141, 142, 143, 144)
SEED = 2026112553


def folds(labels, descriptors, holdout):
    classes = np.unique(labels)
    by_class = {c: np.flatnonzero(labels == c) for c in classes}
    heldout = round(holdout * len(classes))
    half = heldout // 2
    similarity = sem_kernel(descriptors, "hellinger")
    for repeat in REPEATS:
        rng = np.random.default_rng(SEED + 15 * repeat)
        order = rng.permutation(classes)
        first = np.sort(order[:len(classes) // 2])
        second = np.sort(order[len(classes) // 2:])
        for draws, select in ((1, 0), (48, 36), (1, 0), (48, 12)):
            candidates = []
            for _ in range(draws):
                unknown = np.sort(np.r_[rng.choice(first, half, replace=False),
                                        rng.choice(second, heldout - half, replace=False)])
                known = np.setdiff1d(classes, unknown)
                candidates.append((float(similarity[np.ix_(unknown, known)].max(1).mean()), unknown))
            candidates.sort(key=lambda candidate: candidate[0])
            _, unknown = candidates[select]
            known = np.setdiff1d(classes, unknown)
            roles = {"fit": [], "cal": [], "tune": []}
            for label, rows in by_class.items():
                role = "cal" if label in first else "tune"
                if label in known:
                    rows = rng.permutation(rows)
                    reserved = max(1, round(.25 * len(rows)))
                    roles["fit"].append(rows[reserved:])
                    rows = rows[:reserved]
                roles[role].append(rows)
            fit, cal, tune = (np.sort(np.concatenate(rows)) for rows in roles.values())
            if np.intersect1d(labels[cal], labels[tune]).size or np.intersect1d(fit, np.r_[cal, tune]).size:
                raise ValueError("Training roles overlap")
            yield fit, cal, tune, known, unknown


def calibration_blocks(bank, labels, descriptors, geometry, holdout):
    blocks = []
    for fit, cal, tune, seen, unseen in folds(labels, descriptors, holdout):
        query_ids = np.sort(np.r_[cal, tune])
        cal_in_query = np.searchsorted(query_ids, cal)
        known_bank = {k: v[fit] for k, v in bank.items()}
        query = {k: v[query_ids] for k, v in bank.items()}
        model = VisualModel.fit(known_bank, labels[fit], descriptors, seen, unseen)
        readouts = geometry_readouts(model, query, geometry)
        seen_nomination, data = routing_features(model, query, readouts)
        primary = unseen[readouts.pooled.argmax(1)]
        blocks.append((data[cal_in_query], labels[cal], seen, seen_nomination[cal_in_query], primary[cal_in_query]))
    return blocks


def calibrate(blocks, gate, weights):
    events, mass = [], []
    for x, y, seen, s, u in blocks:
        log_odds = gate.log_odds(x)
        known = np.isin(y, seen)
        w = np.zeros(len(y))
        for group in (known, ~known):
            w[group] = class_weights(y[group])
        events.append(np.where(s < u, np.nextafter(log_odds, np.inf), log_odds))
        mass.append((w * (s == y), w * (u == y)))
    cuts = np.unique(np.concatenate(events))
    thresholds = np.r_[np.nextafter(cuts[0], -np.inf), cuts]
    thresholds[1:-1] = np.minimum((cuts[:-1] + cuts[1:]) / 2, np.nextafter(cuts[1:], -np.inf))
    seen_value, unseen_value = [], []
    for event, (s, u) in zip(events, mass, strict=True):
        order = np.argsort(event)
        point = np.searchsorted(event[order], thresholds, side="right")
        seen_value.append(s.sum() - np.r_[0.0, np.cumsum(s[order])][point])
        unseen_value.append(np.r_[0.0, np.cumsum(u[order])][point])
    s, u = np.maximum(seen_value, 0), np.maximum(unseen_value, 0)
    harm = 2 * s * u / np.maximum(s + u, 1e-12)
    mean = harm.mean(0)
    tail = np.sort(harm, axis=0)[:int(np.ceil(len(blocks) * 0.25))].mean(0)
    result = {}
    for weight in weights:
        objective = (1.0 - weight) * mean + weight * tail
        j = np.lexsort((thresholds, np.abs(thresholds), -np.round(objective, 14)))[0]
        result[weight] = {"threshold": float(thresholds[j]), "tail_weight": weight, "H_mean": float(mean[j]),
                          "H_worst_quartile": float(tail[j]), "objective": float(objective[j]), "folds": len(blocks)}
    return result


def harmonic(s,u):
    return 2*s*u/np.maximum(s+u,1e-12)


def endpoint(score,sw,uw,primary,truth,seen,cut):
    """Use final unseen nominations for evaluation and primary nominations for tie handling."""
    side=np.isin(truth,seen)
    route=trigger(score,cut,sw,primary)
    stats=[]
    for use, pred, nominate in ((side,route,sw),(~side,~route,uw)):
        y=truth[use]
        _,inv,counts=np.unique(y,return_inverse=True,return_counts=True)
        w=1./(len(counts)*counts[inv])
        stats.append(pred[:,use]@(w*(nominate[use]==y)))
    s,u=stats
    hit=(~side)&(uw==truth)
    group=np.unique(truth[hit])
    assert len(group)
    tail=np.stack([(~route[:,hit&(truth==c)]).mean(1) for c in group])
    limit=max(1,int(np.ceil(len(group)/4)))
    bottom=np.sort(tail,axis=0)[:limit].mean(0)
    return np.column_stack((s,u,harmonic(s,u),bottom))


def calibration(blocks,law,weights):
    """Fit the exact baseline and the lower-tail-aware cutoff on labeled TRAIN only."""
    base=calibrate(blocks,law,(0.,))[0.]
    odds=[law.log_odds(b[0]) for b in blocks]
    center=float(np.median([midpoint(r) for r in odds]))
    grid=np.unique(np.r_[np.quantile(np.concatenate(odds),np.linspace(.02,.98,401)),base["threshold"]])
    score=np.zeros((len(grid),2))
    for (features,y,seen,sw,uw),o in zip(blocks,odds,strict=True):
        rows=endpoint(o,sw,uw,uw,y,seen,grid)
        unseen=np.isin(y,seen,invert=True)
        classes=np.unique(y[unseen])
        a=np.mean([np.mean(uw[y==c]==y[y==c]) for c in classes])
        score += np.column_stack((rows[:,2],harmonic(rows[:,0],a*rows[:,3])))/len(blocks)
    locks={0.:dict(base)}
    for risk in weights:
        if risk==0.:
            continue
        objective=(1.-risk)*score[:,0]+risk*score[:,1]
        j=np.lexsort((grid,np.abs(grid-base["threshold"]),-np.round(objective,13)))[0]
        locks[risk]={"threshold":float(grid[j]),"risk":risk,"mean_H":float(score[j,0]),
                     "risk_H":float(score[j,1]),"objective":float(objective[j])}
    return locks,center


def fit_routing(dataset, path, threads):
    meta = read_metadata(path, dataset)
    bank = read_cache(path / "train.npz", meta["train_ids"])
    geometry, _, settings_ = settings(load_config(dataset), "GZSL")
    labels = np.searchsorted(meta["seen"], meta["train_labels"])
    descriptors = meta["descriptors"][meta["seen"]]
    with threadpool_limits(limits=threads):
        blocks = calibration_blocks(bank, labels, descriptors, geometry, HOLDOUT[dataset])
        gate = GroupOdds.fit(blocks, reg=settings_.regularization)
        cuts, center = calibration(blocks, gate, (settings_.risk_weight,))
    values = {key: value.tolist() for key, value in asdict(gate).items()}
    return dict(values, regularization=settings_.regularization, risk_weight=settings_.risk_weight,
                offset=settings_.offset, alignment=settings_.alignment,
                intercept=cuts[settings_.risk_weight]["threshold"], train_midpoint=center)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    record = fit_routing(args.dataset, args.data, args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
