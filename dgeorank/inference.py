"""Fit on seen images and recognize an unlabeled evaluation cohort."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .atlas import AtlasModel, refine
from .density import aggregate_views, fit_densities, gaussian_marginals, view_evidence
from .gate import (RADII, centroid_features, density_context, effective, fit_centroids,
                   nominations, novel_confidence, trigger, unary_context)
from .graph import (GRAPH_VIEWS, NEIGHBORS, TEMPERATURE, GraphSpace, anchor_budget,
                    choose_anchors, conditional_seen, diffuse, fuse, graph_coordinates,
                    graph_from_neighbors, margin, neighbors, path_evidence, smooth_once)


@dataclass(frozen=True)
class VisualModel:
    spaces: dict
    densities: dict
    graph_spaces: dict
    reference: np.ndarray
    centroids: np.ndarray
    labels: np.ndarray
    seen: np.ndarray
    unseen: np.ndarray

    @classmethod
    def fit(cls, bank, labels, descriptors, seen, unseen):
        if not np.array_equal(np.unique(labels), seen):
            raise ValueError("Training images must cover exactly the seen classes")
        if np.intersect1d(seen, unseen).size or min(len(seen), len(unseen)) < 2:
            raise ValueError("Expected disjoint seen and unseen class sets")
        spaces, densities = fit_densities(bank, labels, descriptors)
        graph_spaces = {view: GraphSpace.fit(bank[view], labels) for view in GRAPH_VIEWS}
        return cls(spaces, densities, graph_spaces, graph_coordinates(bank, graph_spaces),
                   fit_centroids(bank, labels, seen), labels, seen, unseen)


@dataclass(frozen=True)
class GeometryReadouts:
    points: np.ndarray
    distances: np.ndarray
    graph: object
    raw: np.ndarray
    typicality: np.ndarray
    probability: np.ndarray
    diffused: np.ndarray
    paths: np.ndarray
    pooled: np.ndarray
    anchors: list


def geometry_readouts(model, bank, options):
    points = graph_coordinates(bank, model.graph_spaces)
    indices, distance = neighbors(points, points, NEIGHBORS, identical=True)
    graph = graph_from_neighbors(indices, distance, options.graph_k)

    q, t = view_evidence(bank, model.spaces, model.densities, options.scale_span)
    raw, typicality = aggregate_views(q), aggregate_views(t)
    unary = raw[:, model.unseen]
    probability = softmax(unary / TEMPERATURE, axis=1)
    fidelity = .65 + .70 * margin(probability)
    diffused = diffuse(graph, probability, options.diffusion, np.full_like(fidelity, fidelity.mean()))
    gaussian = gaussian_marginals(model.densities)
    g, gt = view_evidence(bank, model.spaces, gaussian, options.scale_span)
    count = anchor_budget(*unary.shape, options.anchor_fraction)
    anchors = choose_anchors(aggregate_views(g)[:, model.unseen],
                             aggregate_views(gt)[:, model.unseen], graph, count, .70, True)
    distance_to_class = path_evidence(graph, anchors, exponent=1.5)
    path_scores = fuse(unary, distance_to_class, weight=.40) / TEMPERATURE
    weight = options.geodesic_weight
    pooled = (1. - weight) * np.log(np.maximum(diffused, 1e-300)) + weight * path_scores
    return GeometryReadouts(points, distance, graph, raw, typicality, probability,
                            diffused, path_scores, pooled, anchors)


def routing_features(model, bank, geometry):
    nearest, distances = neighbors(geometry.points, model.reference, NEIGHBORS)
    prior = conditional_seen(nearest, distances, model.labels, model.seen)
    offset = -np.log(distances[:, RADII])
    context, _ = unary_context(geometry.raw, geometry.typicality, model.seen, model.unseen, offset, prior)
    density = density_context(geometry.distances, offset, len(model.reference))
    seen, quality = nominations(centroid_features(bank), model.centroids, model.seen, prior)
    features = np.column_stack((context, density, quality, novel_confidence(geometry.pooled)))
    return seen, features


def predict(model, atlas, bank, geometry, atlas_options, routing=None, *, compare_readouts=False):
    stages = geometry_readouts(model, bank, geometry)
    primary = model.unseen[stages.pooled.argmax(1)]
    if geometry.atlas_weight:
        secondary = atlas.evidence(bank, model.spaces, model.densities, model.unseen, atlas_options)
        novel = model.unseen[refine(stages.graph, stages.pooled, secondary, geometry, atlas_options)]
    else:
        novel = primary
    result = {"primary": primary, "novel_candidate": novel, "prediction": novel}
    if routing is not None:
        seen, features = routing_features(model, bank, stages)
        odds = routing.gate.log_odds(features)
        cut = effective(odds, routing.intercept, routing.train_midpoint, routing.offset, routing.alignment)
        route = trigger(odds, cut, seen, primary)[0]
        result.update(seen_candidate=seen, odds=odds, route_seen=route, cutoff=np.float64(cut),
                      prediction=np.where(route, seen, novel))
    if compare_readouts:
        arms = {"unary": stages.raw[:, model.unseen],
                "neighbor": smooth_once(stages.graph, stages.probability),
                "diffusion": stages.diffused, "path": stages.paths, "pool": stages.pooled}
        for name, scores in arms.items():
            labels = model.unseen[scores.argmax(1)]
            if routing is not None:
                labels = np.where(result["route_seen"], result["seen_candidate"], labels)
            result[f"readout/{name}"] = labels
    return result


def fit(bank, labels, descriptors, seen, unseen, atlas_options):
    visual = VisualModel.fit(bank, labels, descriptors, seen, unseen)
    atlas = AtlasModel.fit(bank, labels, descriptors, seen, unseen, atlas_options)
    return visual, atlas
