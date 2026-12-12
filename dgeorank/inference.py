from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import defaults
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
    logits: np.ndarray
    anchors: list


def geometry_readouts(model, bank, options):
    points = graph_coordinates(bank, model.graph_spaces)
    indices, distance = neighbors(points, points, NEIGHBORS, identical=True)
    graph = graph_from_neighbors(indices, distance, options.graph_k)

    q, t = view_evidence(bank, model.spaces, model.densities, options.scale_span)
    raw, typicality = aggregate_views(q), aggregate_views(t)
    unary = raw[:, model.unseen]
    gaussian = gaussian_marginals(model.densities)
    g, gt = view_evidence(bank, model.spaces, gaussian, options.scale_span)
    count = anchor_budget(*unary.shape, options.anchor_fraction)
    anchors = choose_anchors(
        aggregate_views(g)[:, model.unseen], aggregate_views(gt)[:, model.unseen],
        graph, count, preference=defaults.ANCHOR_MARGIN_WEIGHT, diverse=True
    )
    distance_to_class = path_evidence(graph, anchors, exponent=defaults.PATH_EXPONENT)
    path_scores = fuse(unary, distance_to_class, weight=options.path_weight) / TEMPERATURE
    return GeometryReadouts(points, distance, graph, raw, typicality, path_scores, anchors)


def routing_features(model, bank, geometry):
    nearest, distances = neighbors(geometry.points, model.reference, NEIGHBORS)
    prior = conditional_seen(nearest, distances, model.labels, model.seen)
    offset = -np.log(distances[:, RADII])
    context, _ = unary_context(geometry.raw, geometry.typicality, model.seen, model.unseen, offset, prior)
    density = density_context(geometry.distances, offset, len(model.reference))
    seen, quality = nominations(centroid_features(bank), model.centroids, model.seen, prior)
    features = np.column_stack((context, density, quality, novel_confidence(geometry.logits)))
    return seen, features


def predict(model, atlas, bank, geometry, atlas_options, routing=None, *, compare_readouts=False):
    stages = geometry_readouts(model, bank, geometry)
    primary = model.unseen[stages.logits.argmax(1)]
    if geometry.atlas_weight:
        secondary = atlas.evidence(bank, model.spaces, model.densities, model.unseen, atlas_options)
        novel = model.unseen[refine(stages.graph, stages.logits, secondary, geometry, atlas_options)]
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
        unary = stages.raw[:, model.unseen]
        probability = softmax(unary / TEMPERATURE, axis=1)
        fidelity_base, margin_weight = defaults.DIFFUSION_FIDELITY
        fidelity = fidelity_base + margin_weight * margin(probability)
        diffusion = diffuse(stages.graph, probability, geometry.diffusion,
                            np.full_like(fidelity, fidelity.mean()))
        arms = {"unary": unary, "neighbor": smooth_once(stages.graph, probability),
                "diffusion": diffusion, "path": stages.logits}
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
