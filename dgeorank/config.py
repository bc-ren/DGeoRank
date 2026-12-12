from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from .gate import GroupOdds

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DATASETS = ("AWA2", "CUB", "SUN")
PROTOCOLS = ("CZSL", "GZSL")
PROFILES = ("main", "validation")


@dataclass(frozen=True)
class Geometry:
    scale_span: float
    graph_k: int
    anchor_fraction: float
    diffusion: float
    path_weight: float
    atlas_fraction: float
    atlas_weight: float


@dataclass(frozen=True)
class AtlasOptions:
    span: float
    view_weights: tuple
    visual_ridge: float
    semantic_ridge: float
    ridge_weight: float
    image_weight: float
    edge_reliability: float
    shortlist: int


@dataclass(frozen=True)
class Routing:
    gate: GroupOdds
    regularization: float
    risk_weight: float
    offset: float
    alignment: float
    intercept: float
    train_midpoint: float

    @classmethod
    def from_record(cls, record):
        data = dict(record)
        gate = GroupOdds(*(np.asarray(data.pop(k), dtype=np.float64)
                           for k in ("center", "scale", "coefficients")))
        if gate.center.shape != (26,) or gate.scale.shape != (26,) or gate.coefficients.shape != (27,):
            raise ValueError("Routing expects 26 features and one intercept")
        if (gate.scale <= 0).any() or any(not np.isfinite(x).all() for x in
                (gate.center, gate.scale, gate.coefficients, list(data.values()))):
            raise ValueError("Invalid routing parameters")
        return cls(gate, **data)


def load_config(dataset, profile="main"):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    folder = CONFIGS if profile == "main" else CONFIGS / profile
    record = json.loads((folder / f"{dataset}.json").read_text(encoding="utf-8"))
    if (record["dataset"], record["profile"]) != (dataset, profile):
        raise ValueError("Dataset or profile does not match the configuration")
    return record


def settings(record, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol}")
    geo = Geometry(**record["protocols"][protocol])
    atlas = AtlasOptions(**record["atlas"])
    route = Routing.from_record(record["routing"]) if protocol == "GZSL" else None
    return geo, atlas, route
