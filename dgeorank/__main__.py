import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .config import DATASETS, PROFILES, PROTOCOLS, Routing, load_config, settings
from .data import read_cache, read_metadata, write_npz
from .graph import class_weights
from .inference import fit, predict


def macro_accuracy(labels, matches):
    return float(class_weights(labels) @ matches)


def score(labels, prediction, seen, protocol):
    if protocol == "CZSL":
        return {"T1": macro_accuracy(labels, labels == prediction)}
    known = np.isin(labels, seen)
    s = macro_accuracy(labels[known], labels[known] == prediction[known])
    u = macro_accuracy(labels[~known], labels[~known] == prediction[~known])
    return {"S": s, "U": u, "H": 2 * s * u / (s + u) if s + u else 0.}


def ausuc(labels, seen, result):
    known = np.isin(labels, seen)
    sw = result["seen_candidate"]
    u = result["novel_candidate"]
    odds = result["odds"]
    events = np.where(sw < result["primary"], np.nextafter(odds, np.inf), odds)
    mass = np.zeros((len(labels), 2))
    mass[known, 0] = class_weights(labels[known]) * (sw[known] == labels[known])
    mass[~known, 1] = class_weights(labels[~known]) * (u[~known] == labels[~known])
    order = np.argsort(-events, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(events[order])) + 1]
    s, rejected_u = np.cumsum(np.add.reduceat(mass[order], boundaries, axis=0), axis=0).T
    return float(np.trapezoid(mass[:, 1].sum() - np.r_[0., rejected_u], np.r_[0., s]))


def read_query(bank, meta, protocol):
    if protocol == "GZSL":
        return bank, meta["test_ids"], slice(None)
    match = np.searchsorted(meta["test_ids"], meta["unseen_ids"])
    np.testing.assert_array_equal(meta["test_ids"][match], meta["unseen_ids"])
    return {k: v[match] for k, v in bank.items()}, meta["unseen_ids"], match


def run_inference(args):
    config = load_config(args.dataset, args.profile)
    geometry, atlas_options, routing = settings(config, args.protocol)
    if args.routing:
        routing = Routing.from_record(json.loads(args.routing.read_text(encoding="utf-8")))
    if args.without_atlas:
        geometry = replace(geometry, atlas_weight=0.)
    meta = read_metadata(args.data, args.dataset)
    training = read_cache(args.data / "train.npz", meta["train_ids"])
    with threadpool_limits(limits=args.threads):
        model, atlas = fit(training, meta["train_labels"], meta["descriptors"],
                           meta["seen"], meta["unseen"], atlas_options)
        test = read_cache(args.data / "test.npz", meta["test_ids"])
        cohort, ids, use = read_query(test, meta, args.protocol)
        result = predict(model, atlas, cohort, geometry, atlas_options, routing,
                         compare_readouts=args.compare_readouts)
    if args.predictions:
        write_npz(args.predictions, ids=ids, **result)
    return config["candidate_ids"][args.protocol], meta["test_ids"], use, meta["seen"], result


def evaluate(args):
    candidate, test_ids, use, seen, result = run_inference(args)
    report = {"dataset": args.dataset, "protocol": args.protocol,
              "profile": args.profile, "candidate_id": candidate}
    if args.command == "predict":
        report["predictions"] = str(args.predictions)
        print(json.dumps(report, indent=2))
        return
    with np.load(args.data / "test_truth.npz", allow_pickle=False) as truth:
        np.testing.assert_array_equal(truth["ids"], test_ids)
        labels = truth["labels"][use]
    summary = score(labels, result["prediction"], seen, args.protocol)
    if args.protocol == "GZSL":
        summary["AUSUC"] = ausuc(labels, seen, result)
    report["accuracy_percent"] = {k: round(100 * v, 6) for k, v in summary.items()}
    if args.compare_readouts:
        report["readouts_percent"] = {
            key.split("/")[1]: {k: round(100 * v, 6) for k, v in
                                 score(labels, result[key], seen, args.protocol).items()}
            for key in result if key.startswith("readout/")
        }
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config")
    config.add_argument("dataset", choices=DATASETS)
    config.add_argument("--profile", choices=PROFILES, default="main")
    for name in ("evaluate", "predict"):
        run = commands.add_parser(name)
        run.add_argument("dataset", choices=DATASETS)
        run.add_argument("protocol", choices=PROTOCOLS)
        run.add_argument("--profile", choices=PROFILES, default="main")
        run.add_argument("--data", type=Path, required=True)
        run.add_argument("--predictions", type=Path, required=name == "predict")
        run.add_argument("--routing", type=Path)
        run.add_argument("--threads", type=int, default=1)
        run.add_argument("--without-atlas", action="store_true")
        run.add_argument("--compare-readouts", action="store_true")
    args = parser.parse_args()
    if args.command == "config":
        print(json.dumps(load_config(args.dataset, args.profile), indent=2))
    else:
        if args.threads < 1:
            parser.error("threads must be positive")
        if args.routing and args.protocol != "GZSL":
            parser.error("--routing applies to GZSL")
        evaluate(args)


if __name__ == "__main__":
    main()
