"""Official splits and row-aligned feature caches."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from scipy.io import loadmat

from .config import CONFIGS, load_config
from .density import VIEWS

FEATURES = ("patch", *VIEWS)


def _strings(values):
    return [str(value.item()) for value in values.ravel()]


def benchmark_metadata(dataset, splits):
    config = load_config(dataset)
    raw = loadmat(splits / "res101.mat", variable_names=["labels", "image_files"])
    split = loadmat(splits / "att_splits.mat")
    class_names = _strings(split["allclasses_names"])
    semantics = split
    if dataset == "CUB":
        semantics = loadmat(splits / "sent_splits.mat")
        if _strings(semantics["allclasses_names"]) != class_names:
            raise ValueError("CUB sentence descriptors use a different class order")
        for key in ("train_loc", "val_loc", "trainval_loc", "test_seen_loc", "test_unseen_loc"):
            np.testing.assert_array_equal(split[key], semantics[key])
    descriptors = semantics["att"].astype(np.float64).T.copy()
    if dataset != "CUB":
        descriptors[split["original_att"].T < 0] = 0
    if descriptors.shape != (len(class_names), config["descriptor_dimension"]):
        raise ValueError("Unexpected class descriptor dimensions")
    labels = raw["labels"].ravel().astype(np.int64) - 1
    contract = json.loads((CONFIGS / "splits.json").read_text(encoding="utf-8"))[dataset]
    trainval = split["trainval_loc"].ravel().astype(np.int64)
    train = trainval[~np.isin(trainval, contract["excluded_trainval_loc"])] - 1
    test_seen = split["test_seen_loc"].ravel().astype(np.int64) - 1
    test_unseen = split["test_unseen_loc"].ravel().astype(np.int64) - 1
    ordering = b"".join(x.astype("<i8").tobytes() for x in (train, test_seen, test_unseen, labels))
    if sha256(ordering).hexdigest() != contract["order_sha256"]:
        raise ValueError("Official split membership or image-label ordering differs")
    if sha256(descriptors.astype("<f8").tobytes()).hexdigest() != contract["descriptors_sha256"]:
        raise ValueError("Class descriptors differ from the benchmark")
    train = np.sort(train)
    unseen_ids = np.sort(test_unseen)
    test = np.sort(np.r_[test_seen, test_unseen])
    seen, unseen = np.unique(labels[train]), np.unique(labels[test_unseen])
    counts = [len(train), len(test_seen), len(test_unseen), len(seen), len(unseen)]
    if counts != config["counts"] or np.intersect1d(train, test).size or np.intersect1d(seen, unseen).size:
        raise ValueError("Unexpected official train, seen-test or unseen-test split")
    paths = _strings(raw["image_files"])
    metadata = dict(dataset=np.array(dataset), descriptors=descriptors, seen=seen, unseen=unseen,
                    train_ids=train, test_ids=test, unseen_ids=unseen_ids, train_labels=labels[train])
    return metadata, {"ids": test, "labels": labels[test]}, paths


def image_path(root, recorded):
    parts = Path(recorded.replace(chr(92), "/")).parts
    if ".." in parts:
        raise ValueError(f"Invalid image path {recorded}")
    for index, part in enumerate(parts):
        if part not in ("/", ".") and not part.endswith(":"):
            candidate = root.joinpath(*parts[index:])
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Cannot find {recorded} under {root}")


def write_npz(path, **arrays):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        np.savez_compressed(staged, **arrays)
        path.hardlink_to(staged)


def read_metadata(root, dataset):
    with np.load(root / "metadata.npz", allow_pickle=False) as file:
        meta = {name: file[name] for name in
                ("dataset", "descriptors", "seen", "unseen", "train_ids", "test_ids", "unseen_ids", "train_labels")}
    if meta["dataset"].item() != dataset:
        raise ValueError(f"Feature cache belongs to {meta['dataset'].item()}, not {dataset}")
    return meta


def read_cache(path, expected_ids):
    with np.load(path, allow_pickle=False) as file:
        ids = file["ids"]
        if not np.array_equal(ids, expected_ids) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"Feature cache has different official row IDs: {path}")
        bank = {view: file[view] for view in FEATURES}
    for view, values in bank.items():
        dtype = np.float16 if view in ("foreground_patch", "foreground_residual") else np.float32
        if values.shape != (len(ids), 768) or values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(f"Invalid {view} features in {path}")
    return bank
