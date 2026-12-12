import argparse
from hashlib import file_digest
from pathlib import Path
import os

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms

from . import defaults
from .config import DATASETS
from .data import benchmark_metadata, image_path, write_npz

BACKBONE_SHA = "fd4e1169c7aa6c2dbfa8a6448be13b35abc0ee256190857c90009d12c094619b"
LAYERS = defaults.CROP_LAYERS


def load_encoder(path, device):
    from transformers import ViTImageProcessor, ViTModel

    if torch.device(device).type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with (path / "model.safetensors").open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != BACKBONE_SHA:
        raise ValueError("Encoder weights differ from the frozen ViT-B/16")
    model, info = ViTModel.from_pretrained(path, local_files_only=True, attn_implementation="eager",
                                          output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete ViT weights")
    processor = ViTImageProcessor.from_pretrained(path, local_files_only=True)
    if (list(processor.image_mean) != [.5] * 3 or list(processor.image_std) != [.5] * 3 or
            processor.resample != 2 or not (processor.do_resize and processor.do_rescale and processor.do_normalize) or
            abs(processor.rescale_factor - 1 / 255) > 1e-15):
        raise ValueError("Unexpected ViT image preprocessing")
    return model.float().eval().requires_grad_(False).to(device), processor


def crop_transform():
    return transforms.Compose([
        transforms.Resize(defaults.CROP_SHORT_SIDE, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(defaults.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([.5] * 3, [.5] * 3),
    ])


def pool_spatial(tokens, cls):
    grid_width = defaults.IMAGE_SIZE // defaults.PATCH_SIZE
    midpoint = (grid_width - 1) / 2
    coords = (np.arange(grid_width, dtype=np.float32) - midpoint) / midpoint
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    radial = (yy * yy + xx * xx).reshape(-1)
    global_mean = cls.mean(1)
    norm = np.linalg.norm(global_mean, axis=1, keepdims=True)
    global_mean /= np.maximum(norm, defaults.FOREGROUND_NORM_FLOOR)
    lengths = np.sqrt(np.einsum("bnd,bnd->bn", tokens, tokens))
    affinity = np.einsum("bnd,bd->bn", tokens, global_mean) / np.maximum(lengths, defaults.FOREGROUND_NORM_FLOOR)
    affinity -= affinity.mean(1, keepdims=True)
    affinity /= np.maximum(affinity.std(1, keepdims=True), defaults.FOREGROUND_STD_FLOOR)
    log_weight = defaults.FOREGROUND_CLS_WEIGHT * affinity - defaults.FOREGROUND_POSITION_WEIGHT * radial
    weight = np.exp(log_weight - log_weight.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    foreground = np.einsum("bn,bnd->bd", weight, tokens)
    return {
        "cls_late": cls[:, -defaults.LATE_CLS_LAYER_COUNT:].mean(1).astype(np.float32),
        "foreground_patch": foreground.astype(np.float16),
        "foreground_residual": (foreground - tokens.mean(1)).astype(np.float16),
    }


@torch.inference_mode()
def extract_batch(model, processor, crop, images, device):
    size = defaults.IMAGE_SIZE
    resized = processor(images=images, size={"height": size, "width": size},
                        return_tensors="pt")["pixel_values"].to(device)
    hidden = model(pixel_values=resized, output_hidden_states=True, interpolate_pos_encoding=True).hidden_states
    first, second = (model.layernorm(hidden[i])[:, 1:] for i in defaults.WHOLE_IMAGE_PATCH_LAYERS)
    patch = ((first + second) * .5).mean(dim=1).cpu().numpy()

    pixels = torch.stack([crop(image) for image in images]).to(device)
    hidden = model(pixel_values=pixels, output_hidden_states=True, interpolate_pos_encoding=True).hidden_states
    tokens = torch.stack([model.layernorm(hidden[i]) for i in LAYERS], dim=1)
    patches = F.layer_norm(tokens[:, :, 1:], (768,))
    layer_weights = patches.new_full((len(LAYERS),), 1 / len(LAYERS))
    pooled = torch.einsum("l,blnd->bnd", layer_weights, patches)
    cls = F.layer_norm(tokens[:, :, 0], (768,))
    return {"patch": patch, **pool_spatial(pooled.cpu().numpy(), cls.cpu().numpy())}


def _save_shared(path, arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            for name, value in arrays.items():
                np.testing.assert_array_equal(old[name], value)
    else:
        write_npz(path, **arrays)


def prepare(args):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    metadata, truth, paths = benchmark_metadata(args.dataset, args.splits)
    _save_shared(args.out / "metadata.npz", metadata)
    target = args.out / (args.role + ".npz")
    if target.exists():
        raise FileExistsError(target)
    if args.role == "test":
        _save_shared(args.out / "test_truth.npz", truth)
    ids = metadata[args.role + "_ids"]
    model, processor = load_encoder(args.backbone, args.device)
    crop = crop_transform()
    features = {}
    for start in range(0, len(ids), args.batch_size):
        batch_ids = ids[start:start + args.batch_size]
        images = []
        for row in batch_ids:
            with Image.open(image_path(args.images, paths[row])) as image:
                images.append(image.convert("RGB"))
        batch = extract_batch(model, processor, crop, images, args.device)
        for view, values in batch.items():
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite {view} features")
            if view not in features:
                features[view] = np.empty((len(ids), values.shape[1]), dtype=values.dtype)
            features[view][start:start + len(values)] = values
        end = start + len(batch_ids)
        if start == 0 or end == len(ids) or start % 1024 == 0:
            print(f"{args.dataset} {args.role} {end}/{len(ids)}", flush=True)
    write_npz(target, ids=ids, **features)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    for name in ("splits", "images", "backbone", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--role", choices=("train", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
