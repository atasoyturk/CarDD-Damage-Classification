"""Image preprocessing and the PyTorch dataset."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .common import read_json

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class Letterbox:
    """Retain all visible damage; use mean-color padding instead of cropping labels away."""

    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=Image.Resampling.BILINEAR,
            color=tuple(round(v * 255) for v in MEAN),
        )


def transform(size, train=False, augmentation=True):
    operations = [Letterbox(size)]
    if train and augmentation:
        operations.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(
        operations + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


class DamageDataset(Dataset):
    def __init__(self, manifest, split, size=224, augmentation=False, data_root=None):
        self.manifest = (
            read_json(manifest) if isinstance(manifest, (str, Path)) else manifest
        )
        self.root = Path(data_root or self.manifest["root"])
        self.records = [r for r in self.manifest["records"] if r["split"] == split]
        if not self.records:
            raise ValueError(f"Empty split: {split}")
        self.transform = transform(size, split == "train", augmentation)
        self.mode = self.manifest["mode"]
        self.size = size
        self._image_cache = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        if index not in self._image_cache:
            with Image.open(self.root / row["path"]) as image:
                self._image_cache[index] = Letterbox(self.size)(
                    ImageOps.exif_transpose(image).convert("RGB")
                )
        # Cache only deterministic resizing; stochastic augmentation runs afresh on every access.
        x = self.transform(self._image_cache[index])
        if self.mode == "single":
            y = torch.tensor(row["labels"][0], dtype=torch.long)
        else:
            y = torch.zeros(6, dtype=torch.float32)
            y[row["labels"]] = 1
        return x, y, index


def seed_worker(worker_id):
    import random

    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
