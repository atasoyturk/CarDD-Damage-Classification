"""Class names, file helpers and reproducibility settings shared by all modules."""

import hashlib
import json
import random
from pathlib import Path

CLASSES = ["dent", "scratch", "crack", "shattered glass", "broken lamp", "flat tire"]
TURKISH = [
    "Göçük",
    "Çizik",
    "Çatlak",
    "Kırılmış cam",
    "Kırık far/lamba",
    "Patlak lastik",
]
ALIASES = {name: name for name in CLASSES}
ALIASES.update(
    {
        "glass shatter": "shattered glass",
        "lamp broken": "broken lamp",
        "tire flat": "flat tire",
    }
)
SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_for(name):
    import torch

    return torch.device(
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else "cpu"
        if name == "auto"
        else name
    )
