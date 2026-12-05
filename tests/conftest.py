import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from vehicle_damage.common import CLASSES, SPLITS


def make_coco(root, multi=False, repeats=2):
    root = Path(root)
    (root / "annotations").mkdir(parents=True)
    rng = np.random.default_rng(481)
    for split, folder in SPLITS.items():
        (root / folder).mkdir()
        images, annotations = [], []
        for c in range(6):
            for rep in range(repeats):
                image_id = c * repeats + rep + 1
                pixels = rng.integers(0, 256, (40, 56, 3), dtype=np.uint8)
                # Synthetic fixtures are recognizable as noise, never as CarDD photographs.
                Image.fromarray(pixels).save(root / folder / f"{image_id}.png")
                images.append(
                    {
                        "id": image_id,
                        "file_name": f"{image_id}.png",
                        "width": 56,
                        "height": 40,
                    }
                )
                labels = [c, (c + 1) % 6] if multi else [c]
                for label in labels:
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": image_id,
                            "category_id": 10 + label,
                            "bbox": [2, 3, 12, 10],
                            "area": 120,
                            "iscrowd": 0,
                        }
                    )
        categories = [{"id": 10 + c, "name": name} for c, name in enumerate(CLASSES)]
        # Non-contiguous category ids ensure class mapping does not depend on id - 1.
        categories[3]["name"] = "glass shatter"
        categories[4]["name"] = "lamp broken"
        categories[5]["name"] = "tire flat"
        (root / "annotations" / f"instances_{folder}.json").write_text(
            json.dumps(
                {"images": images, "annotations": annotations, "categories": categories}
            ),
            encoding="utf-8",
        )
    return root


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


@pytest.fixture
def coco(tmp_path):
    return make_coco(tmp_path / "CarDD_COCO")
