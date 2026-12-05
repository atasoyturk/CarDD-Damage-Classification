import json
import shutil

import numpy as np
import pytest
from PIL import Image

from conftest import make_coco
from vehicle_damage.common import read_json
from vehicle_damage.data import DamageDataset, transform
from vehicle_damage.prepare import prepare, verify_manifest_images


def edit_annotation(coco, edit, split="train"):
    path = coco / "annotations" / f"instances_{split}2017.json"
    doc = read_json(path)
    edit(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_single_damage_type_not_single_box(coco, tmp_path):
    def extra_box(doc):
        doc["annotations"].append({**doc["annotations"][0], "id": 999})

    edit_annotation(coco, extra_box)
    result = prepare(coco, tmp_path / "prepared", min_train=1, min_val=1)
    assert result["mode"] == "single"
    assert result["counts"]["selected_by_split"] == {"train": 12, "val": 12, "test": 12}
    assert result["records"][0]["labels"] == [0]
    assert result["selection"]["uses_test_for_selection"] is False
    x, y, _ = DamageDataset(result, "train", size=32)[0]
    assert tuple(x.shape) == (3, 32, 32) and y.ndim == 0


def test_multilabel_fallback(tmp_path):
    coco = make_coco(tmp_path / "raw", multi=True)
    result = prepare(coco, tmp_path / "prepared", min_train=1, min_val=1)
    assert result["mode"] == "multi"
    _, y, _ = DamageDataset(result, "train", size=32)[0]
    assert y.tolist() == [1, 1, 0, 0, 0, 0]


def test_exact_cross_split_duplicate_stops(coco, tmp_path):
    shutil.copy2(coco / "train2017/1.png", coco / "test2017/1.png")
    with pytest.raises(ValueError, match="Veri kontrolü"):
        prepare(coco, tmp_path / "prepared")
    assert read_json(tmp_path / "prepared/duplicates.json")["cross_split_exact"]
    assert not (tmp_path / "prepared/manifest.json").exists()


@pytest.mark.parametrize(
    "problem", ["bbox", "missing", "unknown", "orphan", "duplicate_id"]
)
def test_invalid_data_rejected(coco, tmp_path, problem):
    def edit(doc):
        if problem == "bbox":
            doc["annotations"][0]["bbox"] = [0, 0, -5, 4]
        elif problem == "unknown":
            doc["categories"][0]["name"] = "healthy"
        elif problem == "orphan":
            doc["annotations"][0]["image_id"] = 9999
        elif problem == "duplicate_id":
            doc["annotations"].append(doc["annotations"][0].copy())

    edit_annotation(coco, edit)
    if problem == "missing":
        (coco / "train2017/1.png").unlink()
    with pytest.raises(ValueError):
        prepare(coco, tmp_path / "prepared")


def test_manifest_detects_image_mutation(coco, tmp_path):
    manifest = prepare(coco, tmp_path / "prepared", min_train=1, min_val=1)
    Image.new("RGB", (56, 40)).save(coco / "train2017/1.png")
    with pytest.raises(ValueError, match="Image changed"):
        verify_manifest_images(manifest)


def test_documented_training_duplicate_exclusion_preserves_other_splits(coco, tmp_path):
    shutil.copy2(coco / "train2017/1.png", coco / "val2017/1.png")
    result = prepare(
        coco,
        tmp_path / "prepared",
        min_train=1,
        min_val=1,
        exclusions={"train2017/1.png": "Verified duplicate of val2017/1.png"},
    )
    assert result["counts"]["selected_by_split"] == {"train": 11, "val": 12, "test": 12}
    assert result["counts"]["excluded_images"] == 1
    assert (coco / "train2017/1.png").exists()


def test_cached_preprocessing_matches_inference_transform(coco, tmp_path):
    manifest = prepare(coco, tmp_path / "prepared", min_train=1, min_val=1)
    dataset = DamageDataset(manifest, "train", size=32, augmentation=False)
    first, _, _ = dataset[0]
    second, _, _ = dataset[0]
    with Image.open(coco / dataset.records[0]["path"]) as image:
        expected = transform(32)(image.convert("RGB"))
    assert (first == second).all() and (first == expected).all()


def test_eval_transform_deterministic_and_preserves_corners():
    pixels = np.zeros((20, 40, 3), dtype=np.uint8)
    pixels[:, :3] = 255
    image = Image.fromarray(pixels)
    one, two = transform(40)(image), transform(40)(image)
    assert (one == two).all()
    assert (
        one[:, 15, 0].min() > 2
    )  # white damage at the left border was not cropped away


def test_test_labels_do_not_select_mode(coco, tmp_path):
    def multi_test(doc):
        for ann in list(doc["annotations"]):
            doc["annotations"].append(
                {
                    **ann,
                    "id": ann["id"] + 100,
                    "category_id": 10 + ((ann["category_id"] - 10 + 1) % 6),
                }
            )

    edit_annotation(coco, multi_test, "test")
    with pytest.raises(ValueError, match="test fotoğrafı kalmadı"):
        prepare(coco, tmp_path / "prepared", min_train=1, min_val=1)
