"""Validate COCO annotations, preserve splits, and build auditable image labels."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .common import ALIASES, CLASSES, SPLITS, file_hash, read_json, write_json

_VERIFIED_IMAGES = {}


def locate_root(root):
    root = Path(root).resolve()
    if (root / "annotations" / "instances_train2017.json").is_file():
        return root
    matches = list(root.glob("**/annotations/instances_train2017.json"))
    if len(matches) != 1:
        raise ValueError(
            "CarDD_COCO bulunamadı veya birden fazla kopya var. CarDD_COCO klasörünü belirtin."
        )
    return matches[0].parent.parent


def image_signatures(path):
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
        im.load()
        digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        small = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
        bits = (small[:, 1:] > small[:, :-1]).flatten()
        dhash = sum(int(bit) << i for i, bit in enumerate(bits))
        return digest, dhash, im.size


def prepare(
    root,
    output,
    mode="auto",
    min_train=30,
    min_val=5,
    min_test=5,
    near_distance=4,
    exclusions=None,
):
    """Auto selection uses train/val only; test support is reported, never used to select mode."""
    if mode not in {"auto", "single", "multi"}:
        raise ValueError("mode must be auto/single/multi")
    if min(min_train, min_val, min_test) < 1 or not 0 <= near_distance <= 64:
        raise ValueError("Sınıf eşikleri pozitif, yakınlık uzaklığı 0..64 olmalı.")
    root, output = locate_root(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(
            "Hazır manifest korunuyor. Yeni bir --output klasörü kullanın."
        )
    records, invalid, hashes, ann_hashes = [], [], {}, {}
    raw_counts, single_counts = {}, {}
    for split, folder in SPLITS.items():
        annotation_path = root / "annotations" / f"instances_{folder}.json"
        doc = read_json(annotation_path)
        ann_hashes[split] = file_hash(annotation_path)
        cats = {}
        for cat in doc["categories"]:
            name = ALIASES.get(cat["name"].strip().lower().replace("_", " "))
            if name is None or cat["id"] in cats:
                raise ValueError(f"Geçersiz veya yinelenen kategori: {cat}")
            cats[cat["id"]] = CLASSES.index(name)
        if set(cats.values()) != set(range(6)) or len(cats) != 6:
            raise ValueError(f"{split}: beklenen altı kategori bulunamadı")
        images = {im["id"]: im for im in doc["images"]}
        if len(images) != len(doc["images"]):
            raise ValueError(f"{split}: yinelenen image id")
        by_image = defaultdict(list)
        annotation_ids = set()
        for ann in doc["annotations"]:
            if (
                ann["id"] in annotation_ids
                or ann["image_id"] not in images
                or ann["category_id"] not in cats
            ):
                raise ValueError(f"{split}: geçersiz annotation bağlantısı/id")
            annotation_ids.add(ann["id"])
            by_image[ann["image_id"]].append(ann)
        raw_counts[split], single_counts[split] = Counter(), Counter()
        for image_id, info in images.items():
            path = (root / folder / info["file_name"]).resolve()
            if not path.is_relative_to(root / folder):
                raise ValueError("Görsel yolu veri klasörü dışına çıkıyor")
            reasons = []
            try:
                digest, dhash, size = image_signatures(path)
            except (OSError, ValueError) as exc:
                invalid.append(
                    {
                        "split": split,
                        "image_id": image_id,
                        "reason": f"image unreadable: {exc}",
                    }
                )
                continue
            if size != (info["width"], info["height"]):
                reasons.append("annotation/image dimension mismatch")
            annotations = by_image[image_id]
            if not annotations:
                reasons.append("no damage annotation (not a healthy class)")
            for ann in annotations:
                box = ann.get("bbox", [])
                if len(box) != 4 or not all(np.isfinite(v) for v in box):
                    reasons.append("invalid bounding box")
                    continue
                x, y, w, h = box
                if (
                    min(x, y) < 0
                    or min(w, h) <= 0
                    or x + w > size[0] + 1
                    or y + h > size[1] + 1
                ):
                    reasons.append("bounding box outside image/zero area")
            if reasons:
                invalid.append(
                    {
                        "split": split,
                        "image_id": image_id,
                        "reason": "; ".join(sorted(set(reasons))),
                    }
                )
                continue
            labels = sorted({cats[a["category_id"]] for a in annotations})
            raw_counts[split].update(labels)
            if len(labels) == 1:
                single_counts[split].update(labels)
            record = {
                "split": split,
                "image_id": image_id,
                "path": path.relative_to(root).as_posix(),
                "labels": labels,
                "pixel_sha256": digest,
                "dhash": f"{dhash:016x}",
            }
            records.append(record)
            hashes.setdefault(digest, []).append(record)
    exclusions = exclusions or {}
    if not isinstance(exclusions, dict) or any(
        not isinstance(v, str) or not v.strip() for v in exclusions.values()
    ):
        raise ValueError("Exclusions must map image paths to non-empty reasons")
    missing_exclusions = set(exclusions) - {r["path"] for r in records}
    if missing_exclusions:
        raise ValueError(f"Excluded images not found: {sorted(missing_exclusions)}")
    inspected_count = len(records)
    excluded_records = [
        {**r, "reason": exclusions[r["path"]]}
        for r in records
        if r["path"] in exclusions
    ]
    for r in excluded_records:
        raw_counts[r["split"]].subtract(r["labels"])
        if len(r["labels"]) == 1:
            single_counts[r["split"]].subtract(r["labels"])
    records = [r for r in records if r["path"] not in exclusions]
    hashes = {}
    for r in records:
        hashes.setdefault(r["pixel_sha256"], []).append(r)
    write_json(output / "excluded_records.json", excluded_records)
    exact = [group for group in hashes.values() if len(group) > 1]
    cross = [group for group in exact if len({r["split"] for r in group}) > 1]
    near = []
    for i, left in enumerate(records):
        for right in records[i + 1 :]:
            if (
                left["split"] == right["split"]
                or left["pixel_sha256"] == right["pixel_sha256"]
            ):
                continue
            distance = (int(left["dhash"], 16) ^ int(right["dhash"], 16)).bit_count()
            if distance <= near_distance:
                near.append(
                    {"left": left["path"], "right": right["path"], "distance": distance}
                )
    write_json(output / "invalid_records.json", invalid)
    write_json(
        output / "duplicates.json",
        {
            "exact_groups": exact,
            "cross_split_exact": cross,
            "cross_split_near_candidates": near,
        },
    )
    if invalid or cross:
        raise ValueError(
            "Veri kontrolü başarısız: invalid_records.json/duplicates.json dosyalarını inceleyin. Splitler otomatik değiştirilmedi."
        )
    enough = all(
        single_counts[s][c] >= threshold
        for s, threshold in [("train", min_train), ("val", min_val)]
        for c in range(6)
    )
    chosen = ("single" if enough else "multi") if mode == "auto" else mode
    selected = [r for r in records if chosen == "multi" or len(r["labels"]) == 1]
    support = {
        s: [
            sum(c in r["labels"] for r in selected if r["split"] == s) for c in range(6)
        ]
        for s in SPLITS
    }
    if not any(r["split"] == "test" for r in selected):
        raise ValueError(
            "Seçilen modda test fotoğrafı kalmadı. Mod otomatik olarak test verisine göre değiştirilmez."
        )
    if any(support[s][c] == 0 for s in ["train", "val"] for c in range(6)):
        raise ValueError(
            "Eğitim veya doğrulama kümesinde en az bir sınıf yok. Veri/etiket seçimini inceleyin."
        )
    manifest = {
        "schema_version": 1,
        "dataset": "CarDD",
        "root": str(root),
        "classes": CLASSES,
        "mode": chosen,
        "requested_mode": mode,
        "annotation_sha256": ann_hashes,
        "selection": {
            "min_train_per_class": min_train,
            "min_val_per_class": min_val,
            "test_support_warning_below": min_test,
            "uses_test_for_selection": False,
        },
        "counts": {
            "inspected_images": inspected_count,
            "excluded_images": len(excluded_records),
            "all_images": len(records),
            "selected_images": len(selected),
            "selected_by_split": dict(Counter(r["split"] for r in selected)),
            "class_support": support,
        },
        "near_duplicate_candidates": len(near),
        "exact_duplicate_groups_within_split": len(exact),
        "test_support_warnings": [
            CLASSES[c] for c in range(6) if support["test"][c] < min_test
        ],
        "records": selected,
        "exclusions": exclusions,
    }
    with (output / "class_distribution.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "split",
                "class",
                "all_photo_support",
                "single_type_photos",
                "selected_photo_support",
            ]
        )
        for s in SPLITS:
            for c, name in enumerate(CLASSES):
                writer.writerow(
                    [s, name, raw_counts[s][c], single_counts[s][c], support[s][c]]
                )
    plot_samples(root, selected, output)
    write_json(output / "manifest.json", manifest)
    return manifest


def verify_manifest_images(manifest, data_root=None):
    root = Path(data_root or manifest["root"]).resolve()
    for row in manifest["records"]:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest image path leaves data root")
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns, row["pixel_sha256"])
        if _VERIFIED_IMAGES.get(str(path)) == signature:
            continue
        digest, _, _ = image_signatures(path)
        if digest != row["pixel_sha256"]:
            raise ValueError(f"Image changed after preparation: {row['path']}")
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != signature[:2]:
            raise ValueError(f"Image changed during verification: {row['path']}")
        _VERIFIED_IMAGES[str(path)] = signature


def plot_samples(root, records, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for c, ax in enumerate(axes.flat):
        example = next(
            (r for r in records if r["split"] == "train" and c in r["labels"]), None
        )
        if example:
            with Image.open(root / example["path"]) as im:
                ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
        ax.set_title(CLASSES[c])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "class_samples.png", dpi=130)
    plt.close(fig)
