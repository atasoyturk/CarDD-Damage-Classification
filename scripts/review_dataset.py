"""Make contact sheets for manual annotation and duplicate-candidate review."""

import argparse
from pathlib import Path

from PIL import Image, ImageOps

from vehicle_damage.common import CLASSES, SPLITS, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default="data/processed")
    args = parser.parse_args()
    prepared = Path(args.prepared)
    manifest = read_json(prepared / "manifest.json")
    root = Path(manifest["root"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    near = read_json(prepared / "duplicates.json")["cross_split_near_candidates"]
    if near:
        fig, axes = plt.subplots(
            len(near), 2, figsize=(12, 4 * len(near)), squeeze=False
        )
        for row, candidate in zip(axes, near):
            for axis, key in zip(row, ["left", "right"]):
                with Image.open(root / candidate[key]) as im:
                    axis.imshow(ImageOps.exif_transpose(im).convert("RGB"))
                axis.set_title(candidate[key] + f" / dHash={candidate['distance']}")
                axis.axis("off")
        fig.tight_layout()
        fig.savefig(prepared / "near_duplicate_review.png", dpi=130)
        plt.close(fig)
    # Ground-truth boxes for data inspection only, not model detection output.
    ann = read_json(root / "annotations" / f"instances_{SPLITS['train']}.json")
    by_image = {}
    for box in ann["annotations"]:
        by_image.setdefault(box["image_id"], []).append(box)
    fig, axes = plt.subplots(6, 3, figsize=(12, 20))
    for c in range(6):
        examples = [
            r for r in manifest["records"] if r["split"] == "train" and c in r["labels"]
        ][:3]
        for axis, row in zip(axes[c], examples):
            with Image.open(root / row["path"]) as im:
                axis.imshow(ImageOps.exif_transpose(im).convert("RGB"))
            for box in by_image[row["image_id"]]:
                x, y, w, h = box["bbox"]
                axis.add_patch(
                    Rectangle((x, y), w, h, fill=False, edgecolor="lime", linewidth=1.5)
                )
            axis.set_title(f"{CLASSES[c]} / {row['image_id']}")
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(prepared / "annotation_review.png", dpi=130)
    plt.close(fig)
    print(f"Rendered {len(near)} candidate pairs and 18 annotated training samples.")


if __name__ == "__main__":
    main()
