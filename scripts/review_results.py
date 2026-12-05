"""Render original/CAM pairs to support qualitative error analysis."""

from pathlib import Path

from PIL import Image

from vehicle_damage.common import read_json
from vehicle_damage.data import Letterbox


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(read_json("data/processed_clean/manifest.json")["root"])
    for name in ["cnn", "resnet18", "cnn_no_aug"]:
        folder = Path("runs/final") / name
        records = read_json(folder / "gradcam/index.json")
        selected = records[:3] + records[6:9]
        fig, axes = plt.subplots(3, 4, figsize=(13, 10))
        for i, row in enumerate(selected):
            left, right = axes[i // 2, 2 * (i % 2) : 2 * (i % 2) + 2]
            with Image.open(root / row["image"]) as im:
                left.imshow(Letterbox(224)(im.convert("RGB")))
            with Image.open(folder / "gradcam" / row["file"]) as im:
                right.imshow(im)
            left.set_title(
                row["image"] + "\nTrue: " + ", ".join(row["true_classes"]), fontsize=9
            )
            right.set_title(
                "CAM target: "
                + row["target_class"]
                + (" / WRONG" if row["is_error"] else " / CORRECT"),
                fontsize=9,
            )
            left.axis("off")
            right.axis("off")
        fig.suptitle(name + " — original images and Grad-CAM", fontsize=15)
        fig.tight_layout()
        fig.savefig(folder / "gradcam_review.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main()
