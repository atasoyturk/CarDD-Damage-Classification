"""One-time test evaluation of a trained run, with predictions and Grad-CAM samples."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch import nn

from .common import CLASSES, device_for, file_hash, read_json, write_json
from .data import DamageDataset, Letterbox
from .gradcam import gradcam, overlay
from .metrics import calculate_metrics
from .models import cam_layer
from .train import epoch, load_checkpoint, loader


def evaluate(manifest_path, run, data_root=None, device_name="auto", cam_count=12):
    run, device = Path(run), device_for(device_name)
    if (run / "evaluation.json").exists():
        raise FileExistsError(
            "Test sonuçları zaten var; tekrarlı test seçimini önlemek için korunuyor."
        )
    model, meta = load_checkpoint(run / "best.pt", device)
    if meta["manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Training/evaluation manifest mismatch")
    cfg = meta["config"]
    from .prepare import verify_manifest_images

    verify_manifest_images(read_json(manifest_path), data_root)
    dataset = DamageDataset(manifest_path, "test", cfg["image_size"], False, data_root)
    criterion = (
        nn.CrossEntropyLoss() if meta["mode"] == "single" else nn.BCEWithLogitsLoss()
    )
    loss, targets, probabilities = epoch(
        model, loader(dataset, cfg), criterion, device, meta["mode"]
    )
    result, predictions = calculate_metrics(
        targets, probabilities, meta["mode"], cfg["threshold"]
    )
    result.update(
        {
            "loss": loss,
            "mode": meta["mode"],
            "smoke": meta["smoke"],
            "checkpoint_sha256": file_hash(run / "best.pt"),
        }
    )
    with (run / "test_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["path", "true_labels", "predicted_labels"]
            + [f"p_{name}" for name in CLASSES]
        )
        for record, prediction, probability in zip(
            dataset.records, predictions, probabilities
        ):
            predicted = (
                [int(prediction)]
                if meta["mode"] == "single"
                else np.flatnonzero(prediction).tolist()
            )
            writer.writerow(
                [
                    record["path"],
                    "|".join(CLASSES[c] for c in record["labels"]),
                    "|".join(CLASSES[c] for c in predicted),
                ]
                + probability.tolist()
            )
    plot_confusion(result, run / "confusion_matrix.png")
    wrong = (
        np.flatnonzero(targets != predictions)
        if meta["mode"] == "single"
        else np.flatnonzero((targets != predictions).any(axis=1))
    )
    error_indices = wrong[: min(cam_count // 2, len(wrong))].tolist()
    indices = (
        error_indices
        + [i for i in range(len(dataset)) if i not in error_indices][
            : max(0, cam_count - len(error_indices))
        ]
    )
    cam_dir, cam_index = run / "gradcam", []
    cam_dir.mkdir(exist_ok=True)
    for i in indices:
        x, _, _ = dataset[i]
        c = int(probabilities[i].argmax())
        heatmap = gradcam(
            model, cam_layer(model, meta["model"]), x.unsqueeze(0).to(device), c
        )
        with Image.open(dataset.root / dataset.records[i]["path"]) as im:
            displayed = Letterbox(cfg["image_size"])(
                ImageOps.exif_transpose(im).convert("RGB")
            )
        filename = f"sample_{i:04d}.png"
        overlay(displayed, heatmap).save(cam_dir / filename)
        cam_index.append(
            {
                "image": dataset.records[i]["path"],
                "file": filename,
                "target_class": CLASSES[c],
                "true_classes": [CLASSES[k] for k in dataset.records[i]["labels"]],
                "is_error": bool(i in wrong),
            }
        )
    write_json(cam_dir / "index.json", cam_index)
    result["error_count"] = len(wrong)
    write_json(run / "evaluation.json", result)
    return result


def plot_confusion(result, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(result["confusion_matrix"])
    if result["mode"] == "single":
        fig, axis = plt.subplots(figsize=(9, 8))
        plots = [(axis, matrix, CLASSES, "Confusion matrix")]
    else:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        plots = [
            (ax, mat, ["absent", "present"], name)
            for ax, mat, name in zip(axes.flat, matrix, CLASSES)
        ]
    for ax, mat, labels, title in plots:
        ax.imshow(mat, cmap="Blues")
        ax.set(
            xticks=range(len(labels)),
            yticks=range(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="True",
            title=title,
        )
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        for row in range(len(labels)):
            for col in range(len(labels)):
                ax.text(
                    col,
                    row,
                    str(mat[row, col]),
                    ha="center",
                    va="center",
                    color="white" if mat[row, col] > mat.max() / 2 else "black",
                )
    fig.tight_layout()
    fig.savefig(destination, dpi=130)
    plt.close(fig)
