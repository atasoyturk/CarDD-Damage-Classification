"""Check provenance and recompute headline metrics from saved test predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from vehicle_damage.common import CLASSES, file_hash, read_json, write_json
from vehicle_damage.metrics import calculate_metrics


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs/final")
    parser.add_argument("--manifest", default="data/processed_clean/manifest.json")
    parser.add_argument("--output", default="runs/final/verification.json")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    summary = {}
    expected_test = [r for r in manifest["records"] if r["split"] == "test"]
    for name in ["cnn", "resnet18", "cnn_no_aug"]:
        folder = Path(args.runs) / name
        run, result = (
            read_json(folder / "run.json"),
            read_json(folder / "evaluation.json"),
        )
        check(
            run["completed"] and not run["smoke"] and not result["smoke"],
            f"{name}: not a completed real experiment",
        )
        check(
            run["manifest_sha256"] == file_hash(args.manifest),
            f"{name}: trained on a different manifest",
        )
        check(
            result["checkpoint_sha256"] == file_hash(folder / "best.pt"),
            f"{name}: evaluation belongs to a different checkpoint",
        )
        check(run["test_used_for_training"] is False, f"{name}: test data was used")
        history = list(csv.DictReader((folder / "history.csv").open(encoding="utf-8")))
        expected_epochs = (
            run["config"]["cnn_epochs"]
            if name != "resnet18"
            else run["config"]["head_epochs"] + run["config"]["finetune_epochs"]
        )
        check(len(history) == expected_epochs, f"{name}: unexpected epoch count")
        best = max(history, key=lambda row: float(row["val_macro_f1"]))
        check(
            int(best["epoch"]) == run["best_epoch"]
            and abs(float(best["val_macro_f1"]) - run["best_val_macro_f1"]) < 1e-10,
            f"{name}: best epoch does not match the history",
        )
        if name == "resnet18":
            phases = [r["phase"] for r in history]
            check(run["pretrained"], f"{name}: ImageNet weights were not used")
            check(
                phases.count("head") == run["config"]["head_epochs"]
                and phases.count("finetune") == run["config"]["finetune_epochs"],
                f"{name}: training phases do not match the configuration",
            )
        predictions = list(
            csv.DictReader((folder / "test_predictions.csv").open(encoding="utf-8"))
        )
        check(
            [r["path"] for r in predictions] == [r["path"] for r in expected_test],
            f"{name}: predictions do not cover the test split",
        )
        probabilities = np.array(
            [[float(r[f"p_{c}"]) for c in CLASSES] for r in predictions]
        )
        if manifest["mode"] == "single":
            targets = [CLASSES.index(r["true_labels"]) for r in predictions]
        else:
            targets = [
                [int(c in r["true_labels"].split("|")) for c in CLASSES]
                for r in predictions
            ]
        measured, _ = calculate_metrics(
            targets, probabilities, manifest["mode"], run["config"]["threshold"]
        )
        for key in ["accuracy", "macro_f1"]:
            check(
                abs(measured[key] - result[key]) < 1e-10,
                f"{name}: recomputed {key} differs",
            )
        check(
            measured["confusion_matrix"] == result["confusion_matrix"],
            f"{name}: recomputed confusion matrix differs",
        )
        cams = read_json(folder / "gradcam/index.json")
        check(
            cams and all((folder / "gradcam" / r["file"]).is_file() for r in cams),
            f"{name}: Grad-CAM images are missing",
        )
        for image in ["learning_curves.png", "confusion_matrix.png"]:
            check((folder / image).is_file(), f"{name}: {image} is missing")
        summary[name] = {
            "epochs": len(history),
            "best_epoch": run["best_epoch"],
            "test_images": len(predictions),
            "accuracy": measured["accuracy"],
            "macro_f1": measured["macro_f1"],
            "gradcam_images": len(cams),
        }
    completion = read_json(Path(args.runs) / "report/completion.json")
    check(
        completion["experiments_complete"] and not completion["pending"],
        "The report still lists pending work",
    )
    write_json(
        args.output,
        {
            "passed": True,
            "manifest_sha256": file_hash(args.manifest),
            "experiments": summary,
        },
    )
    print(
        "All real experiments, provenance, checkpoint selection and independently recomputed test metrics verified."
    )


if __name__ == "__main__":
    main()
