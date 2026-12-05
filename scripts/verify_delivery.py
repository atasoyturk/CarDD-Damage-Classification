"""Check provenance and recompute headline metrics from saved test predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from vehicle_damage.common import CLASSES, file_hash, read_json, write_json
from vehicle_damage.metrics import calculate_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs/final")
    parser.add_argument("--manifest", default="data/processed_clean/manifest.json")
    parser.add_argument("--output", default="checks/final_verification.json")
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
        assert run["completed"] and not run["smoke"] and not result["smoke"]
        assert run["manifest_sha256"] == file_hash(args.manifest)
        assert result["checkpoint_sha256"] == file_hash(folder / "best.pt")
        assert run["test_used_for_training"] is False
        history = list(csv.DictReader((folder / "history.csv").open(encoding="utf-8")))
        expected_epochs = (
            run["config"]["cnn_epochs"]
            if name != "resnet18"
            else run["config"]["head_epochs"] + run["config"]["finetune_epochs"]
        )
        assert len(history) == expected_epochs
        best = max(history, key=lambda row: float(row["val_macro_f1"]))
        assert int(best["epoch"]) == run["best_epoch"]
        assert abs(float(best["val_macro_f1"]) - run["best_val_macro_f1"]) < 1e-10
        if name == "resnet18":
            assert run["pretrained"]
            assert [r["phase"] for r in history].count("head") == run["config"][
                "head_epochs"
            ]
            assert [r["phase"] for r in history].count("finetune") == run["config"][
                "finetune_epochs"
            ]
        predictions = list(
            csv.DictReader((folder / "test_predictions.csv").open(encoding="utf-8"))
        )
        assert [r["path"] for r in predictions] == [r["path"] for r in expected_test]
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
            assert abs(measured[key] - result[key]) < 1e-10
        assert measured["confusion_matrix"] == result["confusion_matrix"]
        cams = read_json(folder / "gradcam/index.json")
        assert cams and all((folder / "gradcam" / r["file"]).is_file() for r in cams)
        for image in ["learning_curves.png", "confusion_matrix.png"]:
            assert (folder / image).is_file()
        summary[name] = {
            "epochs": len(history),
            "best_epoch": run["best_epoch"],
            "test_images": len(predictions),
            "accuracy": measured["accuracy"],
            "macro_f1": measured["macro_f1"],
            "gradcam_images": len(cams),
        }
    completion = read_json(Path(args.runs) / "report/completion.json")
    assert completion["experiments_complete"] and not completion["pending"]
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
