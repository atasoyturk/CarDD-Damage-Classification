"""Configuration checks, the training loop and checkpoint loading."""

import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from .common import CLASSES, device_for, file_hash, read_json, seed_all, write_json
from .data import DamageDataset, seed_worker
from .metrics import calculate_metrics
from .models import build_model, set_phase

DEFAULTS = {
    "seed": 42,
    "image_size": 224,
    "batch_size": 32,
    "workers": 0,
    "cnn_epochs": 20,
    "head_epochs": 5,
    "finetune_epochs": 15,
    "cnn_lr": 1e-3,
    "head_lr": 1e-3,
    "finetune_lr": 1e-4,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "augmentation": True,
    "threshold": 0.5,
    "device": "auto",
}


def validate_config(config):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    for key in [
        "image_size",
        "batch_size",
        "cnn_epochs",
        "head_epochs",
        "finetune_epochs",
    ]:
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (
        cfg["image_size"] < 32
        or not 0 <= cfg["dropout"] < 1
        or not 0 < cfg["threshold"] < 1
    ):
        raise ValueError("Invalid image_size/dropout/threshold")
    if (
        cfg["workers"] < 0
        or cfg["weight_decay"] < 0
        or any(cfg[k] <= 0 for k in ["cnn_lr", "head_lr", "finetune_lr"])
    ):
        raise ValueError("Invalid workers/learning rate/weight decay")
    return cfg


def loader(dataset, cfg, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["workers"],
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def epoch(model, batches, criterion, device, mode, optimizer=None):
    total_loss, count, targets, probabilities = 0.0, 0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, _ in batches:
            x, y = x.to(device), y.to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if optimizer:
                loss.backward()
                optimizer.step()
            probs = logits.softmax(1) if mode == "single" else logits.sigmoid()
            total_loss += loss.item() * len(x)
            count += len(x)
            targets.append(y.detach().cpu().numpy())
            probabilities.append(probs.detach().cpu().numpy())
    return total_loss / count, np.concatenate(targets), np.concatenate(probabilities)


def train(manifest_path, output, model_name, config=None, data_root=None, smoke=False):
    cfg = validate_config(config or {})
    seed_all(cfg["seed"])
    device, output = device_for(cfg["device"]), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(manifest_path)
    from .prepare import verify_manifest_images

    print(
        f"{model_name}: verifying {len(manifest['records'])} image fingerprints...",
        flush=True,
    )
    verify_manifest_images(manifest, data_root)
    print(f"{model_name}: starting on {device}; mode={manifest['mode']}", flush=True)
    datasets = {
        s: DamageDataset(manifest, s, cfg["image_size"], cfg["augmentation"], data_root)
        for s in ["train", "val"]
    }
    batches = {s: loader(ds, cfg, s == "train") for s, ds in datasets.items()}
    # Smoke exercises the architecture offline; it is explicitly not a transfer-learning experiment.
    model = build_model(
        model_name, cfg["dropout"], pretrained=model_name == "resnet18" and not smoke
    ).to(device)
    criterion = (
        nn.CrossEntropyLoss()
        if manifest["mode"] == "single"
        else nn.BCEWithLogitsLoss()
    )
    phases = (
        [("scratch", cfg["cnn_epochs"], cfg["cnn_lr"])]
        if model_name == "cnn"
        else [
            ("head", cfg["head_epochs"], cfg["head_lr"]),
            ("finetune", cfg["finetune_epochs"], cfg["finetune_lr"]),
        ]
    )
    metadata = {
        "model": model_name,
        "mode": manifest["mode"],
        "classes": CLASSES,
        "config": cfg,
        "manifest_sha256": file_hash(manifest_path),
        "pretrained": model_name == "resnet18" and not smoke,
        "smoke": smoke,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
        },
        "selection_metric": "validation macro-F1",
        "test_used_for_training": False,
    }
    write_json(output / "run.json", metadata)
    history, best_score, best_epoch, number = [], -1.0, 0, 0
    start = time.perf_counter()
    for phase, epochs, lr in phases:
        set_phase(model, model_name, phase)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=cfg["weight_decay"],
        )
        for _ in range(epochs):
            number += 1
            epoch_start = time.perf_counter()
            set_phase(model, model_name, phase)
            train_loss, y_train, p_train = epoch(
                model, batches["train"], criterion, device, manifest["mode"], optimizer
            )
            model.eval()
            val_loss, y_val, p_val = epoch(
                model, batches["val"], criterion, device, manifest["mode"]
            )
            train_metrics, _ = calculate_metrics(
                y_train, p_train, manifest["mode"], cfg["threshold"]
            )
            val_metrics, _ = calculate_metrics(
                y_val, p_val, manifest["mode"], cfg["threshold"]
            )
            row = {
                "epoch": number,
                "phase": phase,
                "lr": lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "seconds": time.perf_counter() - epoch_start,
            }
            history.append(row)
            if val_metrics["macro_f1"] > best_score:
                best_score, best_epoch = val_metrics["macro_f1"], number
                torch.save(
                    {
                        "state_dict": {
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                        "metadata": metadata,
                        "best_epoch": best_epoch,
                    },
                    output / "best.pt",
                )
            with (output / "history.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(
                f"{model_name} {phase} {number}: loss={train_loss:.4f}, val_macro_f1={val_metrics['macro_f1']:.4f}",
                flush=True,
            )
    metadata.update(
        {
            "training_seconds": time.perf_counter() - start,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_score,
            "completed": True,
        }
    )
    write_json(output / "run.json", metadata)
    plot_learning(history, output / "learning_curves.png")
    return metadata


def plot_learning(history, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["loss", "accuracy", "macro_f1"]):
        for split in ["train", "val"]:
            ax.plot(
                [r["epoch"] for r in history],
                [r[f"{split}_{metric}"] for r in history],
                label=split,
                marker="o",
                markersize=3,
            )
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=130)
    plt.close(fig)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    if meta["classes"] != CLASSES:
        raise ValueError("Checkpoint class order mismatch")
    model = build_model(meta["model"], meta["config"]["dropout"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), meta
