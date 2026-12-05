"""Offline integration check. These synthetic images are NOT the CarDD dataset."""

import argparse
import sys
from pathlib import Path

import torch

from vehicle_damage.common import write_json
from vehicle_damage.evaluate import evaluate
from vehicle_damage.prepare import prepare
from vehicle_damage.report import report
from vehicle_damage.train import train

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / "tests"))
    from conftest import make_coco

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/smoke")
    parser.add_argument("--multi", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory")
    torch.set_num_threads(2)
    raw = make_coco(output / "synthetic_raw", multi=args.multi)
    prepare(raw, output / "prepared", min_train=1, min_val=1)
    manifest = output / "prepared/manifest.json"
    cfg = {
        "image_size": 32,
        "batch_size": 6,
        "cnn_epochs": 1,
        "head_epochs": 1,
        "finetune_epochs": 1,
        "device": "cpu",
    }
    write_json(
        output / "SMOKE_ONLY.json",
        {
            "real_dataset": False,
            "purpose": "software integration test, not scientific performance",
        },
    )
    for name, model, aug in [
        ("cnn", "cnn", True),
        ("resnet18", "resnet18", True),
        ("cnn_no_aug", "cnn", False),
    ]:
        train(manifest, output / name, model, {**cfg, "augmentation": aug}, smoke=True)
        evaluate(manifest, output / name, cam_count=4)
    print(report(manifest, output, output / "report"))


if __name__ == "__main__":
    main()
