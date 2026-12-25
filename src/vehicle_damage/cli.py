"""Command-line entry point for every project stage."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CENG481 — CarDD image classification")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser(
        "prepare", help="Validate COCO data, preserve official splits"
    )
    prepare_parser.add_argument("--data-root", required=True)
    prepare_parser.add_argument("--output", default="data/processed_clean")
    prepare_parser.add_argument(
        "--mode", choices=["auto", "single", "multi"], default="auto"
    )
    prepare_parser.add_argument("--min-train", type=int, default=30)
    prepare_parser.add_argument("--min-val", type=int, default=5)
    prepare_parser.add_argument("--min-test", type=int, default=5)
    prepare_parser.add_argument(
        "--exclusions", help="JSON path-to-reason mapping for documented exclusions"
    )
    for command in ["train", "suite"]:
        p = sub.add_parser(command)
        p.add_argument("--manifest", default="data/processed_clean/manifest.json")
        p.add_argument("--config", default="configs/experiment.json")
        p.add_argument("--data-root")
        p.add_argument("--output", required=True)
        p.add_argument(
            "--smoke",
            action="store_true",
            help="Offline software test only; never a real result",
        )
        if command == "train":
            p.add_argument("--model", required=True, choices=["cnn", "resnet18"])
            p.add_argument("--no-augmentation", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--manifest", default="data/processed_clean/manifest.json")
    p.add_argument("--run", required=True)
    p.add_argument("--data-root")
    p.add_argument("--device", default="auto")
    p.add_argument("--cam-count", type=int, default=12)
    p = sub.add_parser("report")
    p.add_argument("--manifest", default="data/processed_clean/manifest.json")
    p.add_argument("--runs", default="runs/final")
    p.add_argument("--output", default="runs/final/report")
    p = sub.add_parser("demo")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        from .common import read_json
        from .prepare import prepare

        result = prepare(
            args.data_root,
            args.output,
            args.mode,
            args.min_train,
            args.min_val,
            args.min_test,
            exclusions=read_json(args.exclusions) if args.exclusions else None,
        )
        result = {k: v for k, v in result.items() if k != "records"}
    elif args.command in {"train", "suite"}:
        from .common import read_json
        from .train import train

        cfg = read_json(args.config)
        if args.command == "train":
            if args.no_augmentation:
                cfg["augmentation"] = False
            result = train(
                args.manifest, args.output, args.model, cfg, args.data_root, args.smoke
            )
        else:
            from .common import write_json
            from .evaluate import evaluate
            from .report import report

            output = Path(args.output)
            if output.exists() and any(output.iterdir()):
                raise FileExistsError("Suite output must be a new empty folder")
            if not cfg.get("augmentation", True):
                raise ValueError("Suite baseline requires augmentation=true")
            for name, model, aug in [
                ("cnn", "cnn", True),
                ("resnet18", "resnet18", True),
                ("cnn_no_aug", "cnn", False),
            ]:
                train(
                    args.manifest,
                    output / name,
                    model,
                    {**cfg, "augmentation": aug},
                    args.data_root,
                    args.smoke,
                )
            # All experiment settings and training are finished before any test evaluation.
            validation_scores = {
                name: read_json(output / name / "run.json")["best_val_macro_f1"]
                for name in ["cnn", "resnet18"]
            }
            write_json(
                output / "demo_selection.json",
                {
                    "criterion": "validation macro-F1 only; selected before test evaluation",
                    "scores": validation_scores,
                    "selected_model": max(validation_scores, key=validation_scores.get),
                },
            )
            for name in ["cnn", "resnet18", "cnn_no_aug"]:
                evaluate(
                    args.manifest,
                    output / name,
                    args.data_root,
                    cfg.get("device", "auto"),
                )
            result = report(args.manifest, output, output / "report")
    elif args.command == "evaluate":
        from .evaluate import evaluate

        if args.cam_count < 0:
            parser.error("--cam-count must be >= 0")
        result = evaluate(
            args.manifest, args.run, args.data_root, args.device, args.cam_count
        )
    elif args.command == "report":
        from .report import report

        result = report(args.manifest, args.runs, args.output)
    else:
        from .demo import build_demo

        build_demo(args.checkpoint, args.allow_smoke).launch(
            server_name="127.0.0.1", server_port=args.port, share=False
        )
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))
