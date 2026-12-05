"""Package source and optionally verified real experiment artifacts; never bundle raw data."""

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="delivery/ceng481_source.zip")
    parser.add_argument(
        "--runs", help="Real suite directory; omitted for a source-only package"
    )
    parser.add_argument("--prepared", default="data/processed_clean")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError(f"Package already exists: {destination}")
    paths = []
    for folder in [
        "src/vehicle_damage",
        "configs",
        "scripts",
        "tests",
        "notebooks",
        "docs",
        "checks",
    ]:
        paths.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
    for name in [
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements-lock-cpu.txt",
        "requirements-lock-gpu.txt",
        "run_demo.ps1",
        ".gitignore",
        "ceng481_project_proposal.pdf",
    ]:
        if (ROOT / name).is_file():
            paths.append(ROOT / name)
    archive_entries = [(p, p.relative_to(ROOT).as_posix()) for p in paths]
    status = {
        "source_package": True,
        "real_experiments_included": False,
        "note": "Code and software verification only. Real CarDD training is required before final academic submission.",
    }
    if args.runs:
        from vehicle_damage.report import report

        runs, prepared = Path(args.runs).resolve(), Path(args.prepared).resolve()
        result = report(prepared / "manifest.json", runs, runs / "report")
        if result["pending"]:
            raise ValueError(
                "Final submission blocked: " + "; ".join(result["pending"])
            )
        for name in ["cnn", "resnet18", "cnn_no_aug", "report"]:
            folder = runs / name
            archive_entries.extend(
                (p, "runs/final/" + p.relative_to(runs).as_posix())
                for p in folder.rglob("*")
                if p.is_file()
            )
        archive_entries.append((runs / "discussion.json", "runs/final/discussion.json"))
        if (runs / "demo_selection.json").exists():
            archive_entries.append(
                (runs / "demo_selection.json", "runs/final/demo_selection.json")
            )
        archive_entries.extend(
            (p, "data/processed_clean/" + p.name)
            for p in prepared.iterdir()
            if p.is_file()
        )
        status = {
            "source_package": True,
            "real_experiments_included": True,
            "note": "Review the generated report's academic interpretation before submission. Raw data is excluded.",
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, name in sorted(archive_entries, key=lambda item: item[1]):
            archive.write(source, name)
        archive.writestr("PACKAGE_STATUS.json", json.dumps(status, indent=2))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive verification failed")
        print(f"Verified {len(archive.namelist())} files: {destination}")


if __name__ == "__main__":
    main()
