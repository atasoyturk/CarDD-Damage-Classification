import pytest
from PIL import Image

from conftest import make_coco
from vehicle_damage.demo import Predictor, build_demo
from vehicle_damage.common import read_json, write_json
from vehicle_damage.evaluate import evaluate
from vehicle_damage.prepare import prepare
from vehicle_damage.report import report
from vehicle_damage.train import train


@pytest.mark.parametrize("multi", [False, True])
def test_train_evaluate_checkpoint_demo_and_report(tmp_path, multi):
    raw = make_coco(tmp_path / "raw", multi=multi)
    prepared = tmp_path / "prepared"
    prepare(raw, prepared, min_train=1, min_val=1)
    manifest = prepared / "manifest.json"
    runs = tmp_path / "runs"
    cfg = {
        "image_size": 32,
        "batch_size": 6,
        "cnn_epochs": 1,
        "head_epochs": 1,
        "finetune_epochs": 1,
        "device": "cpu",
    }
    for name, model, aug in [
        ("cnn", "cnn", True),
        ("resnet18", "resnet18", True),
        ("cnn_no_aug", "cnn", False),
    ]:
        meta = train(
            manifest, runs / name, model, {**cfg, "augmentation": aug}, smoke=True
        )
        assert meta["completed"] and meta["test_used_for_training"] is False
        results = evaluate(manifest, runs / name, cam_count=2)
        assert results["n_images"] == 12
        assert (runs / name / "gradcam/index.json").is_file()
    with pytest.raises(FileExistsError):
        evaluate(manifest, runs / "cnn")
    with pytest.raises(ValueError, match="Smoke checkpoint"):
        Predictor(runs / "cnn/best.pt")
    predictor = Predictor(runs / "cnn/best.pt", allow_smoke=True)
    scores, cam, summary = predictor(Image.open(raw / "test2017/1.png"))
    assert len(scores) == 6 and cam.size == (32, 32) and "Tahmin" in summary
    with pytest.raises(ValueError, match="fotoğraf"):
        predictor(None)
    app = build_demo(runs / "cnn/best.pt", allow_smoke=True)
    assert app.config["mode"] == "interface"
    result = report(manifest, runs, runs / "report")
    assert result["pending"]  # synthetic runs must never become a final academic result
    text = (runs / "report/report.html").read_text(encoding="utf-8")
    assert "sentetik" in text and "base64," in text
    # A changed seed invalidates a claimed fair comparison, even when predictions exist.
    run_path = runs / "cnn_no_aug/run.json"
    changed = read_json(run_path)
    changed["config"]["seed"] += 1
    write_json(run_path, changed)
    with pytest.raises(ValueError, match="configuration mismatch"):
        report(manifest, runs, runs / "report")
