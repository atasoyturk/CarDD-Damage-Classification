import numpy as np
import pytest
import torch

from vehicle_damage.gradcam import gradcam
from vehicle_damage.metrics import calculate_metrics
from vehicle_damage.models import build_model, cam_layer, set_phase


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_forward_and_gradcam(name):
    model = build_model(name).eval()
    x = torch.randn(1, 3, 32, 32)
    assert model(x).shape == (1, 6)
    heatmap = gradcam(model, cam_layer(model, name), x, 3)
    assert heatmap.shape == (32, 32)
    assert np.isfinite(heatmap).all()
    assert 0 <= heatmap.min() <= heatmap.max() <= 1
    assert len(cam_layer(model, name)._forward_hooks) == 0


def test_head_training_freezes_backbone_and_batchnorm():
    model = build_model("resnet18")
    set_phase(model, "resnet18", "head")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    loss = torch.nn.functional.cross_entropy(
        model(torch.randn(2, 3, 32, 32)), torch.tensor([0, 1])
    )
    loss.backward()
    optimizer.step()
    assert all(
        torch.equal(value, before[name])
        for name, value in model.state_dict().items()
        if not name.startswith("fc.")
    )
    assert not torch.equal(model.fc.weight, before["fc.weight"])
    set_phase(model, "resnet18", "finetune")
    assert all(p.requires_grad for p in model.parameters())
    assert model.bn1.training


def test_macro_f1_includes_missing_classes():
    result, _ = calculate_metrics([0, 0], [[1, 0, 0, 0, 0, 0]] * 2, "single")
    assert result["accuracy"] == 1
    assert result["macro_f1"] == pytest.approx(1 / 6)
    assert np.asarray(result["confusion_matrix"]).shape == (6, 6)


def test_multilabel_subset_accuracy_not_element_accuracy():
    y = [[1, 1, 0, 0, 0, 0]]
    result, _ = calculate_metrics(y, [[0.9, 0.1, 0.1, 0.1, 0.1, 0.1]], "multi")
    assert result["accuracy"] == 0
    assert result["label_accuracy"] == pytest.approx(5 / 6)
    assert np.asarray(result["confusion_matrix"]).shape == (6, 2, 2)
