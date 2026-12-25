"""Grad-CAM heatmaps and their overlay on the input image."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gradcam(model, layer, image_tensor, class_index):
    activation = []
    handle = layer.register_forward_hook(
        lambda module, inputs, output: activation.append(output)
    )
    try:
        model.eval()
        # Input gradients keep CAM valid for frozen backbones too.
        x = image_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            gradients = torch.autograd.grad(
                logits[:, class_index].sum(), activation[0]
            )[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation[0]).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(
                cam, size=x.shape[-2:], mode="bilinear", align_corners=False
            )[0, 0]
            cam = cam - cam.min()
            cam = cam / cam.max().clamp_min(1e-8)
        return cam.detach().cpu().numpy()
    finally:
        handle.remove()


def overlay(image, heatmap):
    from matplotlib import colormaps

    rgb = (
        np.asarray(
            image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0])),
            dtype=np.float32,
        )
        / 255
    )
    color = colormaps["jet"](heatmap)[..., :3]
    return Image.fromarray(
        (np.clip(0.6 * rgb + 0.4 * color, 0, 1) * 255).astype(np.uint8)
    )
