"""Local Gradio demo that shows class scores and a Grad-CAM overlay."""

import os
import threading

import torch
from PIL import ImageOps

from .common import CLASSES, TURKISH
from .data import Letterbox, transform
from .gradcam import gradcam, overlay
from .models import cam_layer
from .train import load_checkpoint


class Predictor:
    def __init__(self, checkpoint, allow_smoke=False):
        self.model, self.meta = load_checkpoint(checkpoint)
        if self.meta["smoke"] and not allow_smoke:
            raise ValueError(
                "Smoke checkpoint gerçek hasar tahmini için kullanılamaz. Eğitilmiş gerçek modeli seçin."
            )
        self.lock = threading.Lock()

    def __call__(self, image):
        if image is None:
            raise ValueError("Lütfen bir araç fotoğrafı yükleyin.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        cfg = self.meta["config"]
        x = transform(cfg["image_size"])(image).unsqueeze(0)
        with self.lock:
            with torch.no_grad():
                logits = self.model(x)
                probability = (
                    logits.softmax(1)
                    if self.meta["mode"] == "single"
                    else logits.sigmoid()
                )[0]
            top = int(probability.argmax())
            heatmap = gradcam(
                self.model, cam_layer(self.model, self.meta["model"]), x, top
            )
        scores = {
            f"{tr} ({en})": float(p) for tr, en, p in zip(TURKISH, CLASSES, probability)
        }
        if self.meta["mode"] == "single":
            summary = f"Tahmin: {TURKISH[top]} — model skoru %{float(probability[top]) * 100:.1f}"
        else:
            labels = [
                TURKISH[c] for c in range(6) if probability[c] >= cfg["threshold"]
            ]
            summary = "Tahminler: " + (
                ", ".join(labels)
                if labels
                else "Hiçbir sınıf eşik değerini aşmadı; bu hasarsız demek değildir."
            )
        summary += f"\nGrad-CAM hedefi: {TURKISH[top]}. Renkli alanlar modelin odaklandığı bölgeleri gösterir; hasar sınırı değildir."
        return scores, overlay(Letterbox(cfg["image_size"])(image), heatmap), summary


def build_demo(checkpoint, allow_smoke=False):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    predictor = Predictor(checkpoint, allow_smoke)

    def predict(image):
        if image is None:
            raise gr.Error("Lütfen bir araç fotoğrafı yükleyin.")
        return predictor(image)

    warning = (
        "**YAZILIM TESTİ: Sentetik veride eğitilmiş model; gerçek sonuç değildir.**\n\n"
        if predictor.meta["smoke"]
        else ""
    )
    return gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Araç fotoğrafı", height=320),
        outputs=[
            gr.Label(num_top_classes=6, label="Sınıf skorları"),
            gr.Image(type="pil", label="Grad-CAM", height=320),
            gr.Textbox(label="Sonuç", lines=4),
        ],
        title="Araç Hasarı Sınıflandırma · CENG481",
        description=warning
        + "Fotoğraf yükleyerek altı hasar türü için model skorlarını inceleyin. "
        "Skorlar kalibre edilmiş kesinlik ölçüsü değildir. Sistem hasarsız araçları veya araç dışı fotoğrafları ayırt edecek şekilde eğitilmemiştir.",
        flagging_mode="never",
        analytics_enabled=False,
        submit_btn="Sınıflandır",
        clear_btn="Temizle",
    )
