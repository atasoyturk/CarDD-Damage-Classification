"""Produce a portable HTML report from measured artifacts, with no fabricated results."""

import base64
import csv
import html
from pathlib import Path

from .common import CLASSES, file_hash, read_json, write_json


def picture(path, caption):
    path = Path(path)
    if not path.is_file():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{data}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


def report(manifest_path, runs, output):
    manifest_path, output = Path(manifest_path), Path(output)
    manifest = read_json(manifest_path)
    required = ["cnn", "resnet18", "cnn_no_aug"]
    loaded, pending, parts = {}, [], []
    for name in required:
        folder = Path(runs) / name
        if not all(
            (folder / f).is_file()
            for f in [
                "run.json",
                "evaluation.json",
                "best.pt",
                "history.csv",
                "gradcam/index.json",
            ]
        ):
            pending.append(f"{name}: eğitim/değerlendirme dosyaları eksik")
            continue
        meta, evaluation = (
            read_json(folder / "run.json"),
            read_json(folder / "evaluation.json"),
        )
        if meta["manifest_sha256"] != file_hash(manifest_path):
            raise ValueError(f"{name}: farklı manifest; karşılaştırma reddedildi")
        if evaluation["checkpoint_sha256"] != file_hash(folder / "best.pt"):
            raise ValueError(f"{name}: checkpoint ile test sonucu uyuşmuyor")
        if meta["smoke"] or evaluation["smoke"]:
            pending.append(
                f"{name}: yalnızca sentetik yazılım testi; gerçek deney değil"
            )
        if not meta.get("completed"):
            pending.append(f"{name}: eğitim tamamlanmadı")
        if name == "resnet18" and not meta["pretrained"]:
            pending.append("ResNet-18 ImageNet ön eğitimi kullanılmamış")
        loaded[name] = (folder, meta, evaluation)
    if len(loaded) == 3:
        base = loaded["cnn"][1]["config"]
        for name in ["resnet18", "cnn_no_aug"]:
            cfg = loaded[name][1]["config"]
            different = [
                k
                for k in base
                if cfg[k] != base[k]
                and not (name == "cnn_no_aug" and k == "augmentation")
            ]
            if different:
                raise ValueError(
                    f"Fair comparison configuration mismatch: {name}: {different}"
                )
        if (
            not base["augmentation"]
            or loaded["cnn_no_aug"][1]["config"]["augmentation"]
        ):
            raise ValueError("Augmentation ablation is not configured correctly")
    review_path = manifest_path.parent / "data_review.json"
    review = read_json(review_path) if review_path.exists() else {}
    if (
        review.get("completed") is not True
        or review.get("manifest_sha256") != file_hash(manifest_path)
        or not review.get("reviewer", "").strip()
        or not review.get("notes", "").strip()
    ):
        pending.append(
            "Örnek etiket kalitesi ve yakın kopya adaylarının görsel inceleme kaydı eksik"
        )
    discussion_path = Path(runs) / "discussion.json"
    discussion = read_json(discussion_path) if discussion_path.exists() else {}
    discussion_fields = {
        "model_comparison": "Model karşılaştırması",
        "error_analysis": "Hata analizi",
        "augmentation": "Veri artırma deneyi",
        "gradcam": "Grad-CAM yorumu",
        "limitations": "Sınırlılıklar",
    }
    if not all(
        isinstance(discussion.get(k), str) and discussion[k].strip()
        for k in discussion_fields
    ):
        pending.append(
            "Gerçek sonuçlara özgü discussion.json akademik yorumları tamamlanmadı"
        )
    status = (
        "TAMAMLANMAYI BEKLEYEN DENEY RAPORU" if pending else "ÖLÇÜLMÜŞ DENEY SONUÇLARI"
    )
    parts += [
        f"<h1>Araç Hasarı Sınıflandırma</h1><p class='subtitle'>CENG481 · Sıfırdan CNN ve ResNet-18 Transfer Learning</p><p class='status'>{status}</p>",
        "<p>Abdullah Oytun Dertli — 202111015 · Ata Soytürk — 202211063</p>",
        "<h2>1. Amaç ve kapsam</h2><p>CarDD fotoğraflarındaki altı hasar türünün fotoğraf düzeyinde sınıflandırılması. "
        "Amaç, iki modelin davranışlarını ortak veri ve değerlendirme düzeninde karşılaştırmaktır. Nesne tespiti, hasar şiddeti, "
        "onarım maliyeti ve hasarsız sınıfı kapsam dışıdır.</p>",
    ]
    if pending:
        parts.append(
            "<h2>Tamamlanması gerekenler</h2><ul>"
            + "".join(f"<li>{html.escape(p)}</li>" for p in pending)
            + "</ul>"
        )
    counts = manifest["counts"]
    if manifest.get("exclusions"):
        parts.append(
            "<h3>Belgelenmiş veri dışlamaları</h3>"
            + table(["Fotoğraf", "Gerekçe"], manifest["exclusions"].items())
        )
    if manifest.get("test_support_warnings"):
        parts.append(
            "<p><b>Düşük test desteği:</b> "
            + html.escape(", ".join(manifest["test_support_warnings"]))
            + ". Sınıf sonuçları az örneğe dayanmaktadır.</p>"
        )
    parts.append(
        f"<h2>2. Veri ve ön işleme</h2><p>Mod: <b>{manifest['mode']}</b>. "
        f"Kontrol edilen {counts.get('inspected_images', counts['all_images'])} fotoğraftan, {counts.get('excluded_images', 0)} belgelenmiş dışlama ve tek tür filtresi sonrası {counts['selected_images']} fotoğraf seçildi. "
        "Orijinal splitler korundu. Tek hasar türü seçimi kutu sayısına değil benzersiz sınıf sayısına dayanır. "
        "Otomatik mod seçimi yalnızca eğitim/doğrulama desteğini kullanır. Test sınıf desteği karar vermez.</p>"
    )
    parts.append(
        table(
            ["Sınıf", "Train", "Val", "Test"],
            [
                [c] + [counts["class_support"][s][i] for s in ["train", "val", "test"]]
                for i, c in enumerate(CLASSES)
            ],
        )
    )
    parts.append(
        "<p>Görüntüler en/boy oranı korunarak dolgu ile ortak boyuta getirilir; ImageNet ortalama/standart sapmasıyla normalize edilir. "
        "Sadece eğitimde rastgele yatay çevirme uygulanır. Rastgele kırpma küçük veya kenardaki hasarı kaldırabileceğinden kullanılmaz. "
        "Piksel SHA-256 ile birebir kopyalar, dHash ile yakın kopya adayları kontrol edilir; dHash tüm benzer kopyaları garanti etmez.</p>"
    )
    parts.append(
        picture(
            manifest_path.parent / "class_samples.png",
            "Eğitim kümesinden sınıf örnekleri",
        )
    )
    if review.get("notes"):
        parts.append(
            "<h3>Görsel veri incelemesi</h3><p>" + html.escape(review["notes"]) + "</p>"
        )
    parts.append(
        "<h2>3. Yöntem ve deney düzeni</h2><p>Küçük CNN: üç Conv2d–ReLU–MaxPool bloğu, adaptif havuzlama, iki Linear katmanı ve dropout. "
        "ResNet-18: ImageNet başlangıcı; önce yalnızca son katman, ardından düşük öğrenme oranıyla tüm ağ. "
        "Son katman evresinde BatchNorm istatistikleri de dondurulur. AdamW kullanılır. "
        "En iyi checkpoint doğrulama macro-F1 ile seçilir; test kümesi checkpoint veya hiperparametre seçmez. "
        "Tek etiketli modda cross entropy/softmax; çok etiketli modda BCEWithLogitsLoss/sigmoid ve önceden sabitlenen eşik kullanılır.</p>"
    )
    comparison_rows = []
    for name, (_, meta, result) in loaded.items():
        comparison_rows.append(
            [
                name,
                f"{result['accuracy']:.4f}",
                f"{result['macro_f1']:.4f}",
                f"{meta['training_seconds']:.1f}",
                meta["best_epoch"],
                "TEST" if meta["smoke"] else "CarDD",
            ]
        )
    parts.append(
        "<h2>4. Ölçülen sonuçlar</h2>"
        + table(
            [
                "Deney",
                "Accuracy",
                "Macro-F1",
                "Eğitim (sn)",
                "En iyi epoch",
                "Veri durumu",
            ],
            comparison_rows,
        )
    )
    if manifest["mode"] == "multi":
        parts.append(
            "<p>Çok etiketli accuracy, fotoğraftaki altı etiketin tamamının doğru olması gereken subset accuracy değeridir. "
            "Karışıklık matrisleri sınıf başına 2×2'dir. Sınıf skorlarının toplamı 1 olmak zorunda değildir.</p>"
        )
    if loaded:
        first = next(iter(loaded.values()))[1]
        parts.append(
            table(
                ["Model", "Parametre sayısı", "ImageNet başlangıcı"],
                [
                    [name, meta["parameter_count"], meta["pretrained"]]
                    for name, (_, meta, _) in loaded.items()
                ],
            )
        )
        parts.append(
            "<h3>Ortak ayarlar ve çalışma ortamı</h3>"
            + table(["Ayar", "Değer"], first["config"].items())
        )
        parts.append(table(["Ortam", "Değer"], first["environment"].items()))
    for name, (folder, meta, result) in loaded.items():
        parts.append(f"<h3>{html.escape(name)}</h3>")
        parts.append(
            table(
                ["Sınıf", "Precision", "Recall", "F1", "Support"],
                [
                    [c]
                    + [
                        f"{result['classification_report'][c][k]:.4f}"
                        for k in ["precision", "recall", "f1-score"]
                    ]
                    + [int(result["classification_report"][c]["support"])]
                    for c in CLASSES
                ],
            )
        )
        parts.append(
            picture(
                folder / "learning_curves.png", f"{name}: eğitim ve doğrulama eğrileri"
            )
        )
        parts.append(
            picture(folder / "confusion_matrix.png", f"{name}: test karışıklık matrisi")
        )
        parts.append(
            f"<p>Hatalı fotoğraf sayısı: {result['error_count']} / {result['n_images']}.</p>"
        )
        entries = read_json(folder / "gradcam/index.json")
        if (folder / "gradcam_review.png").exists():
            parts.append(
                picture(
                    folder / "gradcam_review.png",
                    f"{name}: orijinal görüntü ve Grad-CAM; üç yanlış ve üç doğru örnek",
                )
            )
        else:
            parts.append("<div class='cams'>")
            for entry in entries[:6]:
                parts.append(
                    picture(
                        folder / "gradcam" / entry["file"],
                        f"Gerçek: {', '.join(entry['true_classes'])}; CAM hedefi: {entry['target_class']}; hata: {entry['is_error']}",
                    )
                )
            parts.append("</div>")
    parts.append("<h2>5. Ek deney ve yorum</h2>")
    if len(loaded) == 3:
        cnn, resnet, ablation = (loaded[k][2]["macro_f1"] for k in required)
        parts.append(
            f"<p>ResNet-18 − CNN test macro-F1 farkı: {resnet - cnn:+.4f}. "
            f"Veri artırmalı CNN − veri artırmasız CNN farkı: {cnn - ablation:+.4f}. "
            "Bu farklar gözlemdir. Tek seed üzerinden istatistiksel üstünlük veya nedensellik iddiası kurulmaz. "
            "Sonuçlar tek bir seed ve sabit deney protokolü için geçerlidir.</p>"
        )
    parts.append(
        "<p>Model karşılaştırmasında sınıf desteği, sınıf bazında recall, eğitim/doğrulama kayıplarının ayrılması ve Grad-CAM odakları birlikte değerlendirilir. "
        "Ön eğitim farkı açıklayabilecek bir etkendir; çözünürlük, veri miktarı ve model kapasitesi de rol oynayabilir. "
        "Grad-CAM bir açıklama aracıdır, hasar konumunun doğrulanmış etiketi değildir.</p>"
    )
    for key, title in discussion_fields.items():
        if isinstance(discussion.get(key), str) and discussion[key].strip():
            parts.append(
                f"<h3>{title}</h3><p>"
                + html.escape(discussion[key]).replace("\n", "<br>")
                + "</p>"
            )
    parts.append(
        "<h2>6. Sınırlılıklar ve demo</h2><p>Altı hasar türü dışındaki girdiler ve hasarsız araçlar ayrı sınıf değildir. "
        "Güven skorları kalibre edilmemiştir. Gradio demosu yerel olarak fotoğraf, sınıf skorları ve Grad-CAM gösterir. "
        "Veri lisansı ayrı korunur; ham görüntüler teslim paketine eklenmez. Yakın kopyalar ve etiket kalitesi insan incelemesi gerektirir.</p>"
    )
    parts.append(
        "<h2>Kaynaklar</h2><ol><li>Wang, X., Li, W., Wu, Z. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. "
        "IEEE T-ITS, 24(7), 7202–7214. DOI: 10.1109/TITS.2023.3258480. <a href='https://cardd-ustc.github.io/'>CarDD</a>.</li>"
        "<li>He et al. (2016). Deep Residual Learning for Image Recognition. CVPR. <a href='https://arxiv.org/abs/1512.03385'>Makale</a>.</li>"
        "<li>Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV. "
        "<a href='https://arxiv.org/abs/1610.02391'>Makale</a>.</li>"
        "<li><a href='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html'>Torchvision ResNet-18</a>.</li></ol>"
    )
    output.mkdir(parents=True, exist_ok=True)
    style = "body{font:16px/1.6 Arial,sans-serif;color:#172638;max-width:1100px;margin:40px auto;padding:0 28px}h1,h2,h3{color:#123f52}h2{border-bottom:2px solid #bed8df;padding-top:18px}.subtitle{color:#486775}.status{background:#fff0c2;padding:16px}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px}td,th{padding:8px;border:1px solid #d6e0e5;text-align:left}th{background:#eaf1f4}figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{font-size:13px;color:#4d6170}.cams{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}@media print{body{margin:0;font-size:11pt}h2{break-after:avoid}figure,table{break-inside:avoid}.status{border:1px solid #999}}"
    style += "@media print{body{font-size:10.5pt;line-height:1.45;padding:0}h1,h2,h3{break-after:avoid}h2{padding-top:10px}p{orphans:3;widows:3}td,th{padding:6px}table{font-size:9.5pt}figure{margin:16px 0}figure img{max-height:220mm;object-fit:contain}ol{break-inside:avoid}}"
    (output / "report.html").write_text(
        "<!doctype html><html lang='tr'><meta charset='utf-8'><title>CENG481 Deney Raporu</title><style>"
        + style
        + "</style><body>"
        + "\n".join(parts)
        + "</body></html>",
        encoding="utf-8",
    )
    write_json(
        output / "completion.json",
        {"experiments_complete": not pending, "pending": pending, "runs": list(loaded)},
    )
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "experiment",
                "accuracy",
                "macro_f1",
                "training_seconds",
                "best_epoch",
                "data_status",
            ]
        )
        writer.writerows(comparison_rows)
    return {"report": str(output / "report.html"), "pending": pending}
