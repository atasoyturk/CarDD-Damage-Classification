"""Build the distributable Colab notebook using only the standard library."""

import json
from pathlib import Path


def main():
    cells = []

    def add(kind, source):
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": source.strip().splitlines(keepends=True),
        }
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)

    add(
        "markdown",
        """
# CENG481 — Vehicle Damage Classification
Sıfırdan CNN, ImageNet ResNet-18 ve veri artırma ablasyonu.

**Runtime → Change runtime type → GPU** seçin. CarDD lisans/erişim işlemini resmî sayfadan tamamlayın.
Bu not defteri sonuç uydurmaz; gerçek veriyi ve eğitimleri çalıştırmanız gerekir.
Veriyi veya modeli herkese açık bir servise otomatik yayınlamaz.
""",
    )
    add(
        "code",
        """
import sys, subprocess, pathlib, json, os, zipfile
import torch, torchvision
print('Python:', sys.version)
print('PyTorch:', torch.__version__, 'Torchvision:', torchvision.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU — GPU runtime seçin')
assert torch.cuda.is_available(), 'Gerçek eğitim için GPU runtime açın.'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
""",
    )
    add(
        "markdown",
        """
## Kaynak kodu yükle
`delivery/ceng481_source.zip` dosyasını seçin. Kod paketi ham veri içermez.
""",
    )
    add(
        "code",
        """
from google.colab import files
uploaded = files.upload()
source_zip = next((name for name in uploaded if name.endswith('.zip')), None)
assert source_zip, 'Kaynak ZIP dosyası gerekli.'
PROJECT = pathlib.Path('/content/ceng481')
PROJECT.mkdir(exist_ok=True)
assert not any(PROJECT.iterdir()), 'Klasör dolu; yeni Colab runtime kullanın.'
def safe_extract(archive_path, destination):
    destination = pathlib.Path(destination).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            target = (destination / entry.filename).resolve()
            assert target.is_relative_to(destination), 'Güvensiz ZIP yolu'
            assert (entry.external_attr >> 16) & 0o170000 != 0o120000, 'ZIP sembolik bağlantı içeriyor'
        archive.extractall(destination)
safe_extract(source_zip, PROJECT)
os.chdir(PROJECT)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev]'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
""",
    )
    add(
        "markdown",
        """
## Google Drive ve CarDD
CarDD ZIP'ini kendi Drive'ınıza koyun. Aşağıdaki yolu kendi dosyanıza göre düzenleyin.
Eğitim çıktıları Drive'da tutulur; runtime kapanınca kaybolmaz.
""",
    )
    add(
        "code",
        """
from google.colab import drive
drive.mount('/content/drive')
CARDD_ZIP = pathlib.Path('/content/drive/MyDrive/CENG481/CarDD_release.zip')
EXPERIMENT_ROOT = pathlib.Path('/content/drive/MyDrive/CENG481/experiment_01')
RAW = pathlib.Path('/content/cardd_data')
assert CARDD_ZIP.is_file(), f'Veri dosyasını bu yola koyun veya yolu düzeltin: {CARDD_ZIP}'
RAW.mkdir(exist_ok=True)
assert not any(RAW.iterdir()), 'Veri zaten açılmış; bu hücreyi tekrar çalıştırmayın.'
safe_extract(CARDD_ZIP, RAW)
EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
PREPARED = EXPERIMENT_ROOT / 'prepared'
RUNS = EXPERIMENT_ROOT / 'runs'
""",
    )
    add(
        "markdown",
        """
## Veriyi doğrula
Varsayılan otomatik seçim train≥30 ve val≥5 tek hasar türü fotoğrafına dayanır. Test görev seçmez.
Bozuk veri veya splitler arası birebir kopya varsa komut durur. Hata raporlarını inceleyin.
""",
    )
    add(
        "code",
        """
def run(*args):
    subprocess.run([sys.executable, '-m', 'vehicle_damage', *map(str, args)], check=True)
run('prepare', '--data-root', RAW, '--output', PREPARED, '--exclusions', PROJECT / 'configs/exclusions.json')
manifest_path = PREPARED / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
print('Mod:', manifest['mode'])
print(json.dumps(manifest['counts'], indent=2))
import pandas as pd
from IPython.display import display, Image as DisplayImage
display(pd.read_csv(PREPARED / 'class_distribution.csv'))
display(DisplayImage(filename=str(PREPARED / 'class_samples.png')))
duplicates = json.loads((PREPARED / 'duplicates.json').read_text())
print('Yakın kopya adayları:', len(duplicates['cross_split_near_candidates']))
display(pd.DataFrame(duplicates['cross_split_near_candidates']))
""",
    )
    add(
        "markdown",
        """
## Görsel ve etiket incelemesi
`class_samples.png`, COCO etiketleri ve tüm yakın kopya adaylarını inceleyin.
Aşağıdaki kod tüm aday çiftlerini görüntüler. Gerçek çapraz split kopyası varsa durun; split sorununu çözün.
""",
    )
    add(
        "code",
        """
from PIL import Image as PILImage
data_root = pathlib.Path(manifest['root'])
for candidate in duplicates['cross_split_near_candidates']:
    print(candidate)
    for key in ['left', 'right']:
        with PILImage.open(data_root / candidate[key]) as im:
            preview = im.copy()
            preview.thumbnail((450, 350))
            display(preview)
""",
    )
    add(
        "code",
        """
# Yalnızca gerçek incelemeden sonra değiştirin. Otomatik onay verilmez.
REVIEW_COMPLETED = False
REVIEWER = ''
REVIEW_NOTES = ''
assert REVIEW_COMPLETED and REVIEWER.strip() and REVIEW_NOTES.strip(), 'Görsel inceleme ve gerekçeli notlar gerekli.'
from vehicle_damage.common import file_hash, write_json
write_json(PREPARED / 'data_review.json', {
    'completed': True, 'manifest_sha256': file_hash(manifest_path),
    'reviewer': REVIEWER, 'notes': REVIEW_NOTES
})
""",
    )
    add(
        "markdown",
        """
## Yazılım kontrolü ve gerçek deneyler
Üç deney aynı ayarlar ve veriyle çalışır. Test yalnızca bütün eğitimlerden sonra kullanılır.
CNN 20 epoch; ResNet 5 başlık + 15 fine-tuning; ek deney CNN'de yatay çevirme kapalı.
Hata oluşursa logu inceleyin. Var olan run klasörü üzerine yazılmaz.
""",
    )
    add(
        "code",
        """
subprocess.run([sys.executable, '-m', 'pytest', '-q'], check=True)
run('suite', '--manifest', manifest_path, '--config', PROJECT / 'configs/experiment.json', '--output', RUNS)
""",
    )
    add(
        "markdown",
        """
## Sonuçlar, hata analizi ve Grad-CAM
HTML rapor, grafikleri içinde taşır. Dosyayı açıp gerçek hata örneklerini ve model farklarını yorumlayın.
Tek seed ile ölçülen farkı istatistiksel üstünlük olarak sunmayın.
""",
    )
    add(
        "code",
        """
display(pd.read_csv(RUNS / 'report/comparison.csv'))
print((RUNS / 'report/completion.json').read_text())
files.download(str(RUNS / 'report/report.html'))
for name in ['cnn', 'resnet18', 'cnn_no_aug']:
    print(name)
    display(DisplayImage(filename=str(RUNS / name / 'learning_curves.png')))
    display(DisplayImage(filename=str(RUNS / name / 'confusion_matrix.png')))
""",
    )
    add(
        "markdown",
        """
## Tek fotoğraf ile kontrol
Aşağıdaki örnek modeli test skoruna bakmadan, validation macro-F1 ile seçer.
Gradio demosunu bilgisayarda çalıştırmak için final ZIP'ini indirdikten sonra README'deki demo komutunu kullanın.
Colab'da herkese açık Gradio bağlantısı otomatik oluşturulmaz.
""",
    )
    add(
        "code",
        """
from vehicle_damage.demo import Predictor
names = ['cnn', 'resnet18']
chosen = max(names, key=lambda name: json.loads((RUNS/name/'run.json').read_text())['best_val_macro_f1'])
predictor = Predictor(RUNS/chosen/'best.pt')
photo = files.upload()
photo_path = next(iter(photo))
with PILImage.open(photo_path) as im:
    scores, heatmap, summary = predictor(im)
print(summary)
display(pd.Series(scores).sort_values(ascending=False))
display(heatmap)
""",
    )
    add(
        "markdown",
        """
## Teslim paketi
Paketleyici eksik/sentetik sonuçlarda final paketi üretmez. Raporun deneylere özgü akademik yorumunu son kez gözden geçirin.
Ham CarDD fotoğrafları pakete eklenmez; türetilmiş rapor/örnek görseller eğitim teslimi kapsamında lisansa göre kullanılmalıdır.
""",
    )
    add(
        "code",
        """
# Gözlemlediğiniz gerçek sonuçları ve hata örneklerini yorumlayın; alanları boş bırakmayın.
discussion = {
    'model_comparison': '',
    'error_analysis': '',
    'augmentation': '',
    'gradcam': '',
    'limitations': ''
}
assert all(value.strip() for value in discussion.values()), 'Gerçek deney yorumları gerekli.'
write_json(RUNS / 'discussion.json', discussion)
run('report', '--manifest', manifest_path, '--runs', RUNS, '--output', RUNS / 'report')
files.download(str(RUNS / 'report/report.html'))
""",
    )
    add(
        "code",
        """
FINAL_ZIP = EXPERIMENT_ROOT / 'ceng481_final.zip'
subprocess.run([sys.executable, 'scripts/package_submission.py', '--runs', str(RUNS),
                '--prepared', str(PREPARED), '--output', str(FINAL_ZIP)], check=True)
files.download(str(FINAL_ZIP))
""",
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "colab": {"name": "CENG481_Colab.ipynb"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    for i, cell in enumerate(cells):
        cell["id"] = f"ceng481-{i:02d}"
    destination = Path(__file__).resolve().parents[1] / "notebooks/CENG481_Colab.ipynb"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for cell in cells:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(destination), "exec")
    print(f"Generated and syntax-checked {len(cells)} notebook cells")


if __name__ == "__main__":
    main()
