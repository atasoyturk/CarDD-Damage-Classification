# CarDD Araç Hasarı Sınıflandırma

Araç fotoğraflarındaki hasar türünü sınıflandıran bir derin öğrenme projesi (CENG481).
[CarDD](https://cardd-ustc.github.io/) veri kümesinde sıfırdan eğitilen küçük bir CNN ile ImageNet ön eğitimli ResNet-18 karşılaştırılır.

Altı sınıf vardır: dent, scratch, crack, shattered glass, broken lamp ve flat tire.
Hasarın konumu, şiddeti, onarım maliyeti ve hasarsız araçlar kapsam dışıdır.

![Gradio demosu: sınıf skorları ve Grad-CAM](docs/images/demo.png)

## Sonuçlar

| Deney | Test accuracy | Test macro-F1 | Eğitim süresi |
|---|---:|---:|---:|
| Küçük CNN | %67,95 | 0,5310 | 100,8 sn |
| ResNet-18 (ImageNet) | **%88,03** | **0,7919** | 138,0 sn |
| Küçük CNN, veri artırmasız | %71,37 | 0,5936 | 98,4 sn |

Sonuçlar 234 test fotoğrafı, tek seed ve RTX 2070 SUPER ile ölçülmüştür; istatistiksel üstünlük iddiası taşımaz.
Veri, eğitilmiş modeller ve deney çıktıları depoda yer almaz.

## Kurulum

Python 3.10+ gerekir. GPU için önce [CUDA uyumlu PyTorch](https://pytorch.org/get-started/locally/) kurun.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Doğrulanmış Windows ortamlarının tam sürümleri `requirements-lock-cpu.txt` ve `requirements-lock-gpu.txt` dosyalarındadır.

## Kullanım

CarDD'yi [resmî sayfadan](https://cardd-ustc.github.io/) lisansını kabul ederek indirin ve `CarDD_release/` klasörüne açın.

```bash
# 1. Veriyi doğrula ve hazırla
python -m vehicle_damage prepare --data-root CarDD_release --exclusions configs/exclusions.json

# 2. Üç deneyi eğit, test et ve raporla
python -m vehicle_damage suite --output runs/final

# 3. Demoyu aç: http://127.0.0.1:7860
python -m vehicle_damage demo --checkpoint runs/final/resnet18/best.pt
```

Google Colab için `notebooks/CENG481_Colab.ipynb` dosyasını kullanın.

## Proje yapısı

```text
configs/             deney ayarları ve belgelenmiş veri dışlamaları
docs/                kullanım kılavuzu ve deney protokolü
notebooks/           Colab not defteri
scripts/             inceleme, doğrulama ve paketleme araçları
src/vehicle_damage/  veri hazırlama, eğitim, değerlendirme, rapor ve demo
tests/               sentetik veriyle çalışan testler
```

## Geliştirme

```bash
ruff check . && ruff format --check .
pytest -q
```

## Belgeler ve kaynaklar

- [Kullanım kılavuzu](docs/GUIDE.md): aşamaları tek tek çalıştırma, çıktılar, inceleme kayıtları ve teslim paketi
- [Deney protokolü](docs/EXPERIMENT_PROTOCOL.md): tasarım kararları, veri denetimi ve sınırlılıklar
- [CarDD, Wang et al., IEEE T-ITS 2023](https://doi.org/10.1109/TITS.2023.3258480)
- [ResNet, He et al., CVPR 2016](https://arxiv.org/abs/1512.03385)
- [Grad-CAM, Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391)
