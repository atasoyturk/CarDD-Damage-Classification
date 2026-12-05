# CENG481 — Araç Hasarı Sınıflandırma

CarDD üzerinde sıfırdan küçük CNN ile ImageNet ön eğitimli ResNet-18 karşılaştırması.
Proje, `ceng481_project_proposal.pdf` kapsamına göre hazırlanmıştır.

**Mevcut durum:** Proposal kapsamındaki proje tamamlandı. Gerçek CarDD verisiyle üç deney RTX 2070 SUPER üzerinde çalıştırıldı;
12 sayfalık PDF raporu, eğitilmiş modeller, Gradio demosu ve doğrulama kayıtları hazır.
`runs/smoke*` çıktıları yalnızca sentetik yazılım testleridir; teslim edilecek başarı sonuçları değildir.

| Gerçek deney | Test accuracy | Test macro-F1 | Eğitim süresi |
|---|---:|---:|---:|
| Küçük CNN + yatay çevirme | %67,95 | 0,5310 | 100,8 sn |
| ImageNet ResNet-18 | %88,03 | 0,7919 | 138,0 sn |
| Küçük CNN, veri artırmasız | %71,37 | 0,5936 | 98,4 sn |

Test kümesi 234 fotoğraftır. Tek bir yakın kopyanın eğitim sürümü dışlandıktan sonra 1.731 train ve 504 val fotoğrafı kullanıldı.
Demo modeli testten önce validation macro-F1 ile ResNet-18 olarak seçildi. Veri artırmasız CNN bu koşulda daha iyi çıktı;
tek seed üzerinden genel veya istatistiksel üstünlük iddiası yapılmadı.
PDF: `output/pdf/CENG481_Proje_Raporu.pdf` (ayrıca `runs/final/report/report.pdf`).
Teslim: `delivery/ceng481_final.zip`. Kontrol kanıtları: `checks/final_verification.json`, `checks/pytest.xml`, `checks/browser.json`.

## Kapsam

- Altı sınıf: dent, scratch, crack, shattered glass, broken lamp, flat tire.
- Resmî train/val/test ayrımlarını koruyan COCO → fotoğraf etiketi dönüşümü.
- Öncelik tek hasar türü içeren fotoğraflar; yetersiz train/val desteğinde çok etiketli sınıflandırma.
- Küçük CNN, iki aşamalı ResNet-18, CNN veri artırma ablasyonu.
- Accuracy, macro-F1, sınıf bazında precision/recall/F1, eğitim süresi, öğrenme eğrileri, confusion matrix, Grad-CAM.
- Yerel Gradio demosu ve ölçülmüş çıktılardan üretilen taşınabilir HTML raporu.

Nesne tespiti, YOLO, onarım maliyeti, hasar şiddeti ve hasarsız sınıfı bu projede yoktur.

## Kurulum

Python 3.10+ gerekir. Komutları proje ana klasöründe çalıştırın.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
```

Bu çalışma klasöründe `.venv` kurulmuştur; yeniden oluşturmak gerekmez.
Gerçek deneyler için RTX 2070 SUPER üzerinde CUDA 12.4 uyumlu PyTorch 2.6.0 ve torchvision 0.21.0 kullanılır.
GPU ortamının sürümleri `requirements-lock-gpu.txt` içinde kayıtlıdır.
Aktivasyon zorunlu değildir. Aşağıdaki `python` komutlarında Windows'ta gerekirse `.\.venv\Scripts\python.exe` kullanın.
`requirements-lock-cpu.txt` doğrulanan Windows/CPU ortamını kaydeder. GPU/Colab için bu CPU kilidini kullanmayın.
Colab not defteri `notebooks/CENG481_Colab.ipynb` içindedir; ortamın mevcut uyumlu GPU torch/torchvision kurulumunu kullanır.

## 1. Veriyi edinme ve hazırlama

[Resmî CarDD sayfası](https://cardd-ustc.github.io/) lisans formu doldurup erişim istemeyi belirtir.
[Sayfanın Drive bağlantısı](https://drive.google.com/file/d/1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx/view).
Veri lisansını veri sağlayıcıyla tamamlayın. Ham veriyi GitHub'a veya teslim ZIP'ine eklemeyin.

Arşivi açınca beklenen yapı:

```text
data/raw/CarDD_COCO/
  annotations/instances_train2017.json
  annotations/instances_val2017.json
  annotations/instances_test2017.json
  train2017/
  val2017/
  test2017/
```

```bash
python -m vehicle_damage prepare --data-root CarDD_release --output data/processed_clean --exclusions configs/exclusions.json
```

Araç `CarDD_COCO` alt klasörünü bulur. Resmî kategori adları (`glass shatter`, `lamp broken`, `tire flat`) proposal adlarına eşlenir;
kategori kimliklerinin 1'den başlaması varsayılmaz. Her fotoğraftaki benzersiz hasar sınıfları kullanılır.
Birden fazla aynı sınıf kutusu tek etiketi bozmamaktadır.

Varsayılan otomatik seçim: her sınıfta en az **30 train, 5 val** tek tür fotoğraf varsa single; aksi halde multi.
Bunlar proposal'ın verdiği sayılar değil, deneyden önce tanımlanmış başlangıç eşikleridir.
Test kümesinin desteği mod seçimini etkilemez; sınıf başına 5'in altı uyarı olarak kaydedilir.
Yetersiz veriyle sonuçların belirsizliği raporda tartışılmalıdır.

Çıktılar: `manifest.json`, `class_distribution.csv`, `class_samples.png`, `invalid_records.json`, `duplicates.json`.
Bozuk görsel, geçersiz etiket veya splitler arası aynı piksel kopyası bulunursa hazırlık durur.
Splitler otomatik yeniden dağıtılmaz, sorunlu kayıtlar sessizce atılmaz.
Yakın kopya adayları dHash ile raporlanır; tüm yeniden boyutlandırılmış/kırpılmış kopyaların bulunması garanti edilmez.

Örnekleri ve `duplicates.json` adaylarını inceleyin. Gerçek inceleme tamamlandıktan sonra `data/processed_clean/data_review.json` kaydı oluşturun:

```json
{
  "completed": true,
  "manifest_sha256": "INCELENEN_MANIFEST_DOSYASININ_SHA256_DEGERI",
  "reviewer": "İnceleyen kişinin adı",
  "notes": "Kontrol edilen örnekler, yakın kopya kararları ve etiket kalitesi bulguları"
}
```

SHA-256: Windows'ta `Get-FileHash data/processed_clean/manifest.json -Algorithm SHA256`; değer küçük harfle yazılmalıdır.
Gerçek kopya bulunursa inceleme tamamlandı demeyin; veri kaynağı/split sorunu çözülmeden nihai sonuç çıkarmayın.

Bu veri sürümünde dört dHash adayından biri gerçek yakın kopyadır:
`train2017/000473.jpg` ve `val2017/000790.jpg`, aynı kırık cam fotoğrafının farklı parlaklık sürümleridir.
`configs/exclusions.json` yalnızca eğitimdeki kopyayı dışlar. Orijinal dosyalar ve diğer split atamaları korunur.
İlk denetim `data/processed`, eğitimde kullanılacak temiz manifest `data/processed_clean` altındadır.
Aşağıdaki komutlardaki manifest yolunu **data/processed_clean/manifest.json** olarak kullanın.
Deterministik boyutlandırılan küçük görüntüler RAM'de önbelleğe alınır; rastgele yatay çevirme her erişimde yeniden uygulanır.
Her süreçte ilk bütünlük kontrolü piksel hash'lerini doğrular; aynı süreçte boyutu/mtime'ı değişmeyen dosyalar tekrar çözülmez.

## 2. Üç deneyi çalıştırma

```bash
python -m vehicle_damage suite --manifest data/processed_clean/manifest.json --config configs/experiment.json --output runs/final
```

Bu komut sırasıyla CNN, ResNet-18 ve veri artırmasız CNN eğitir. Tüm eğitimler bitince test değerlendirmelerini ve raporu üretir.
ResNet-18 ilk gerçek çalıştırmada resmî Torchvision ImageNet ağırlıklarını indirir (~45 MB); internet gerekir.
İndirme başarısızsa rastgele ağırlığa sessizce geçilmez.

Varsayılan ayarlar: 224×224, batch 32, seed 42, CNN 20 epoch, ResNet başlık 5 + fine-tuning 15 epoch.
Öğrenme oranları CNN/başlık için 0.001, fine-tuning için 0.0001; AdamW weight decay 0.0001; CNN dropout 0.3.
Tek etiketli mod cross entropy, çok etiketli mod BCEWithLogitsLoss kullanır. Çok etiketli eşik deney öncesi 0.5'tir.
En iyi model **validation macro-F1** ile seçilir; test sonuçları ayar seçmek için kullanılmaz.
Yatay çevirme yalnızca eğitimde uygulanır. Tam fotoğraf dolgu ile boyutlandırılır; hasarı silebilecek rastgele kırpma yapılmaz.

Ara aşamaları ayrı çalıştırmak veya kesilen suite'in kalan deneyini tamamlamak için:

```bash
python -m vehicle_damage train --model cnn --manifest data/processed_clean/manifest.json --config configs/experiment.json --output runs/manual/cnn
python -m vehicle_damage train --model resnet18 --manifest data/processed_clean/manifest.json --config configs/experiment.json --output runs/manual/resnet18
python -m vehicle_damage train --model cnn --no-augmentation --manifest data/processed_clean/manifest.json --config configs/experiment.json --output runs/manual/cnn_no_aug
python -m vehicle_damage evaluate --manifest data/processed_clean/manifest.json --run runs/manual/cnn
python -m vehicle_damage evaluate --manifest data/processed_clean/manifest.json --run runs/manual/resnet18
python -m vehicle_damage evaluate --manifest data/processed_clean/manifest.json --run runs/manual/cnn_no_aug
python -m vehicle_damage report --manifest data/processed_clean/manifest.json --runs runs/manual --output runs/manual/report
```

Var olan deney klasörü üzerine yazılmaz. Test sonucu yeniden değerlendirilerek üzerine yazılmaz.
Kesilen eğitimin optimizer/epoch devam özelliği yoktur; o deneyi yeni klasörde yeniden başlatın.
Farklı bilgisayarda manifesti korumak için `train/evaluate/suite --data-root YENI_CARDD_COCO_YOLU` kullanın.
Görsel parmak izleri eğitim ve test öncesinde kontrol edilir.

## 3. Sonuçlar ve demo

Her deney klasöründe:

```text
best.pt                  en iyi doğrulama checkpoint'i
run.json                 ayarlar, ortam, süre ve veri kimliği
history.csv              epoch bazında eğitim/doğrulama ölçümleri
learning_curves.png      loss, accuracy ve macro-F1 eğrileri
evaluation.json          test ölçümleri
test_predictions.csv     fotoğraf bazında gerçek/tahmin/skor
confusion_matrix.png     tek etiketli 6×6 veya altı adet 2×2 matris
gradcam/                 örnekler ve hedef/gerçek etiket indeksi
```

`runs/final/report/report.html` görselleri içine gömer; tek dosya halinde açılabilir ve tarayıcıdan PDF olarak yazdırılabilir.
`completion.json` eksik işleri bildirir. Mevcut sonuçların yorumları `runs/final/discussion.json` içinde tamamlanmıştır.
Yeni deneyler yaparsanız `discussion.json` oluşturun; `model_comparison`, `error_analysis`,
`augmentation`, `gradcam`, `limitations` alanlarına sonuçlara özgü yorumları metin olarak yazın.
`report` komutunu yeniden çalıştırın. Bu alanlar boşken final paket üretilmez.

Seed sabittir ancak CUDA adaptive average pooling geri yayılımı tam deterministik değildir;
aynı cihazda bile küçük sayısal farklar oluşabilir. Bu sınırlılık deney raporunda belirtilmelidir.

```bash
python -m vehicle_damage demo --checkpoint runs/final/resnet18/best.pt
```

Tarayıcı: `http://127.0.0.1:7860`. Kapatma: terminalde Ctrl+C.
Windows'ta kısayol: `powershell -ExecutionPolicy Bypass -File .\run_demo.ps1`.
Bu script yalnızca bu işlem için çalışır ve doğrulama sonucuna göre seçilmiş modeli açar; sistem yürütme ilkesini değiştirmez.
Demo modeli belirlerken doğrulama sonuçlarını kullanın; test skoruna göre model seçmeyin.
Demo yereldir; otomatik internete yayınlama veya fotoğraf yükleme yapmaz.
Gradio güven skorları kalibrasyon garantisi değildir. Grad-CAM renkleri hasar kutusu/sınırı değildir.

## 4. Kontroller ve teslim

```bash
python -m pytest -q --junitxml=checks/pytest.xml
python scripts/smoke.py --output runs/smoke
python scripts/smoke.py --output runs/smoke_multi --multi
python scripts/package_submission.py --output delivery/ceng481_source.zip
```

Son komut **kaynak kod paketi** oluşturur. Gerçek deneyler tamamlanmadan nihai proje teslimi değildir.
Gerçek sonuçlar, veri inceleme kaydı ve rapor tamamlandığında:

```bash
python scripts/package_submission.py --runs runs/final --prepared data/processed_clean --output delivery/ceng481_final.zip
```

Paketleyici eksik/sentetik deneylerde nihai paketi reddeder. Ham veri ve `.venv` pakete girmez.
Mevcut teslim dosyası hazırlanmıştır; yeniden çalıştırmak için farklı bir çıktı adı kullanın.
Teslim kapsamı ve deney protokolü: `docs/DELIVERY_CHECKLIST.md`, `docs/EXPERIMENT_PROTOCOL.md`.

## Kaynaklar

- [CarDD, Wang et al., IEEE T-ITS 2023](https://cardd-ustc.github.io/), DOI: 10.1109/TITS.2023.3258480.
- [ResNet, He et al., CVPR 2016](https://arxiv.org/abs/1512.03385).
- [Torchvision ResNet-18 ağırlıkları](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [PyTorch transfer learning eğitimi](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
- [Grad-CAM, Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391).
