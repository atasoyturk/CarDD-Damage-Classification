# Kullanım kılavuzu

Kısa kurulum ve temel komutlar [README](../README.md) dosyasındadır. Tasarım kararlarının gerekçeleri [deney protokolündedir](EXPERIMENT_PROTOCOL.md).

## Veri hazırlama

Beklenen yapı aşağıdadır. `prepare`, verilen klasörün altında `CarDD_COCO` klasörünü kendisi bulur.

```text
CarDD_COCO/
  annotations/instances_{train,val,test}2017.json
  train2017/
  val2017/
  test2017/
```

Çıktılar `data/processed_clean/` klasörüne yazılır:

| Dosya | İçerik |
|---|---|
| `manifest.json` | seçilen fotoğraflar, etiketler, mod ve piksel parmak izleri |
| `class_distribution.csv` | split ve sınıf bazında fotoğraf sayıları |
| `class_samples.png` | her sınıftan bir eğitim örneği |
| `invalid_records.json` | bozuk veya geçersiz kayıtlar |
| `duplicates.json` | birebir kopyalar ve yakın kopya adayları |
| `excluded_records.json` | `--exclusions` ile dışlanan fotoğraflar |

Geçersiz kayıt veya splitler arası birebir kopya bulunursa hazırlık durur. Var olan manifestin üzerine yazılmaz.
CarDD'yi başka bir konuma taşırsanız `train`, `evaluate` ve `suite` komutlarına `--data-root` ile yeni yolu verin.

### İnceleme kaydı

`python scripts/review_dataset.py --prepared data/processed_clean` örnekleri ve yakın kopya adaylarını görselleştirir.
İnceleme bitince `data/processed_clean/data_review.json` dosyasını oluşturun; bu kayıt olmadan rapor tamamlanmış sayılmaz.

```json
{
  "completed": true,
  "manifest_sha256": "manifest.json dosyasının küçük harfli SHA-256 değeri",
  "reviewer": "İnceleyen kişi",
  "notes": "Kontrol edilen örnekler, kopya kararları ve etiket kalitesi bulguları"
}
```

## Deneyler

`suite` üç deneyi eğitir, tüm eğitimler bitince test eder ve raporu üretir. ResNet-18 ağırlıkları ilk çalıştırmada indirilir (~45 MB).
Aşamalar ayrı ayrı da çalıştırılabilir:

```bash
python -m vehicle_damage train --model cnn --output runs/manual/cnn
python -m vehicle_damage train --model resnet18 --output runs/manual/resnet18
python -m vehicle_damage train --model cnn --no-augmentation --output runs/manual/cnn_no_aug
python -m vehicle_damage evaluate --run runs/manual/cnn        # diğer iki deney için tekrarlayın
python -m vehicle_damage report --runs runs/manual --output runs/manual/report
```

Dolu bir deney klasörünün veya var olan test sonucunun üzerine yazılmaz. Yarıda kalan eğitim devam ettirilemez; yeni klasörde yeniden başlatın.

Her deney klasöründe:

| Dosya | İçerik |
|---|---|
| `best.pt` | en iyi doğrulama macro-F1 değerine sahip model |
| `run.json` | ayarlar, ortam, süre ve veri kimliği |
| `history.csv`, `learning_curves.png` | epoch bazında ölçümler |
| `evaluation.json`, `confusion_matrix.png` | test ölçümleri |
| `test_predictions.csv` | fotoğraf bazında gerçek etiket, tahmin ve skorlar |
| `gradcam/` | Grad-CAM örnekleri ve indeksi |

## Rapor

`report/report.html` görselleri içinde taşıyan tek dosyadır; `report/completion.json` eksik işleri listeler.
Raporu tamamlamak için `--runs` klasörünün içine `discussion.json` ekleyin ve `report` komutunu yeniden çalıştırın.
Dosyada şu metin alanları bulunmalıdır: `model_comparison`, `error_analysis`, `augmentation`, `gradcam`, `limitations`.

## Demo

Windows'ta `powershell -ExecutionPolicy Bypass -File .\run_demo.ps1`, doğrulama sonucuna göre seçilen modeli açar.
Demo yalnızca yerelde çalışır. Skorlar kalibre edilmiş olasılık, Grad-CAM renkleri de hasar sınırı değildir.

## Doğrulama ve teslim

```bash
python scripts/check_demo.py --checkpoint runs/final/resnet18/best.pt   # demoyu HTTP üzerinden dener
python scripts/review_results.py                                       # orijinal/Grad-CAM çiftlerini çizer
python scripts/verify_delivery.py                                      # test ölçümlerini yeniden hesaplar
python scripts/package_submission.py --output delivery/source.zip      # yalnızca kaynak kod
python scripts/package_submission.py --runs runs/final --output delivery/final.zip
```

Son komut eksik veya sentetik deneylerde paketi reddeder. Ham veri hiçbir pakete girmez.
