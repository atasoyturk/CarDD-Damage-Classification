# Proposal–teslim eşlemesi

| Proposal gereksinimi | Uygulama | Gerçek teslim kanıtı |
|---|---|---|
| Veri incelemesi | `prepare.py` | class_distribution.csv, class_samples.png, invalid_records.json, data_review.json |
| COCO→fotoğraf etiketi | `prepare.py` | manifest.json, mode ve sınıf destekleri |
| Splitlerin korunması ve kopya kontrolü | `prepare.py` | duplicates.json, manifest splitleri, yakın aday incelemesi |
| Ortak ön işleme | `data.py` | aynı manifest, boyut ve normalizasyon |
| Sıfırdan CNN | `models.py`, `train.py` | cnn/best.pt, history.csv, run.json |
| ResNet-18 transfer learning | `models.py`, `train.py` | resnet18/best.pt, pretrained=true, head+finetune geçmişi |
| Metrikler ve karşılaştırma | `metrics.py`, `evaluate.py` | üç evaluation.json, confusion matrix, report/comparison.csv |
| Ek deney | `suite`, cnn_no_aug | aynı ayarlar; sadece augmentation farklı |
| Grad-CAM | `gradcam.py`, `evaluate.py` | her modelin gradcam görselleri ve index.json |
| Gradio demo | `demo.py` | gerçek checkpoint ile fotoğraf yükleme ve tahmin kontrolü |
| Rapor | `report.py` | gerçek veriye dayalı report.html ve tamamlanmış akademik yorum |
| Kod teslimi | paketleyici | kaynak, kurulum, Colab, kontroller, modeller ve rapor |

## Teslimden önce

- [x] CarDD verisi kullanıcı tarafından çalışma klasörüne sağlandı; ham veri yeniden dağıtılmadı.
- [x] 4.000 görselin otomatik bütünlük/etiket yapısı kontrolü geçti.
- [x] Dört yakın kopya adayı ve 18 etiketli örnek incelendi; bir eğitim kopyası belgeli olarak dışlandı.
- [x] Tek etiketli mod train/val desteğine göre seçildi; 1.731/504/234 örnek kullanıldı.
- [x] Üç gerçek deney aynı veri ve RTX 2070 SUPER üzerinde tamamlandı.
- [x] ResNet ImageNet ağırlıklarıyla başladı; 5 epoch başlık ve 15 epoch fine-tuning çalıştı.
- [x] Checkpoint ve demo model seçimi doğrulama verisine dayandı; test sonradan çalıştırıldı.
- [x] Sınıf destekleri, metrikler, eğriler, hata fotoğrafları ve Grad-CAM yorumlandı.
- [x] Gerçek checkpoint ile Gradio fotoğraf yükleme, skor, Grad-CAM ve boş girdi mesajı denendi.
- [x] `discussion.json` gerçek sonuçlara özgü yorumlarla tamamlandı; 12 sayfalık PDF görsel olarak denetlendi.
- [x] Proposal kapsamındaki teslim öğeleri tamamlandı; ayrıca ders şablonu/tarih paylaşılmadı.
- [x] Paketleyici ZIP CRC kontrolü uygular; ham veri ve sentetik sonuçlar final deneylerine dahil edilmez.

Proposal'da minimum accuracy, rapor sayfa sayısı ve teslim tarihi yoktur. Bunlar uydurulmamıştır.
Hugging Face Spaces yayını isteğe bağlıdır; otomatik yayın yapılmaz.

## Ekip iş bölümü (proposal)

Bir kişi veri hazırlama ve küçük CNN; diğer kişi ResNet-18 ve deneyler.
Hata analizi, demo ve rapor birlikte. Hangi üyenin hangi rolü üstlendiği proposal'da belirtilmediği için isim ataması yapılmadı.
