# Deney protokolü

Bu kararlar gerçek test sonuçları görülmeden belirlenmiştir.

| Konu | Karar ve gerekçe |
|---|---|
| Amaç | Sıfırdan CNN ve ön eğitimli ResNet-18'in davranışını karşılaştırmak |
| Veri | CarDD resmî COCO; train/val/test ayrımını koru |
| Tek etiket | Fotoğrafın benzersiz hasar türü sayısı 1; kutu sayısı sınırlanmaz |
| Otomatik çok etiketli geçiş | Tek tür filtreleme sonrası herhangi bir sınıf train<30 veya val<5 ise multi |
| Test izolasyonu | Test desteği görev seçimi, eşik, epoch veya hiperparametre seçmez |
| Girdi | 224×224, oranı koruyan dolgu, ImageNet normalizasyonu; iki modele ortak |
| Veri artırma | Sadece train için p=0.5 yatay çevirme; rastgele kırpma hasarı silebilir |
| CNN | 32/64/128 kanallı üç Conv-ReLU-Pool, 4×4 adaptive pool, Linear 128, dropout 0.3, altı çıkış |
| ResNet-18 | ImageNet V1; fc altı çıkış; 5 epoch sadece fc, 15 epoch tüm ağ |
| Optimizasyon | AdamW, weight decay=1e-4, CNN/fc lr=1e-3, fine-tune lr=1e-4 |
| Kayıp | Single: cross entropy. Multi: BCEWithLogitsLoss; eşik 0.5 |
| Epoch bütçesi | CNN 20, ResNet 5+15; erken durdurma yok; süre ayrıca ölçülür |
| Checkpoint | En yüksek validation macro-F1; eşitlikte ilk checkpoint |
| Ana ölçüm | Altı sınıfın tamamında macro-F1; eksik sınıf F1=0, destek ayrıca gösterilir |
| Ek ölçümler | Accuracy, sınıf precision/recall/F1, confusion matrix, eğitim süresi, öğrenme eğrileri |
| Ek deney | CNN'de yalnızca augmentation true→false; kalan ayarlar/seed/splitler aynı |
| Tekrarlanabilirlik | Seed=42, worker seed, cuDNN deterministic; donanımlar arasında bit düzeyinde eşitlik garanti edilmez |
| Grad-CAM | İki modelde son convolutional blok; örnek yanlış tahminler ve test sırasından örnekler |

Sınıf dengesizliği macro-F1 ve sınıf destekleriyle görünür tutulur. Bu ilk protokolde weighted sampler/class weights yoktur;
ek deneyin yorumunu gereksiz başka değişkenlerle karıştırmamak için loss ağırlıkları değiştirilmez.

Çok etiketli accuracy tüm etiketlerin birlikte doğru olması anlamına gelen subset accuracy'dir.
Ayrıca label accuracy kaydedilir. Bağımsız sigmoid skorları toplamının 1 olması beklenmez.
Confusion matrix bu modda her sınıf için TN/FP/FN/TP içeren 2×2'dir.

Eğitim süresi epoch eğitim/doğrulama, checkpoint ve geçmiş kaydı işlemlerini kapsar;
başlangıç veri doğrulaması, ImageNet indirmesi, model kurulumu, test değerlendirmesi ve son çizimler süre dışında kalır.
Karşılaştırma aynı donanımda yapılmalı; rapor ortam bilgilerini saklar.

## Sonuçları yorumlama

1. Genel macro-F1 farkı ve sınıf bazında recall farkları ne?
2. Az örnekli sınıflarda yüksek varyans veya sıfır tahmin var mı?
3. Eğitim kaybı düşerken doğrulama kaybı yükseliyor mu?
4. Hangi sınıf çiftleri karışıyor; fotoğraf örnekleri bunu açıklıyor mu?
5. ResNet ön eğitimi olası bir açıklama mı; farklı model kapasitesi gibi başka etkenler var mı?
6. Veri artırma deneyinde tek değişkenin ölçülen etkisi ne?
7. Grad-CAM hasara mı arka plana mı yoğunlaşıyor; hata örnekleriyle tutarlı mı?

Tek seed ölçümleri istatistiksel anlamlılık veya kesin nedensellik ispatı olarak sunulmaz.
Etiket kalitesi/yakın kopya incelemesi bitmeden sonuçlar nihai kabul edilmez.

## Gerçek veri denetimi

4.000 fotoğraf ve 8.740 kutu etiketi incelendi (train 2.816 / val 810 / test 374).
Piksel düzeyinde birebir kopya ve geçersiz kayıt bulunmadı. dHash dört çapraz split adayı verdi.
Görsel incelemede `train2017/000473.jpg` ile `val2017/000790.jpg` aynı sahnenin farklı parlaklık sürümleri olarak doğrulandı.
Yalnızca eğitim kopyası `configs/exclusions.json` üzerinden seçimin dışında tutuldu; orijinal dosyalar silinmedi,
diğer örneklerin split üyelikleri değiştirilmedi. Diğer üç aday farklı görüntüler olarak değerlendirildi.

Son tek etiketli veri: 1.731 train, 504 val, 234 test (toplam 2.469).
Eğitim sınıf destekleri sırasıyla 359, 683, 58, 390, 69, 172'dir.
Testte crack yalnızca 7, broken lamp 10 örnek içerir; bu sınıfların skorları yüksek belirsizlik taşır.

Her sınıftan üç eğitim fotoğrafı, kutuları ile birlikte (toplam 18) görsel olarak kontrol edildi.
Kategori ve kutu konumları örneklerde genel olarak hasarla uyumludur. Ancak bazı dent etiketli fotoğraflarda çizik
veya eksik lamba gibi başka hasarlar da görülebilmektedir. "Tek etiket" yalnızca COCO etiketlerinde tek hasar türü
bulunduğunu ifade eder; fotoğrafın fiziksel olarak yalnızca bir hasar türü içerdiği garanti edilmez.
Tüm 4.000 görselin insan eliyle eksiksiz etiket denetimi yapıldığı iddia edilmemektedir.

CUDA adaptive average pooling geri yayılımı PyTorch 2.6.0'da tam deterministik değildir.
Seed ve deterministik cuDNN tercihleri kaydedilse de aynı cihazda birebir sayısal tekrar garanti edilmez;
uyarı gözlenmiştir ve deney yorumunda gizlenmemiştir. Deneyler tek seed ile yürütüldüğünden küçük farklar
kesin üstünlük olarak yorumlanmamalıdır.
