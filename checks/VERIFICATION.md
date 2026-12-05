# Doğrulama kaydı — 4 Aralık 2026

Gerçek deneyler ve yazılım kontrolleri ayrı tutulmuştur.

| Kontrol | Sonuç | Kanıt |
|---|---|---|
| Otomatik testler | 20 geçti | pytest.xml |
| Python bağımlılıkları | pip check temiz | requirements-lock-gpu.txt |
| Statik kontrol | Ruff E4/E7/E9/F temiz | kaynak dosyalar |
| Tek ve çok etiketli akış | sentetik entegrasyon testleri geçti | pytest.xml; test_pipeline.py |
| Gerçek veri | 4.000 okunabilir, yapısal olarak geçerli görsel; 0 birebir kopya | data/processed_clean |
| Yakın kopya | dört adayın görsel incelemesi, bir train dışlaması | configs/exclusions.json; data_review.json |
| Gerçek eğitim | üç deney, her biri 20 epoch | runs/final/*/history.csv |
| Transfer learning | ImageNet, 5 başlık + 15 fine-tuning | resnet18/run.json ve history.csv |
| Checkpoint seçimi | validation macro-F1 maksimum epoch ile eşleşiyor | final_verification.json |
| Test izolasyonu | demo seçimi testten önce kaydedildi | runs/final/demo_selection.json |
| Test metrikleri | kayıtlı fotoğraf tahminlerinden yeniden hesaplandı ve eşleşti | final_verification.json |
| Grad-CAM | deney başına 12, toplam 36 görsel; orijinal/CAM incelemesi | runs/final/*/gradcam |
| Canlı tarayıcı | boş girdi mesajı, gerçek fotoğraf yükleme, altı skor, CAM geçti | browser.json, demo_preview.png |
| PDF | 12 sayfa render edildi ve sayfa düzeni incelendi | output/pdf/CENG481_Proje_Raporu.pdf |
| Eksik teslim öğeleri | rapor completion.json pending listesi boş | runs/final/report/completion.json |
| Sentetik final engeli | smoke sonuçlarıyla final ZIP üretimi reddedildi | paketleyici doğrulama yolu |

Gözlenen uyarılar: PyTorch CUDA adaptive average pooling geri yayılımı tam deterministik değil;
Gradio 5'in kendi içinde gelecekte kaldırılacak `show_api` kullanımı için deprecation uyarısı var.
İlki rapordaki tekrarlanabilirlik sınırlılıklarına yazıldı; ikincisi mevcut işlevleri bozmadı.
Colab not defteri üretildi ve tüm kod hücrelerinin sözdizimi kontrol edildi; gerçek Colab oturumu açılmadı.
Gerçek eğitim ve tarayıcı doğrulaması bu Windows bilgisayarda yapıldı.
