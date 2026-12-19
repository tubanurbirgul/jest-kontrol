# Değişiklik Günlüğü

## [1.2.0] - 2026-12-19

### Eklenenler
- Dönmeden bağımsız 20 yeni özellik: parmak eklem açıları ve parmak ucu uzaklıkları (model girdisi 63 → 83)
- Veri çoğaltmada ±35° 3B eğme

### Düzeltilenler
- El farklı açıyla tutulduğunda yumruk / işaret parmağı sola / başparmak aşağı karışması
- Eski (63 özellikli) modeller çalışmaya devam eder; yeni özellikler için yeniden eğitim gerekir

## [1.1.0] - 2026-12-19

### Eklenenler
- Ayrı oturum verisiyle değerlendirme komutu (`jestkontrol.degerlendir`): doğruluk, F1, en çok karışan hareketler ve karışıklık matrisi
- Uygulamada `--gif` seçeneği ve `R` tuşuyla demo GIF'i kaydı (zamana göre saniyede 8 kare, ortak palet)
- Var olan GIF'leri küçültme komutu (`python -m jestkontrol.gif`)

### Düzeltilenler
- Yüksek FPS'li kameralarda hareket geçişlerinde yanlış tetikleme: kararlılık ve yumuşatma kare sayısı yerine süreye (0,35 sn / 0,15 sn) bağlandı
- Tutulan bir harekette araya giren tek bir yanlış karenin aynı hareketi yeniden tetiklemesi
- Windows'ta çıktı yönlendirildiğinde Türkçe karakterler yüzünden oluşan `UnicodeEncodeError`

## [1.0.0] - 2026-12-18

### Eklenenler
- MediaPipe Hand Landmarker ile gerçek zamanlı el takibi
- Kameradan veri toplama aracı (`jestkontrol.topla`)
- TensorFlow/Keras ile eğitim: veri çoğaltma, sınıf ağırlıkları, erken durdurma
- Test kümesi değerlendirmesi, karışıklık matrisi ve eğitim grafiği
- TFLite dışa aktarma ve LiteRT ile çalıştırma
- Yumuşatma, kararlılık eşiği ve kilit hareketiyle güvenli tetikleme
- OpenCV + Pillow ile Türkçe karakter destekli arayüz
- pytest testleri ve GitHub Actions CI
