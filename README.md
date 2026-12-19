# ✋ jest-kontrol: El Hareketleriyle Bilgisayar Kontrolü

[![CI](https://github.com/tubanurbirgul/jest-kontrol/actions/workflows/ci.yml/badge.svg)](https://github.com/tubanurbirgul/jest-kontrol/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Landmarker-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Lisans](https://img.shields.io/badge/lisans-MIT-green)

Kameraya gösterdiğiniz el hareketlerini gerçek zamanlı olarak tanıyıp bilgisayarı kontrol eden uygulama:
sunum slaytlarını geçirin, sesi açıp kısın, müziği durdurun. Klavyeye dokunmanız gerekmez.

- **MediaPipe** her karede elin 21 eklem noktasını bulur.
- **TensorFlow** ile **kendi topladığım veriyle eğittiğim** bir sinir ağı bu noktalardan hareketi sınıflandırır.
- **OpenCV** kamera görüntüsünü alır ve sonuçları ekrana çizer.

<p align="center"><img src="docs/demo.gif" width="480" alt="Demo: el hareketleri canlı olarak tanınıyor"></p>

## Hareketler

| Hareket | Eylem | Tuş |
|---|---|---|
| ✋ Açık avuç | Oynat / duraklat | `playpause` |
| ✊ Yumruk | Sesi kapat / aç | `volumemute` |
| 👍 Başparmak yukarı | Sesi artır (tutuldukça) | `volumeup` |
| 👎 Başparmak aşağı | Sesi azalt (tutuldukça) | `volumedown` |
| 👉 İşaret parmağı sağa | Sonraki slayt / ileri sar | `→` |
| 👈 İşaret parmağı sola | Önceki slayt / geri sar | `←` |
| ✌️ Zafer (V) | Kontrolü kilitle / kilidi aç | — |

Uygulama **kilitli** başlar. Elinizin kameraya yanlışlıkla girmesi bir tuşa basmaz; önce ✌️ ile kilidi açarsınız.

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Kamera karesi<br/>OpenCV] --> B[El noktaları<br/>MediaPipe<br/>21 × 3]
    B --> C[Normalizasyon<br/>bileğe göre öteleme<br/>+ ölçekleme]
    C --> D[Sınıflandırıcı<br/>TensorFlow MLP]
    D --> E[Yumuşatma<br/>son 0,15 sn]
    E --> F[Kararlılık + eşik<br/>+ bekleme süresi]
    F --> G[Tuş basımı<br/>pyautogui]
```

### Tasarım kararları

**Görüntü yerine el noktalarıyla öğrenme.** Ham görüntüden öğrenen bir CNN binlerce görüntü ister ve
arka plana, ışığa, ten rengine duyarlıdır. Bu projede görüntü işleme işini MediaPipe yapar; model yalnızca
el *şeklini* öğrenir: 63 koordinat (21 nokta × x, y, z) ve bunlardan hesaplanan 20 parmak açısı/uzaklığı. Sonuç olarak:
- Hareket başına birkaç yüz örnek yeterli oluyor (veri toplama birkaç dakika sürüyor).
- Model küçük (~22 bin parametre, TFLite dosyası ~28 KB).
- Arka plan ve ışık değişimi modeli etkilemiyor.

**TFLite ile gerçek zamanlı tahmin.** Eğitilen model TFLite'a dönüştürülür ve uygulama onu
[LiteRT](https://ai.google.dev/edge/litert) ile çalıştırır. Tek kare için ölçümler (dizüstü bilgisayar, CPU):

| Yöntem | Süre / kare |
|---|---|
| `tf.function` ile derlenmiş Keras | 0,35 ms |
| **TFLite (LiteRT)** | **0,003 ms** |

Keras modelini `tf.function` olmadan her karede doğrudan çağırmak geliştirme sırasında ~15 ms sürdü; derleme
ve TFLite bu maliyeti ortadan kaldırıyor. Darboğaz artık model değil, MediaPipe'ın el takibi.

Dönüşümde ağırlıklar 8 bit'e sıkıştırıldığı için eğitim betiği TFLite modelinin test doğruluğunu da ayrıca ölçer.

**Normalizasyon** ([`ozellikler.py`](src/jestkontrol/ozellikler.py)). Noktalar bileğe göre ötelenip
en uzak noktanın mesafesine bölünür; böylece elin ekrandaki konumu ve kameraya uzaklığı önemsizleşir.
**Dönme ise bilerek normalize edilmez**: "sağa" ile "sola" ve "yukarı" ile "aşağı" yalnızca yönle ayrılır.

**Parmak açıları.** Koordinatlara ek olarak her parmağın üç eklemindeki bükülme açısı ve parmak
uçlarının bileğe uzaklığı hesaplanır (20 özellik). Bu değerler elin dönmesinden etkilenmez: yumrukta bütün
parmaklar bükük, "işaret" hareketinde yalnızca işaret parmağı, "başparmak" hareketlerinde yalnızca başparmak
düzdür. Mevcut veriden hesaplandığı için yeniden veri toplamayı gerektirmez.

**Veri çoğaltma (augmentation).** Eğitim örneklerine ±35° **3B eğme** (el öne-arkaya ve sağa-sola yatırılır),
±10° düzlem içi döndürme, ±%8 ölçekleme ve Gauss gürültüsü uygulanır. Düzlem içi döndürme, yöne bağlı
hareketleri (sağa/sola, yukarı/aşağı) birbirine karıştırmayacak kadar küçük tutuldu.
Çoğaltma yalnızca eğitim kümesine uygulanır; doğrulama ve test kümeleri gerçek veridir.

> **Ders:** İlk sürüm yalnızca koordinatları kullanıyordu ve eğitimde %100 doğruluk verdi. Ama canlı
> denemede el kayıttakinden farklı bir açıyla tutulunca yumruk, "işaret parmağı sola" ve "başparmak aşağı"
> %100 güvenle birbirine karıştı. Simüle edilmiş el iskeletleriyle yaptığım deneyde (el düz tutularak eğitildi,
> eğik tutularak test edildi) iki düzeltmenin etkisi:
>
> | Test eğimi | Yalnız koordinat | + Parmak açıları | + Açılar + 3B eğme |
> |---|---|---|---|
> | 0–10° | %100 | %100 | %100 |
> | 25–45° | %93,7 | %98,2 | **%100** |
> | 45–65° | %55,8 | %61,1 | **%85,4** |

**Kare kare tahmin ≠ eylem** ([`karar.py`](src/jestkontrol/karar.py)). Model kameraya göre saniyede 30–60 tahmin üretir.
Bunları doğrudan tuşa çevirmek titreşimli ve hatalı tetiklemelere yol açar. Bu yüzden üç katman var:
1. Son 0,15 saniyenin olasılıkları ortalanır.
2. Hareket ancak **0,35 saniye boyunca kesintisiz**, %85 üzeri güvenle görülürse kabul edilir.
3. Tek seferlik hareketler, el kadrajdan çıkana ya da başka bir hareket onaylanana kadar tekrar tetiklenmez;
   ses gibi tekrarlı hareketler 0,25 sn'de bir tekrarlanır.

> **Ders:** İlk sürümde kararlılık "art arda 6 kare" olarak tanımlıydı. Bu 30 FPS kamerada 0,2 sn, 57 FPS
> kamerada ise yalnızca 0,1 sn ediyordu. Yumruktan işaret parmağına geçerken eldeki ara şekiller bu kısa sürede
> yanlış hareket olarak onaylanabiliyordu. Tüm süreler kare sayısı yerine saniyeye çevrildi; davranış artık
> kamera hızından bağımsız ve bu durum birim testleriyle (30/57/60 FPS) doğrulanıyor.

Bu mantık zamanı dışarıdan aldığı için kamera olmadan birim testleriyle doğrulanıyor.

## Kurulum

Python 3.11 veya üzeri gerekir.

```bash
git clone https://github.com/tubanurbirgul/jest-kontrol.git
cd jest-kontrol
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

MediaPipe el modeli (~7,5 MB) ilk çalıştırmada otomatik indirilir.

> **Windows notu:** Projeyi `C:\Projeler\jest-kontrol` gibi kısa bir yola koyun. Çok uzun klasör
> yollarında Windows'un 260 karakter sınırı TensorFlow'un yüklenmesini engelleyebilir.

## Kullanım

### 1. Veri toplama

```bash
python -m jestkontrol.topla
```

`1-7` ile hareketi seçin, `BOŞLUK` ile kayda başlayın. 3 saniyelik geri sayımdan sonra 200 örnek kaydedilir.
Kayıt sırasında elinizi hafifçe döndürün, kameraya yaklaştırıp uzaklaştırın. Örnekler `data/veri.csv` dosyasına eklenir.

### 2. Eğitim

```bash
python -m jestkontrol.egit
```

Veri %70 eğitim, %15 doğrulama, %15 test olarak bölünür (sınıf oranları korunarak). Erken durdurma ve
öğrenme oranı azaltma kullanılır. Çıktılar:

| Dosya | İçerik |
|---|---|
| `models/jest_model.keras` | Eğitilmiş model |
| `models/jest_model.tflite` | Uygulamanın kullandığı hızlı TFLite sürümü |
| `raporlar/metrikler.json` | Doğruluk, sınıf başına precision / recall / F1, tahmin süresi |
| `raporlar/karisiklik_matrisi.png` | Karışıklık matrisi |
| `raporlar/egitim_grafigi.png` | Epok başına kayıp ve doğruluk |

### 3. Çalıştırma

```bash
python -m jestkontrol.uygulama           # gösterim modu: tanır ama tuşa basmaz
python -m jestkontrol.uygulama --etkin   # hareketler gerçekten tuşlara basar
```

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--kamera` | `0` | Kamera numarası |
| `--esik` | `0.85` | Hareketin kabulü için en düşük güven |
| `--kararlilik` | `0.35` | Kabul için hareketin kesintisiz görülmesi gereken süre (sn) |
| `--gif YOL` | – | `R` tuşuyla demo GIF'i kaydeder (en fazla 15 sn, saniyede 8 kare) |

### 4. Ayrı oturumla değerlendirme

Eğitimdeki test kümesi aynı kayıt oturumlarından geldiği için iyimserdir. Gerçekçi bir ölçüm için başka bir
gün, farklı ışıkta yeni veri toplayıp modeli **yalnızca bu veriyle** sınayın:

```bash
python -m jestkontrol.topla --veri data/ayri_oturum.csv --adet 100
python -m jestkontrol.degerlendir
```

Sonuçlar `raporlar/ayri_oturum_metrikler.json` ve `raporlar/ayri_oturum_karisiklik_matrisi.png` dosyalarına
yazılır; terminalde en çok karışan hareket çiftleri de listelenir.

### 5. Demo GIF'i

```bash
python -m jestkontrol.uygulama --gif docs/demo.gif
```

`R` ile kaydı başlatıp durdurun. Görüntü yalnızca siz `R`'ye bastığınızda ve yalnızca verdiğiniz dosyaya kaydedilir.
Var olan bir GIF'i README için küçültmek isterseniz: `python -m jestkontrol.gif docs/demo.gif`

## Sonuçlar

Kendi topladığım veri setiyle ([`data/veri.csv`](data/veri.csv)) eğitilen modelin **test kümesindeki** sonuçları:

| Metrik | Değer |
|---|---|
| Veri seti | 3.000 örnek, 7 hareket (hareket başına 400–600) |
| Bölme | 2.100 eğitim (çoğaltmayla 8.400) · 450 doğrulama · 450 test |
| Test doğruluğu | %100 |
| Makro F1 | 1,000 |
| TFLite test doğruluğu | %100 (8 bit sıkıştırmada kayıp yok) |
| Model girdisi | 83 özellik (63 koordinat + 20 parmak açısı/uzaklığı) |
| Model boyutu | 21.831 parametre · TFLite 27,9 KB |
| Eğitim süresi | 18,9 sn (erken durdurmayla 79 epok) |

> **Not:** Bu test örnekleri eğitimle aynı kayıt oturumlarından rastgele seçildi. Art arda gelen kareler
> birbirine çok benzediği için bu ölçüm iyimserdir; nitekim ilk modelde %100 test doğruluğuna rağmen canlı
> kullanımda karışan hareketler oldu (bkz. tasarım kararlarındaki "Ders" notları). Gerçekçi bir ölçüm için
> farklı bir oturumda toplanan veriyle `python -m jestkontrol.degerlendir` kullanılabilir.

<p align="center">
  <img src="raporlar/karisiklik_matrisi.png" width="48%" alt="Karışıklık matrisi">
  <img src="raporlar/egitim_grafigi.png" width="48%" alt="Eğitim grafiği">
</p>

## Proje yapısı

```
src/jestkontrol/
├── hareketler.py   Hareket tanımları ve bağlı tuşlar
├── el_takip.py     MediaPipe Hand Landmarker sarmalayıcısı
├── ozellikler.py   Normalizasyon ve veri çoğaltma
├── veri.py         CSV veri seti okuma/yazma
├── model.py        TensorFlow/Keras model mimarisi
├── egit.py         Eğitim, değerlendirme, raporlar, TFLite dışa aktarma
├── tahmin.py       Eğitilmiş modelle tahmin (TFLite / Keras)
├── degerlendir.py  Ayrı oturum verisiyle değerlendirme
├── karar.py        Yumuşatma, kararlılık ve tetikleme mantığı
├── cizim.py        OpenCV + Pillow ile arayüz (Türkçe karakter desteği)
├── topla.py        Veri toplama aracı
├── uygulama.py     Gerçek zamanlı kontrol uygulaması
├── gif.py          Demo GIF kaydı
└── konsol.py       Windows konsolunda Türkçe karakter desteği
tests/              pytest testleri (uçtan uca eğitim testi dahil)
```

## Testler

```bash
pip install -r requirements-dev.txt
pytest
```

Testler kamera gerektirmez: özellik çıkarma, veri seti, tetikleme mantığı, arayüz çizimi ve sentetik veriyle
uçtan uca model eğitimi doğrulanır. Her push'ta GitHub Actions Python 3.11 ve 3.12 üzerinde testleri ve
`ruff` kod stili kontrolünü çalıştırır.

## Yol haritası

- [x] Ayrı oturum verisiyle değerlendirme aracı (`jestkontrol.degerlendir`)
- [ ] Farklı ışık ve ortamda toplanan ayrı oturum sonuçlarını raporlama
- [ ] Farklı kişilerden veri toplayarak modeli genelleştirme
- [ ] İki elle yapılan hareketler
- [ ] Kaydırma gibi dinamik hareketler için dizi modeli (LSTM)
- [ ] Hareket → tuş eşlemesini ayar dosyasından okuma
- [ ] TFLite modeliyle tarayıcıda çalışan web sürümü

## Lisans

[MIT](LICENSE) © 2026 Tubanur Birgül
