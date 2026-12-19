"""El noktalarından (landmark) modele verilecek özellik vektörünü üretir.

MediaPipe her el için 21 nokta verir (x, y görüntüye göre 0-1 arası, z derinlik).
Ham koordinatlar elin kameradaki konumuna ve uzaklığına bağlıdır; model bunları
değil, yalnızca *el şeklini* öğrenmelidir. Bu yüzden:

1. **Öteleme:** tüm noktalar bileğe (0. nokta) göre ifade edilir → konumdan bağımsız.
2. **Ölçek:** noktalar bileğe en uzak noktanın mesafesine bölünür → uzaklıktan bağımsız.

Dönme bilerek normalize edilmez: "işaret parmağı sağa" ile "sola" ve
"başparmak yukarı" ile "aşağı" yalnızca yönle ayrılır.

3. **Parmak açıları** (:func:`model_girdisi`): koordinatlara ek olarak her parmağın üç
   eklemindeki bükülme açısı ve parmak uçlarının bileğe uzaklığı verilir. Bu 20 değer
   elin dönmesinden etkilenmez. İlk sürüm yalnızca koordinatları kullanıyordu ve el
   eğitimdekinden farklı bir açıyla tutulduğunda yumruk, "işaret parmağı sola" ve
   "başparmak aşağı" birbirine karışıyordu. Oysa bu üç hareket açılarla net ayrılır:
   yumrukta bütün parmaklar bükük, işaret hareketinde yalnızca işaret parmağı, başparmak
   hareketinde yalnızca başparmak düzdür.
"""

from __future__ import annotations

import numpy as np

NOKTA_SAYISI = 21
OZELLIK_SAYISI = NOKTA_SAYISI * 3
"""Veri dosyasında saklanan normalize koordinat sayısı."""

# Her parmak: bilek → kök eklem → orta eklemler → uç
PARMAKLAR: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 1, 2, 3, 4),  # başparmak
    (0, 5, 6, 7, 8),  # işaret
    (0, 9, 10, 11, 12),  # orta
    (0, 13, 14, 15, 16),  # yüzük
    (0, 17, 18, 19, 20),  # serçe
)
PARMAK_UCLARI = (4, 8, 12, 16, 20)
TURETILMIS_SAYISI = len(PARMAKLAR) * 3 + len(PARMAK_UCLARI)
MODEL_GIRDI_SAYISI = OZELLIK_SAYISI + TURETILMIS_SAYISI
"""Modelin gördüğü özellik sayısı: 63 koordinat + 15 eklem açısı + 5 uç uzaklığı."""

# Çizim için el iskeletinin bağlantıları (MediaPipe el modeli)
# fmt: off
BAGLANTILAR: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),                      # başparmak
    (0, 5), (5, 6), (6, 7), (7, 8),                      # işaret
    (5, 9), (9, 10), (10, 11), (11, 12),                 # orta
    (9, 13), (13, 14), (14, 15), (15, 16),               # yüzük
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),     # serçe
)
# fmt: on


def normalize_et(noktalar: np.ndarray) -> np.ndarray:
    """(21, 3) noktayı konum ve ölçekten bağımsız (63,) vektöre çevirir."""
    noktalar = np.asarray(noktalar, dtype=np.float32)
    if noktalar.shape != (NOKTA_SAYISI, 3):
        raise ValueError(f"Beklenen şekil (21, 3), gelen {noktalar.shape}")

    goreli = noktalar - noktalar[0]
    olcek = float(np.max(np.linalg.norm(goreli[:, :2], axis=1)))
    if olcek < 1e-6:
        raise ValueError("Tüm noktalar aynı yerde; geçerli bir el değil.")
    return (goreli / olcek).reshape(-1)


def _eksen_donusu(noktalar: np.ndarray, acilar: np.ndarray, eksen: str) -> np.ndarray:
    """(n, 21, 3) noktaları her örnek için ayrı açıyla (radyan) verilen eksen etrafında döndürür."""
    c, s = np.cos(acilar)[:, None], np.sin(acilar)[:, None]
    x, y, z = noktalar[..., 0], noktalar[..., 1], noktalar[..., 2]
    if eksen == "x":
        x, y, z = x, y * c - z * s, y * s + z * c
    elif eksen == "y":
        x, y, z = x * c + z * s, y, -x * s + z * c
    else:
        x, y, z = x * c - y * s, x * s + y * c, z
    return np.stack([x, y, z], axis=-1)


def cogalt(
    x: np.ndarray,
    rng: np.random.Generator,
    kopya: int = 3,
    gurultu: float = 0.015,
    max_aci_derece: float = 10.0,
    max_egim_derece: float = 35.0,
    olcek_araligi: tuple[float, float] = (0.92, 1.08),
) -> np.ndarray:
    """Eğitim verisini çoğaltır (data augmentation).

    Her örnekten ``kopya`` adet yeni örnek üretir:

    - **3B eğme (±35°):** el öne-arkaya ve sağa-sola yatırılır (x ve y eksenleri).
      Kullanıcı hareketi kayıttakinden farklı bir açıyla tuttuğunda (ör. yumruğun
      boğumları kameraya dönük) modelin şaşırmaması için.
    - **Düzlem içi döndürme (±10°):** küçük tutulur ki "sağa" ve "sola", "yukarı" ve
      "aşağı" gibi yöne bağlı hareketler birbirine karışmasın.
    - Hafif ölçekleme ve noktalara Gauss gürültüsü.

    Döndürülen dizi orijinal örnekleri de içerir: şekli ``(n * (kopya + 1), 63)``.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != OZELLIK_SAYISI:
        raise ValueError(f"Beklenen şekil (n, {OZELLIK_SAYISI}), gelen {x.shape}")

    n = len(x)
    parcalar = [x]
    noktalar = x.reshape(n, NOKTA_SAYISI, 3)

    def rastgele_aci(sinir: float) -> np.ndarray:
        return np.deg2rad(rng.uniform(-sinir, sinir, size=n))

    for _ in range(kopya):
        yeni = _eksen_donusu(noktalar, rastgele_aci(max_egim_derece), "x")
        yeni = _eksen_donusu(yeni, rastgele_aci(max_egim_derece), "y")
        # Eğme elin görüntüdeki boyunu değiştirir; normalize_et ile aynı ölçeklemeyi uygula
        olcek = np.max(np.linalg.norm(yeni[..., :2], axis=2), axis=1)
        yeni = yeni / np.maximum(olcek, 1e-6)[:, None, None]
        yeni = _eksen_donusu(yeni, rastgele_aci(max_aci_derece), "z")
        yeni = yeni * rng.uniform(*olcek_araligi, size=(n, 1, 1))
        yeni = yeni + rng.normal(0.0, gurultu, size=yeni.shape)
        parcalar.append(yeni.reshape(n, -1).astype(np.float32))
    return np.concatenate(parcalar).astype(np.float32)


def aci_ve_uzakliklar(x: np.ndarray) -> np.ndarray:
    """Normalize koordinatlardan dönmeden bağımsız 20 özellik çıkarır.

    Girdi ``(63,)`` ya da ``(n, 63)``; çıktı sırasıyla ``(20,)`` ya da ``(n, 20)``:
    her parmak için 3 eklem açısı (0 = tamamen bükük, 1 = dümdüz) ve 5 parmak ucunun
    bileğe uzaklığı.
    """
    x = np.asarray(x, dtype=np.float32)
    tek = x.ndim == 1
    noktalar = x.reshape(-1, NOKTA_SAYISI, 3)

    acilar = []
    for zincir in PARMAKLAR:
        for a, b, c in zip(zincir, zincir[1:], zincir[2:], strict=False):
            v1 = noktalar[:, a] - noktalar[:, b]
            v2 = noktalar[:, c] - noktalar[:, b]
            kos = np.sum(v1 * v2, axis=1) / (
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
            )
            acilar.append(np.arccos(np.clip(kos, -1.0, 1.0)) / np.pi)
    uzakliklar = [np.linalg.norm(noktalar[:, u], axis=1) for u in PARMAK_UCLARI]

    sonuc = np.stack(acilar + uzakliklar, axis=1).astype(np.float32)
    return sonuc[0] if tek else sonuc


def model_girdisi(x: np.ndarray) -> np.ndarray:
    """63 normalize koordinata 20 açı/uzaklık özelliğini ekler: ``(…, 83)``."""
    x = np.asarray(x, dtype=np.float32)
    return np.concatenate([x, aci_ve_uzakliklar(x)], axis=-1)
