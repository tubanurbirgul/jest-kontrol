"""MediaPipe Hand Landmarker ile kameradaki elin 21 noktasını bulur."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .yollar import EL_MODELI_URL, EL_MODELI_YOLU


@dataclass
class El:
    noktalar: np.ndarray
    """(21, 3) normalize koordinatlar: x, y görüntüye göre 0-1; z göreli derinlik."""

    taraf: str
    """MediaPipe'ın tahmini: ``"Left"`` ya da ``"Right"``."""

    guven: float


def el_modelini_indir(yol: Path = EL_MODELI_YOLU) -> Path:
    """MediaPipe el modelini (~7,5 MB) ilk kullanımda Google'ın sunucusundan indirir."""
    if yol.exists() and yol.stat().st_size > 0:
        return yol
    yol.parent.mkdir(parents=True, exist_ok=True)
    print(f"MediaPipe el modeli indiriliyor: {EL_MODELI_URL}")
    gecici = yol.with_suffix(".indiriliyor")
    urllib.request.urlretrieve(EL_MODELI_URL, gecici)
    gecici.replace(yol)
    return yol


class ElTakipci:
    """Video akışı için el takipçisi (``with`` bloğu içinde kullanın)."""

    def __init__(
        self, el_sayisi: int = 1, min_guven: float = 0.6, model_yolu: Path = EL_MODELI_YOLU
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        # Model dosya yolu yerine bayt olarak verilir: MediaPipe'ın C++ katmanı
        # "ğ, ş, ı" gibi ASCII dışı karakter içeren yolları (ör. C:\Users\Tuğba\...)
        # açamıyor. Bellekten yükleme klasör adından bağımsız çalışır.
        model_baytlari = el_modelini_indir(model_yolu).read_bytes()
        secenekler = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_baytlari),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=el_sayisi,
            min_hand_detection_confidence=min_guven,
            min_hand_presence_confidence=min_guven,
            min_tracking_confidence=0.5,
        )
        self._bulucu = vision.HandLandmarker.create_from_options(secenekler)
        self._baslangic = time.monotonic()
        self._son_zaman = -1

    def bul(self, rgb_kare: np.ndarray) -> list[El]:
        """RGB kare (H, W, 3) içindeki elleri döndürür; el yoksa boş liste."""
        # VIDEO modu kesin artan zaman damgası ister.
        zaman = int((time.monotonic() - self._baslangic) * 1000)
        zaman = max(zaman, self._son_zaman + 1)
        self._son_zaman = zaman

        goruntu = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_kare)
        )
        sonuc = self._bulucu.detect_for_video(goruntu, zaman)

        eller = []
        for noktalar, taraf in zip(sonuc.hand_landmarks, sonuc.handedness, strict=False):
            dizi = np.array([[n.x, n.y, n.z] for n in noktalar], dtype=np.float32)
            eller.append(El(dizi, taraf[0].category_name, float(taraf[0].score)))
        return eller

    def kapat(self) -> None:
        self._bulucu.close()

    def __enter__(self) -> ElTakipci:
        return self

    def __exit__(self, *_) -> None:
        self.kapat()
