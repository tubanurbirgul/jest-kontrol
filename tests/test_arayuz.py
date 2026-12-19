"""Kamera olmadan arayüz çizimlerinin hatasız çalıştığını doğrular."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from jestkontrol import cizim, topla, uygulama  # noqa: E402
from jestkontrol.el_takip import El  # noqa: E402
from jestkontrol.karar import Tetikleyici  # noqa: E402

from .conftest import sahte_el  # noqa: E402


def test_turkce_metin_ve_iskelet_cizilir(rng):
    kare = np.zeros((480, 640, 3), dtype=np.uint8)
    cizim.iskelet(kare, sahte_el(rng, 0))
    cizim.metinler(kare, [("Başparmak yukarı • İşaret ğüşıöç", (10, 10), 24, cizim.BEYAZ)])
    cizim.cubuk(kare, 10, 100, 200, 0.5)
    assert kare.any()


def test_uygulama_arayuzu(rng):
    kare = np.zeros((480, 640, 3), dtype=np.uint8)
    t = Tetikleyici(baslangicta_kilitli=True)
    uygulama._arayuz(kare, "avuc", 0.93, t, [("Oynat / duraklat", 0.0)], 30.0, False, 1.0)
    uygulama._arayuz(kare, None, 0.0, t, [], 30.0, True, 1.0)
    assert kare.any()


def test_veri_toplama_arayuzu(rng):
    kare = np.zeros((480, 640, 3), dtype=np.uint8)
    el = El(sahte_el(rng, 0), "Right", 0.99)
    topla._arayuz(kare, 2, {"avuc": 12}, 0.0, True, 50, 200, el)
    topla._arayuz(kare, 0, {}, None, False, 0, 200, None)
    assert kare.any()
