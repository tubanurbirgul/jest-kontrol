"""OpenCV görüntüsü üzerine el iskeleti, Türkçe metin ve arayüz öğeleri çizer.

OpenCV'nin ``putText`` fonksiyonu yalnızca ASCII destekler; "ş, ğ, ı, İ" gibi
harfler soru işareti olarak çıkar. Bu yüzden metinler Pillow ile çizilir.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ozellikler import BAGLANTILAR

YESIL = (80, 200, 120)
BEYAZ = (255, 255, 255)
GRI = (160, 160, 160)
TURUNCU = (0, 165, 255)
KIRMIZI = (60, 60, 230)

_FONT_ADAYLARI = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "DejaVuSans.ttf",
)


@lru_cache(maxsize=8)
def _font(boyut: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for yol in _FONT_ADAYLARI:
        try:
            return ImageFont.truetype(yol, boyut)
        except OSError:
            continue
    return ImageFont.load_default(boyut)


def iskelet(kare: np.ndarray, noktalar: np.ndarray, renk=YESIL) -> None:
    """Normalize (0-1) el noktalarını kare üzerine çizer."""
    y, x = kare.shape[:2]
    piksel = [(int(n[0] * x), int(n[1] * y)) for n in noktalar]
    for a, b in BAGLANTILAR:
        cv2.line(kare, piksel[a], piksel[b], renk, 2, cv2.LINE_AA)
    for i, p in enumerate(piksel):
        cv2.circle(kare, p, 5 if i in (4, 8, 12, 16, 20) else 3, BEYAZ, -1, cv2.LINE_AA)


def metinler(kare: np.ndarray, ogeler: list[tuple[str, tuple[int, int], int, tuple]]) -> None:
    """``(metin, (x, y), boyut, bgr_renk)`` öğelerini tek seferde çizer (yerinde)."""
    if not ogeler:
        return
    goruntu = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    cizici = ImageDraw.Draw(goruntu)
    for metin, konum, boyut, (b, g, r) in ogeler:
        cizici.text(
            konum, metin, font=_font(boyut), fill=(r, g, b), stroke_width=2, stroke_fill=(0, 0, 0)
        )
    kare[:] = cv2.cvtColor(np.asarray(goruntu), cv2.COLOR_RGB2BGR)


def panel(kare: np.ndarray, x1: int, y1: int, x2: int, y2: int, saydamlik: float = 0.55) -> None:
    """Metinlerin okunması için yarı saydam koyu bir arka plan çizer."""
    alan = kare[y1:y2, x1:x2]
    kare[y1:y2, x1:x2] = (alan * (1 - saydamlik)).astype(np.uint8)


def cubuk(kare: np.ndarray, x: int, y: int, genislik: int, oran: float, renk=YESIL) -> None:
    cv2.rectangle(kare, (x, y), (x + genislik, y + 8), (70, 70, 70), -1)
    cv2.rectangle(kare, (x, y), (x + int(genislik * max(0.0, min(oran, 1.0))), y + 8), renk, -1)
