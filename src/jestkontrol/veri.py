"""Toplanan örneklerin CSV dosyasına yazılması ve okunması.

Biçim: ilk sütun etiket, ardından 63 normalize özellik. Her satır kameradan alınmış
bir karedir. Düz CSV seçildi; böylece veri seti GitHub'da incelenebilir ve
herhangi bir araçla açılabilir.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .ozellikler import OZELLIK_SAYISI

BASLIK = ["etiket", *[f"{eksen}{i}" for i in range(21) for eksen in "xyz"]]


def ornek_ekle(yol: Path, etiket: str, ozellik: np.ndarray) -> None:
    """Dosyaya tek bir örnek ekler; dosya yoksa başlıkla birlikte oluşturur."""
    ozellik = np.asarray(ozellik, dtype=np.float32).reshape(-1)
    if ozellik.shape[0] != OZELLIK_SAYISI:
        raise ValueError(f"{OZELLIK_SAYISI} özellik bekleniyordu, {ozellik.shape[0]} geldi")

    yol.parent.mkdir(parents=True, exist_ok=True)
    yeni = not yol.exists() or yol.stat().st_size == 0
    with yol.open("a", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        if yeni:
            yazici.writerow(BASLIK)
        yazici.writerow([etiket, *(f"{v:.5f}" for v in ozellik)])


def yukle(yol: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(X, y)`` döndürür: X şekli ``(n, 63)``, y etiket dizisi."""
    if not yol.exists():
        raise FileNotFoundError(
            f"{yol} bulunamadı. Önce 'python -m jestkontrol.topla' ile veri toplayın."
        )
    etiketler: list[str] = []
    satirlar: list[list[float]] = []
    with yol.open(newline="", encoding="utf-8") as f:
        okuyucu = csv.reader(f)
        basligi = next(okuyucu, None)
        if basligi != BASLIK:
            raise ValueError(f"{yol} beklenen biçimde değil (başlık uyuşmuyor).")
        for satir in okuyucu:
            if not satir:
                continue
            etiketler.append(satir[0])
            satirlar.append([float(v) for v in satir[1:]])
    if not satirlar:
        raise ValueError(f"{yol} içinde örnek yok.")
    return np.asarray(satirlar, dtype=np.float32), np.asarray(etiketler)


def sayilar(yol: Path) -> Counter[str]:
    """Her etiketten kaç örnek olduğunu döndürür (dosya yoksa boş)."""
    if not yol.exists():
        return Counter()
    with yol.open(newline="", encoding="utf-8") as f:
        okuyucu = csv.reader(f)
        next(okuyucu, None)
        return Counter(satir[0] for satir in okuyucu if satir)
