"""Uygulama ekranını README için demo GIF'i olarak kaydeder ve GIF'leri küçültür.

Kayıt yalnızca kullanıcı ``R`` tuşuna bastığında başlar ve dosya yalnızca kullanıcının
verdiği yola yazılır. Varsayılan olarak hiçbir görüntü kaydedilmez.

Var olan bir GIF'i küçültmek için::

    python -m jestkontrol.gif docs/demo.gif               # yerinde küçültür
    python -m jestkontrol.gif docs/demo.gif --fps 6 --genislik 360
"""

from __future__ import annotations

import argparse
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from . import konsol

# cizim.py'deki arayüz renkleri (BGR)
ARAYUZ_RENKLERI = ((80, 200, 120), (0, 165, 255), (60, 60, 230), (255, 255, 255), (160, 160, 160))


class GifKaydedici:
    """Kareleri bellekte toplar, ``kaydet`` ile küçültülmüş bir GIF olarak yazar.

    Kareler kameranın hızından bağımsız olarak **zamana göre** seçilir (saniyede
    ``fps`` kare): 30 FPS ve 60 FPS kameralar aynı boyutta GIF üretir. Kayıt en fazla
    ``max_sure`` saniye sürer.
    """

    def __init__(
        self, yol: Path, genislik: int = 400, fps: float = 8.0, max_sure: float = 15.0
    ) -> None:
        self.yol = Path(yol)
        self.genislik = genislik
        self.aralik = 1.0 / fps
        self.max_kare = int(max_sure * fps)
        self.kayitta = False
        self._kareler: list[np.ndarray] = []
        self._zamanlar: list[float] = []

    def baslat(self) -> None:
        self._kareler.clear()
        self._zamanlar.clear()
        self.kayitta = True

    def ekle(self, bgr_kare: np.ndarray, zaman: float | None = None) -> None:
        """Kayıttaysa ve son kareden bu yana yeterli süre geçtiyse kareyi ekler."""
        if not self.kayitta:
            return
        zaman = time.monotonic() if zaman is None else zaman
        if self._zamanlar and zaman - self._zamanlar[-1] < self.aralik:
            return
        import cv2

        y, x = bgr_kare.shape[:2]
        kucuk = cv2.resize(
            bgr_kare, (self.genislik, round(y * self.genislik / x)), interpolation=cv2.INTER_AREA
        )
        self._kareler.append(cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB))
        self._zamanlar.append(zaman)
        if len(self._kareler) >= self.max_kare:
            self.kayitta = False

    @property
    def kare_sayisi(self) -> int:
        return len(self._kareler)

    def kaydet(self) -> Path | None:
        """Toplanan kareleri GIF olarak yazar; kare yoksa ``None`` döndürür."""
        self.kayitta = False
        if not self._kareler:
            return None
        sureler = [max(20, round((b - a) * 1000)) for a, b in pairwise(self._zamanlar)]
        sureler.append(round(self.aralik * 1000))
        gif_yaz(self.yol, self._kareler, sureler)
        self._kareler.clear()
        self._zamanlar.clear()
        return self.yol


def gif_yaz(yol: Path, rgb_kareler: list[np.ndarray], sureler_ms: list[int]) -> None:
    """Kareleri tek bir ortak paletle GIF olarak yazar.

    Her kareye ayrı palet vermek yerine ortak bir 96 renklik palet kullanılır; kamera
    görüntüsündeki gürültü kareler arasında daha az fark yaratır ve dosya belirgin
    şekilde küçülür. Palet, kaydın farklı anlarından seçilen karelerden çıkarılır;
    böylece sonradan kadraja giren el gibi renkler de palette yer alır.
    """
    from PIL import Image

    secilen = np.linspace(0, len(rgb_kareler) - 1, num=min(8, len(rgb_kareler))).astype(int)
    ornek_kareler = [rgb_kareler[i] for i in secilen]
    # Arayüz renkleri ekranda az yer kapladığı için palette kaybolabilir (ör. yeşil
    # başlık griye döner). Her birinden bir şerit ekleyerek palette yer almaları sağlanır.
    genislik = rgb_kareler[0].shape[1]
    for b, g, r in ARAYUZ_RENKLERI:
        ornek_kareler.append(np.full((24, genislik, 3), (r, g, b), dtype=np.uint8))
    ornek = np.concatenate(ornek_kareler, axis=0)
    palet = Image.fromarray(ornek).quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    goruntuler = [
        Image.fromarray(k).quantize(palette=palet, dither=Image.Dither.NONE) for k in rgb_kareler
    ]
    yol.parent.mkdir(parents=True, exist_ok=True)
    goruntuler[0].save(
        yol,
        save_all=True,
        append_images=goruntuler[1:],
        duration=sureler_ms,
        loop=0,
        optimize=True,
        disposal=1,
    )


def kucult(
    kaynak: Path, hedef: Path | None = None, genislik: int = 400, fps: float = 8.0
) -> tuple[int, int]:
    """Var olan bir GIF'i küçültür. ``(eski_bayt, yeni_bayt)`` döndürür."""
    from PIL import Image, ImageSequence

    hedef = hedef or kaynak
    eski = kaynak.stat().st_size
    aralik_ms = 1000.0 / fps

    kareler: list[np.ndarray] = []
    sureler: list[int] = []
    gecen = birikim = 0.0
    with Image.open(kaynak) as gif:
        for kare in ImageSequence.Iterator(gif):
            sure = kare.info.get("duration", 33) or 33
            if not kareler or gecen >= aralik_ms:
                rgb = kare.convert("RGB")
                yeni_y = round(rgb.height * genislik / rgb.width)
                kareler.append(np.asarray(rgb.resize((genislik, yeni_y), Image.Resampling.LANCZOS)))
                if sureler:
                    sureler[-1] = round(birikim)
                sureler.append(round(aralik_ms))
                gecen = birikim = 0.0
            gecen += sure
            birikim += sure

    if sureler:
        sureler[-1] = max(round(birikim), 20)
    gif_yaz(hedef, kareler, sureler)
    return eski, hedef.stat().st_size


def main(argv: list[str] | None = None) -> None:
    konsol.hazirla()
    ap = argparse.ArgumentParser(description="Bir GIF'i README için küçültür.")
    ap.add_argument("gif", type=Path)
    ap.add_argument("--cikti", type=Path, default=None, help="Varsayılan: dosyanın üzerine yazar")
    ap.add_argument("--genislik", type=int, default=400)
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args(argv)

    eski, yeni = kucult(args.gif, args.cikti, args.genislik, args.fps)
    print(f"{args.cikti or args.gif}: {eski / 1e6:.1f} MB → {yeni / 1e6:.1f} MB")
    if yeni > 8e6:
        print("Hâlâ büyük; --fps 6 --genislik 360 deneyin ya da daha kısa bir kayıt alın.")


if __name__ == "__main__":
    main()
