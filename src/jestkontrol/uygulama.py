"""Gerçek zamanlı el hareketi ile bilgisayar kontrolü.

Kullanım::

    python -m jestkontrol.uygulama           # yalnızca gösterir, tuşa basmaz (güvenli)
    python -m jestkontrol.uygulama --etkin   # hareketler gerçekten tuşlara basar
    python -m jestkontrol.uygulama --gif docs/demo.gif   # R ile demo GIF'i kaydet

Akış (her kare için)::

    OpenCV kamera karesi → MediaPipe el noktaları → normalize özellik →
    TensorFlow modeli → yumuşatma → kararlılık/eşik → eylem (tuş)

Zafer (V) hareketi kontrolü kilitler/açar. Uygulama kilitli başlar; böylece
kamera açıldığı anda yanlışlıkla tuşlara basılmaz.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

from . import konsol
from .hareketler import bul
from .karar import Olay, Tetikleyici, Yumusatici
from .ozellikler import normalize_et


def tusa_bas(olay: Olay, etkin: bool) -> None:
    if not etkin or olay.tus is None:
        return
    import pyautogui

    pyautogui.press(olay.tus)


def main(argv: list[str] | None = None) -> None:
    konsol.hazirla()
    ap = argparse.ArgumentParser(description="El hareketleriyle bilgisayarı kontrol eder.")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument(
        "--etkin", action="store_true", help="Tuşlara gerçekten bas (varsayılan: yalnızca göster)"
    )
    ap.add_argument("--esik", type=float, default=0.85, help="En düşük güven (0-1)")
    ap.add_argument(
        "--kararlilik",
        type=float,
        default=0.35,
        help="Hareketin kabulü için kesintisiz görülmesi gereken süre (saniye)",
    )
    ap.add_argument(
        "--gif",
        type=Path,
        default=None,
        help="Demo GIF'inin kaydedileceği yol; R tuşu kaydı başlatır/durdurur (en fazla 15 sn)",
    )
    args = ap.parse_args(argv)

    import cv2

    from . import cizim
    from .el_takip import ElTakipci
    from .tahmin import Tahminci

    tahminci = Tahminci.yukle()
    yumusatici = Yumusatici(pencere_sn=0.15)
    tetikleyici = Tetikleyici(
        esik=args.esik, kararlilik_sn=args.kararlilik, baslangicta_kilitli=True
    )

    kamera = cv2.VideoCapture(args.kamera)
    if not kamera.isOpened():
        raise SystemExit(f"Kamera {args.kamera} açılamadı. --kamera ile başka numara deneyin.")

    son_eylemler: deque[tuple[str, float]] = deque(maxlen=4)
    kare_sureleri: deque[float] = deque(maxlen=30)

    gif = None
    if args.gif is not None:
        from .gif import GifKaydedici

        gif = GifKaydedici(args.gif)
        print(f"GIF kaydı hazır: R ile başlat/durdur → {args.gif}")

    with ElTakipci(el_sayisi=1) as takipci:
        while True:
            t0 = time.perf_counter()
            tamam, kare = kamera.read()
            if not tamam:
                break
            kare = cv2.flip(kare, 1)
            eller = takipci.bul(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            simdi = time.monotonic()

            hareket, guven = None, 0.0
            if eller:
                el = eller[0]
                olasiliklar = yumusatici.ekle(tahminci.tahmin_et(normalize_et(el.noktalar)), simdi)
                hareket, guven = tahminci.en_olasi(olasiliklar)
                cizim.iskelet(kare, el.noktalar)
            else:
                yumusatici.sifirla()

            olay = tetikleyici.guncelle(hareket, guven, simdi)
            if olay is not None:
                tusa_bas(olay, args.etkin)
                if olay.tur == "kilit":
                    metin = "Kontrol kilitlendi" if tetikleyici.kilitli else "Kontrol açıldı"
                else:
                    metin = bul(olay.hareket).aciklama
                son_eylemler.appendleft((metin, simdi))

            kare_sureleri.append(time.perf_counter() - t0)
            fps = len(kare_sureleri) / max(sum(kare_sureleri), 1e-6)
            _arayuz(kare, hareket, guven, tetikleyici, son_eylemler, fps, args.etkin, simdi)

            if gif is not None:
                gif.ekle(kare)  # kayıt işareti GIF'e girmesin diye önce kare eklenir
                if gif.kayitta:
                    _kayit_isareti(kare, gif.kare_sayisi, gif.max_kare)

            cv2.imshow("jest-kontrol", kare)
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if gif is not None and tus == ord("r"):
                if gif.kayitta:
                    _gifi_kaydet(gif)
                else:
                    gif.baslat()
            if gif is not None and not gif.kayitta and gif.kare_sayisi:
                _gifi_kaydet(gif)  # azami süre doldu

    if gif is not None and gif.kare_sayisi:
        _gifi_kaydet(gif)
    kamera.release()
    cv2.destroyAllWindows()


def _gifi_kaydet(gif) -> None:
    yol = gif.kaydet()
    if yol is not None:
        print(f"GIF kaydedildi: {yol} ({yol.stat().st_size / 1024 / 1024:.1f} MB)")


def _kayit_isareti(kare, kare_sayisi: int, max_kare: int) -> None:
    import cv2

    from . import cizim

    x = kare.shape[1]
    cv2.circle(kare, (x - 30, 30), 10, cizim.KIRMIZI, -1, cv2.LINE_AA)
    cizim.cubuk(kare, x - 150, 50, 130, kare_sayisi / max_kare, cizim.KIRMIZI)


def _arayuz(kare, hareket, guven, tetikleyici, son_eylemler, fps, etkin, simdi) -> None:
    from . import cizim

    y, x = kare.shape[:2]
    cizim.panel(kare, 0, 0, x, 118)
    ogeler = []
    if hareket is None:
        ogeler.append(("El bekleniyor…", (16, 12), 30, cizim.GRI))
    else:
        renk = cizim.YESIL if guven >= tetikleyici.esik else cizim.TURUNCU
        ogeler.append((bul(hareket).ad, (16, 8), 32, renk))
        ogeler.append((f"Güven %{guven * 100:.0f}", (16, 52), 18, cizim.BEYAZ))

    kilit = "KİLİTLİ (açmak için V yap)" if tetikleyici.kilitli else "AÇIK"
    mod = "tuşlar etkin" if etkin else "gösterim modu"
    ogeler.append(
        (
            f"{kilit}   •   {mod}   •   {fps:.0f} FPS",
            (16, 86),
            17,
            cizim.TURUNCU if tetikleyici.kilitli else cizim.YESIL,
        )
    )

    for i, (metin, zaman) in enumerate(son_eylemler):
        if simdi - zaman < 4:
            ogeler.append((f"→ {metin}", (16, y - 40 - 30 * i), 22, cizim.BEYAZ))
    cizim.metinler(kare, ogeler)

    if hareket is not None:
        cizim.cubuk(kare, 170, 60, 200, tetikleyici.ilerleme)


if __name__ == "__main__":
    main()
