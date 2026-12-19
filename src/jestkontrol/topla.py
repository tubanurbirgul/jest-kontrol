"""Kameradan eğitim verisi toplama aracı.

Kullanım::

    python -m jestkontrol.topla            # varsayılan kamera
    python -m jestkontrol.topla --kamera 1 --adet 300

Kontroller:
    1-7     kaydedilecek hareketi seç
    BOŞLUK  kaydı başlat (3 sn geri sayım) / durdur
    Q, ESC  çık

İpucu: kayıt sırasında elinizi hafifçe döndürün, kameraya yaklaştırıp uzaklaştırın,
iki elinizi de kullanın. Model ne kadar çeşitli örnek görürse o kadar iyi genelleşir.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import konsol, veri
from .hareketler import HAREKETLER
from .ozellikler import normalize_et
from .yollar import VERI_YOLU

GERI_SAYIM_SN = 3.0


def main(argv: list[str] | None = None) -> None:
    konsol.hazirla()
    ap = argparse.ArgumentParser(description="El hareketi verisi toplar.")
    ap.add_argument("--kamera", type=int, default=0, help="Kamera numarası")
    ap.add_argument("--adet", type=int, default=200, help="Bir kayıtta toplanacak örnek")
    ap.add_argument(
        "--atla",
        type=int,
        default=2,
        help="Her kaçıncı karenin kaydedileceği (birbirinin aynısı örnekleri azaltır)",
    )
    ap.add_argument("--veri", type=Path, default=VERI_YOLU)
    args = ap.parse_args(argv)

    import cv2

    from . import cizim
    from .el_takip import ElTakipci

    kamera = cv2.VideoCapture(args.kamera)
    if not kamera.isOpened():
        raise SystemExit(f"Kamera {args.kamera} açılamadı. --kamera ile başka numara deneyin.")

    secili = 0
    kayit_baslangic: float | None = None
    kaydedilen = 0
    kare_no = 0
    sayilar = veri.sayilar(args.veri)

    with ElTakipci(el_sayisi=1) as takipci:
        while True:
            tamam, kare = kamera.read()
            if not tamam:
                break
            kare = cv2.flip(kare, 1)  # ayna görüntüsü: sağ el ekranda da sağda
            eller = takipci.bul(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            el = eller[0] if eller else None
            hareket = HAREKETLER[secili]

            kayitta = (
                kayit_baslangic is not None and time.monotonic() - kayit_baslangic >= GERI_SAYIM_SN
            )
            kare_no += 1
            if kayitta and el is not None and kare_no % args.atla == 0:
                veri.ornek_ekle(args.veri, hareket.kod, normalize_et(el.noktalar))
                kaydedilen += 1
                sayilar[hareket.kod] += 1
                if kaydedilen >= args.adet:
                    kayit_baslangic = None

            if el is not None:
                cizim.iskelet(kare, el.noktalar, cizim.KIRMIZI if kayitta else cizim.YESIL)

            _arayuz(kare, secili, sayilar, kayit_baslangic, kayitta, kaydedilen, args.adet, el)
            cv2.imshow("Veri toplama - jest-kontrol", kare)

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if ord("1") <= tus < ord("1") + len(HAREKETLER) and kayit_baslangic is None:
                secili = tus - ord("1")
            elif tus == ord(" "):
                if kayit_baslangic is None:
                    kayit_baslangic, kaydedilen = time.monotonic(), 0
                else:
                    kayit_baslangic = None

    kamera.release()
    cv2.destroyAllWindows()
    print("\nToplam örnek sayıları:")
    for h in HAREKETLER:
        print(f"  {h.ad:<24} {sayilar.get(h.kod, 0)}")


def _arayuz(kare, secili, sayilar, kayit_baslangic, kayitta, kaydedilen, hedef, el) -> None:
    from . import cizim

    y, x = kare.shape[:2]
    cizim.panel(kare, 0, 0, 300, 40 + 28 * len(HAREKETLER))
    ogeler = [("Hareketler (1-7)", (12, 8), 20, cizim.BEYAZ)]
    for i, h in enumerate(HAREKETLER):
        renk = cizim.YESIL if i == secili else cizim.GRI
        isaret = "> " if i == secili else "   "
        ogeler.append(
            (f"{isaret}{i + 1}. {h.ad}  ({sayilar.get(h.kod, 0)})", (12, 38 + 28 * i), 18, renk)
        )

    cizim.panel(kare, 0, y - 60, x, y)
    if kayit_baslangic is None:
        durum, renk = "BOŞLUK: kayda başla   •   Q: çık", cizim.BEYAZ
    elif not kayitta:
        kalan = GERI_SAYIM_SN - (time.monotonic() - kayit_baslangic)
        durum, renk = f"Hazırlan… {kalan:.0f}", cizim.TURUNCU
    elif el is None:
        durum, renk = "El görünmüyor — elini kameraya göster", cizim.TURUNCU
    else:
        durum, renk = f"KAYIT  {kaydedilen}/{hedef}", cizim.KIRMIZI
    ogeler.append((durum, (14, y - 48), 24, renk))
    cizim.metinler(kare, ogeler)
    if kayitta:
        cizim.cubuk(kare, x - 230, y - 34, 210, kaydedilen / hedef, cizim.KIRMIZI)


if __name__ == "__main__":
    main()
