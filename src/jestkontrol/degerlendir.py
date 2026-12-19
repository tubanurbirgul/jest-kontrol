"""Eğitilmiş modeli, eğitimde hiç kullanılmamış ayrı bir veri setiyle değerlendirir.

Eğitim sırasındaki test kümesi, eğitim verisiyle aynı kayıt oturumlarından rastgele
seçilir. Art arda gelen kareler birbirine çok benzediği için bu ölçüm iyimserdir.
Gerçekçi bir değer için başka bir gün, farklı ışıkta (mümkünse başka bir kişiyle)
yeni veri toplanır ve model yalnızca bu veriyle sınanır.

Kullanım::

    python -m jestkontrol.topla --veri data/ayri_oturum.csv --adet 100
    python -m jestkontrol.degerlendir --veri data/ayri_oturum.csv

Üretilenler:
    raporlar/ayri_oturum_metrikler.json
    raporlar/ayri_oturum_karisiklik_matrisi.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import konsol, veri
from .tahmin import Tahminci
from .yollar import KOK, RAPOR_KLASORU

AYRI_OTURUM_YOLU = KOK / "data" / "ayri_oturum.csv"


def degerlendir(veri_yolu: Path, tahminci: Tahminci, rapor_klasoru: Path = RAPOR_KLASORU) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix

    from .egit import karisiklik_matrisi_ciz

    x, y_metin = veri.yukle(veri_yolu)
    bilinmeyen = sorted(set(y_metin) - set(tahminci.siniflar))
    if bilinmeyen:
        raise ValueError(f"Modelin bilmediği hareketler var: {', '.join(bilinmeyen)}")

    siniflar = tahminci.siniflar
    sinif_no = {s: i for i, s in enumerate(siniflar)}
    y = np.array([sinif_no[s] for s in y_metin])
    olasiliklar = np.stack([tahminci.tahmin_et(ornek) for ornek in x])
    tahmin = np.argmax(olasiliklar, axis=1)
    guven = olasiliklar[np.arange(len(tahmin)), tahmin]

    etiketler = list(range(len(siniflar)))
    rapor = classification_report(
        y, tahmin, labels=etiketler, target_names=siniflar, output_dict=True, zero_division=0
    )
    matris = confusion_matrix(y, tahmin, labels=etiketler)

    # En çok karışan hareket çiftleri (gerçek → tahmin)
    karisanlar = [
        {"gercek": siniflar[i], "tahmin": siniflar[j], "adet": int(matris[i, j])}
        for i in etiketler
        for j in etiketler
        if i != j and matris[i, j]
    ]
    karisanlar.sort(key=lambda k: -k["adet"])

    var_olan = sorted(set(y_metin))
    metrikler = {
        "veri": str(veri_yolu.name),
        "ornek_sayisi": len(x),
        "dogruluk": round(float(np.mean(tahmin == y)), 4),
        "makro_f1": round(float(np.mean([rapor[s]["f1-score"] for s in var_olan])), 4),
        "ortalama_guven": round(float(np.mean(guven)), 4),
        "sinif_basina": {
            s: {
                "precision": round(rapor[s]["precision"], 4),
                "recall": round(rapor[s]["recall"], 4),
                "f1": round(rapor[s]["f1-score"], 4),
                "destek": int(rapor[s]["support"]),
            }
            for s in var_olan
        },
        "en_cok_karisanlar": karisanlar[:5],
    }

    rapor_klasoru.mkdir(parents=True, exist_ok=True)
    (rapor_klasoru / "ayri_oturum_metrikler.json").write_text(
        json.dumps(metrikler, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    karisiklik_matrisi_ciz(
        matris,
        siniflar,
        rapor_klasoru / "ayri_oturum_karisiklik_matrisi.png",
        "Karışıklık matrisi (ayrı oturum)",
    )
    return metrikler


def main(argv: list[str] | None = None) -> None:
    konsol.hazirla()
    ap = argparse.ArgumentParser(description="Modeli ayrı bir oturumda toplanan veriyle sınar.")
    ap.add_argument("--veri", type=Path, default=AYRI_OTURUM_YOLU)
    args = ap.parse_args(argv)

    from .egit import ad

    m = degerlendir(args.veri, Tahminci.yukle())
    print()
    print(f"Ayrı oturum doğruluğu : %{m['dogruluk'] * 100:.1f}  ({m['ornek_sayisi']} örnek)")
    print(f"Makro F1              : {m['makro_f1']:.3f}")
    print(f"Ortalama güven        : %{m['ortalama_guven'] * 100:.1f}")
    print("\nHareket başına doğru tanıma (recall):")
    for kod, d in m["sinif_basina"].items():
        print(f"  {ad(kod):<24} %{d['recall'] * 100:5.1f}")
    if m["en_cok_karisanlar"]:
        print("\nEn çok karışanlar:")
        for k in m["en_cok_karisanlar"]:
            print(f"  {ad(k['gercek'])} → {ad(k['tahmin'])}: {k['adet']}")
    print(f"\nRaporlar: {RAPOR_KLASORU}")


if __name__ == "__main__":
    main()
