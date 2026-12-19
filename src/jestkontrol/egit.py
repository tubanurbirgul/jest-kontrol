"""Modeli toplanan veriyle eğitir, test kümesinde değerlendirir ve rapor üretir.

Kullanım::

    python -m jestkontrol.egit                 # data/veri.csv ile eğit
    python -m jestkontrol.egit --epok 200 --cogaltma 4

Üretilenler:
    models/jest_model.keras         eğitilmiş Keras modeli
    models/jest_model.tflite        mobil/gömülü cihazlar için TFLite modeli
    models/etiketler.json           sınıf sırası
    raporlar/metrikler.json         doğruluk, sınıf bazında precision/recall/F1
    raporlar/karisiklik_matrisi.png karışıklık matrisi
    raporlar/egitim_grafigi.png     epok başına kayıp ve doğruluk
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import konsol, veri
from .hareketler import bul
from .ozellikler import MODEL_GIRDI_SAYISI, cogalt, model_girdisi
from .tahmin import keras_calistirici, tflite_calistirici
from .yollar import ETIKET_YOLU, KERAS_MODEL_YOLU, RAPOR_KLASORU, TFLITE_MODEL_YOLU, VERI_YOLU


def tohumla(tohum: int) -> None:
    import tensorflow as tf

    random.seed(tohum)
    np.random.seed(tohum)
    tf.random.set_seed(tohum)


def bol(x: np.ndarray, y: np.ndarray, tohum: int):
    """%70 eğitim, %15 doğrulama, %15 test; her sınıfın oranı korunur (stratified)."""
    from sklearn.model_selection import train_test_split

    x_egit, x_kalan, y_egit, y_kalan = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=tohum
    )
    x_dogrula, x_test, y_dogrula, y_test = train_test_split(
        x_kalan, y_kalan, test_size=0.50, stratify=y_kalan, random_state=tohum
    )
    return x_egit, x_dogrula, x_test, y_egit, y_dogrula, y_test


def egit(
    veri_yolu: Path = VERI_YOLU,
    model_yolu: Path = KERAS_MODEL_YOLU,
    tflite_yolu: Path | None = TFLITE_MODEL_YOLU,
    etiket_yolu: Path = ETIKET_YOLU,
    rapor_klasoru: Path = RAPOR_KLASORU,
    epok: int = 150,
    cogaltma: int = 3,
    tohum: int = 42,
    sessiz: bool = False,
) -> dict:
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    from .model import olustur

    tohumla(tohum)
    x, y_metin = veri.yukle(veri_yolu)

    siniflar = sorted(set(y_metin))
    if len(siniflar) < 2:
        raise ValueError("Eğitim için en az 2 farklı hareketten veri gerekli.")
    sinif_no = {s: i for i, s in enumerate(siniflar)}
    y = np.array([sinif_no[s] for s in y_metin], dtype=np.int64)

    x_egit, x_dogrula, x_test, y_egit, y_dogrula, y_test = bol(x, y, tohum)

    # Çoğaltma yalnızca eğitim kümesine uygulanır; doğrulama/test gerçek veridir.
    rng = np.random.default_rng(tohum)
    x_egit_cogul = cogalt(x_egit, rng, kopya=cogaltma)
    y_egit_cogul = np.tile(y_egit, cogaltma + 1)

    # Parmak açıları çoğaltılmış (döndürülmüş, gürültülü) koordinatlardan hesaplanır.
    x_egit_cogul = model_girdisi(x_egit_cogul)
    x_dogrula, x_test = model_girdisi(x_dogrula), model_girdisi(x_test)

    # Sınıflar dengesizse az örnekli sınıfların kayba katkısı artırılır.
    say = np.bincount(y_egit_cogul, minlength=len(siniflar))
    agirliklar = {i: len(y_egit_cogul) / (len(siniflar) * max(n, 1)) for i, n in enumerate(say)}

    model = olustur(len(siniflar))
    geri_cagrilar = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8),
    ]
    baslangic = time.perf_counter()
    gecmis = model.fit(
        x_egit_cogul,
        y_egit_cogul,
        validation_data=(x_dogrula, y_dogrula),
        epochs=epok,
        batch_size=64,
        class_weight=agirliklar,
        callbacks=geri_cagrilar,
        verbose=0 if sessiz else 2,
    )
    sure = time.perf_counter() - baslangic

    tahmin = np.argmax(model.predict(x_test, verbose=0), axis=1)
    test_dogruluk = float(np.mean(tahmin == y_test))
    rapor = classification_report(
        y_test,
        tahmin,
        labels=list(range(len(siniflar))),
        target_names=siniflar,
        output_dict=True,
        zero_division=0,
    )
    matris = confusion_matrix(y_test, tahmin, labels=list(range(len(siniflar))))

    model_yolu.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_yolu)
    etiket_yolu.write_text(json.dumps(siniflar, ensure_ascii=False, indent=2), encoding="utf-8")

    # Gerçek zamanlı kullanım için tek karelik tahmin süreleri ölçülür.
    gecikme = {"keras_tf_function_ms": _gecikme_olc(keras_calistirici(model), x_test[:1])}
    tflite_dogruluk = tflite_kb = None
    if tflite_yolu is not None:
        tflite_baytlari = tflite_disa_aktar(model, tflite_yolu)
        tflite = tflite_calistirici(tflite_baytlari)
        gecikme["tflite_ms"] = _gecikme_olc(tflite, x_test[:1])
        # TFLite dönüşümünde ağırlıklar 8 bit'e sıkıştırılır; doğruluk kaybını ölç.
        tflite_tahmin = np.array([np.argmax(tflite(x_test[i : i + 1])) for i in range(len(x_test))])
        tflite_dogruluk = round(float(np.mean(tflite_tahmin == y_test)), 4)
        tflite_kb = round(len(tflite_baytlari) / 1024, 1)

    metrikler = {
        "test_dogrulugu": round(test_dogruluk, 4),
        "makro_f1": round(rapor["macro avg"]["f1-score"], 4),
        "ornek_sayisi": {
            "toplam": len(x),
            "egitim": len(x_egit),
            "egitim_cogaltilmis": len(x_egit_cogul),
            "dogrulama": len(x_dogrula),
            "test": len(x_test),
        },
        "sinif_basina": {
            s: {
                "precision": round(rapor[s]["precision"], 4),
                "recall": round(rapor[s]["recall"], 4),
                "f1": round(rapor[s]["f1-score"], 4),
                "destek": int(rapor[s]["support"]),
            }
            for s in siniflar
        },
        "epok": len(gecmis.history["loss"]),
        "egitim_suresi_sn": round(sure, 1),
        "tflite_test_dogrulugu": tflite_dogruluk,
        "tflite_boyut_kb": tflite_kb,
        "tahmin_gecikmesi": gecikme,
        "ozellik_sayisi": MODEL_GIRDI_SAYISI,
        "parametre_sayisi": int(model.count_params()),
    }

    rapor_klasoru.mkdir(parents=True, exist_ok=True)
    (rapor_klasoru / "metrikler.json").write_text(
        json.dumps(metrikler, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    grafikleri_ciz(gecmis.history, matris, siniflar, rapor_klasoru)
    return metrikler


def tflite_disa_aktar(model, yol: Path) -> bytes:
    import tensorflow as tf

    donusturucu = tf.lite.TFLiteConverter.from_keras_model(model)
    donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
    baytlar = donusturucu.convert()
    yol.write_bytes(baytlar)
    return baytlar


def _gecikme_olc(fonksiyon, ornek: np.ndarray, tekrar: int = 200) -> float:
    fonksiyon(ornek)  # ısınma
    t0 = time.perf_counter()
    for _ in range(tekrar):
        fonksiyon(ornek)
    return round((time.perf_counter() - t0) / tekrar * 1000, 3)


def karisiklik_matrisi_ciz(matris: np.ndarray, siniflar: list[str], yol: Path, baslik: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    adlar = [ad(s) for s in siniflar]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    oranlar = matris / np.maximum(matris.sum(axis=1, keepdims=True), 1)
    ax.imshow(oranlar, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(adlar)), adlar, rotation=40, ha="right")
    ax.set_yticks(range(len(adlar)), adlar)
    ax.set_xlabel("Tahmin edilen")
    ax.set_ylabel("Gerçek")
    ax.set_title(baslik)
    for i in range(len(adlar)):
        for j in range(len(adlar)):
            if matris[i, j]:
                ax.text(
                    j,
                    i,
                    str(matris[i, j]),
                    ha="center",
                    va="center",
                    color="white" if oranlar[i, j] > 0.5 else "black",
                    fontsize=9,
                )
    fig.tight_layout()
    fig.savefig(yol, dpi=140)
    plt.close(fig)


def grafikleri_ciz(gecmis: dict, matris: np.ndarray, siniflar: list[str], klasor: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    karisiklik_matrisi_ciz(
        matris, siniflar, klasor / "karisiklik_matrisi.png", "Karışıklık matrisi (test kümesi)"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(gecmis["loss"], label="eğitim")
    ax1.plot(gecmis["val_loss"], label="doğrulama")
    ax1.set_title("Kayıp")
    ax1.set_xlabel("Epok")
    ax1.legend()
    ax2.plot(gecmis["accuracy"], label="eğitim")
    ax2.plot(gecmis["val_accuracy"], label="doğrulama")
    ax2.set_title("Doğruluk")
    ax2.set_xlabel("Epok")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(klasor / "egitim_grafigi.png", dpi=140)
    plt.close(fig)


def ad(kod: str) -> str:
    """Hareket kodunun Türkçe adı (bilinmiyorsa kodun kendisi)."""
    try:
        return bul(kod).ad
    except KeyError:
        return kod


def main(argv: list[str] | None = None) -> None:
    konsol.hazirla()
    ap = argparse.ArgumentParser(description="El hareketi modelini eğitir.")
    ap.add_argument("--veri", type=Path, default=VERI_YOLU)
    ap.add_argument("--epok", type=int, default=150)
    ap.add_argument(
        "--cogaltma", type=int, default=3, help="Her eğitim örneğinden kaç yapay kopya üretileceği"
    )
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args(argv)

    m = egit(veri_yolu=args.veri, epok=args.epok, cogaltma=args.cogaltma, tohum=args.tohum)
    print()
    print(f"Test doğruluğu : %{m['test_dogrulugu'] * 100:.1f}")
    print(f"Makro F1       : {m['makro_f1']:.3f}")
    if m["tflite_test_dogrulugu"] is not None:
        print(f"TFLite doğruluk: %{m['tflite_test_dogrulugu'] * 100:.1f}")
    for ad, deger in m["tahmin_gecikmesi"].items():
        print(f"  {ad:<22}: {deger}")
    print(f"Raporlar       : {RAPOR_KLASORU}")


if __name__ == "__main__":
    main()
