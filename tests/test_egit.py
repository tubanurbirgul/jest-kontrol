import json

import pytest

pytest.importorskip("tensorflow")


@pytest.mark.yavas
def test_sahte_veriyle_uctan_uca_egitim(tmp_path, sahte_veri):
    from jestkontrol.egit import egit
    from jestkontrol.tahmin import Tahminci

    modeller, raporlar = tmp_path / "models", tmp_path / "raporlar"
    metrikler = egit(
        veri_yolu=sahte_veri,
        model_yolu=modeller / "m.keras",
        tflite_yolu=modeller / "m.tflite",
        etiket_yolu=modeller / "etiketler.json",
        rapor_klasoru=raporlar,
        epok=40,
        cogaltma=1,
        sessiz=True,
    )

    # Sınıflar belirgin şekilde ayrık olduğu için model neredeyse kusursuz olmalı
    assert metrikler["test_dogrulugu"] >= 0.9
    assert metrikler["tflite_test_dogrulugu"] >= 0.9
    assert set(metrikler["tahmin_gecikmesi"]) == {"keras_tf_function_ms", "tflite_ms"}
    assert metrikler["ozellik_sayisi"] == 83
    assert set(metrikler["sinif_basina"]) == {"avuc", "yumruk", "zafer"}
    for dosya in ["m.keras", "m.tflite", "etiketler.json"]:
        assert (modeller / dosya).stat().st_size > 0
    for dosya in ["metrikler.json", "karisiklik_matrisi.png", "egitim_grafigi.png"]:
        assert (raporlar / dosya).stat().st_size > 0
    assert json.loads((modeller / "etiketler.json").read_text("utf-8")) == [
        "avuc",
        "yumruk",
        "zafer",
    ]

    # Kaydedilen model yeniden yüklenip kullanılabilmeli
    from jestkontrol import veri

    x, y = veri.yukle(sahte_veri)
    for tflite_yolu, tur in [(modeller / "m.tflite", "tflite"), (None, "keras")]:
        tahminci = Tahminci.yukle(modeller / "m.keras", modeller / "etiketler.json", tflite_yolu)
        assert tahminci.tur == tur
        assert tahminci.girdi_boyutu == 83
        etiket, guven = tahminci.en_olasi(tahminci.tahmin_et(x[0]))
        assert etiket == y[0]
        assert 0 < guven <= 1


def test_tek_sinifla_egitim_reddedilir(tmp_path, rng):
    from jestkontrol import veri
    from jestkontrol.egit import egit
    from jestkontrol.ozellikler import normalize_et

    from .conftest import sahte_el

    yol = tmp_path / "v.csv"
    for _ in range(10):
        veri.ornek_ekle(yol, "avuc", normalize_et(sahte_el(rng, 0)))
    with pytest.raises(ValueError, match="en az 2"):
        egit(
            veri_yolu=yol,
            model_yolu=tmp_path / "m.keras",
            tflite_yolu=None,
            etiket_yolu=tmp_path / "e.json",
            rapor_klasoru=tmp_path,
            sessiz=True,
        )
