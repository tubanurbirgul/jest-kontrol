import json

import numpy as np
import pytest

from jestkontrol import veri
from jestkontrol.degerlendir import degerlendir
from jestkontrol.tahmin import Tahminci


def sahte_tahminci(siniflar, kural):
    """Özellik vektörünün ilk değerine göre (kural) olasılık üreten sahte model."""

    def fonk(x):
        p = np.full(len(siniflar), 0.01, dtype=np.float32)
        p[kural(float(x[0, 3]))] = 0.95
        return p[None, :]

    return Tahminci(siniflar, fonk)


def ornek(deger: float) -> np.ndarray:
    x = np.zeros(63, dtype=np.float32)
    x[3] = deger
    return x


def test_karisiklik_ve_metrikler(tmp_path):
    yol = tmp_path / "ayri.csv"
    # avuc: 4 örnek (1'i yanlışlıkla yumruk tahmin edilecek), yumruk: 4 örnek
    for d in [0.1, 0.1, 0.1, 0.9]:
        veri.ornek_ekle(yol, "avuc", ornek(d))
    for _ in range(4):
        veri.ornek_ekle(yol, "yumruk", ornek(0.9))

    tahminci = sahte_tahminci(["avuc", "yumruk", "zafer"], lambda v: 0 if v < 0.5 else 1)
    m = degerlendir(yol, tahminci, tmp_path / "raporlar")

    assert m["ornek_sayisi"] == 8
    assert m["dogruluk"] == pytest.approx(7 / 8)
    assert m["sinif_basina"]["avuc"]["recall"] == pytest.approx(0.75)
    assert m["sinif_basina"]["yumruk"]["recall"] == 1.0
    assert "zafer" not in m["sinif_basina"]  # veride olmayan sınıf ortalamayı bozmaz
    assert m["en_cok_karisanlar"] == [{"gercek": "avuc", "tahmin": "yumruk", "adet": 1}]

    kayitli = json.loads((tmp_path / "raporlar" / "ayri_oturum_metrikler.json").read_text("utf-8"))
    assert kayitli["dogruluk"] == m["dogruluk"]
    assert (tmp_path / "raporlar" / "ayri_oturum_karisiklik_matrisi.png").stat().st_size > 0


def test_modelin_bilmedigi_hareket_reddedilir(tmp_path):
    yol = tmp_path / "ayri.csv"
    veri.ornek_ekle(yol, "yeni_hareket", ornek(0.1))
    with pytest.raises(ValueError, match="yeni_hareket"):
        degerlendir(yol, sahte_tahminci(["avuc"], lambda v: 0), tmp_path)
