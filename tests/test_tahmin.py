import numpy as np
import pytest

from jestkontrol.tahmin import Tahminci


def test_sahte_model_ile_tahmin():
    tahminci = Tahminci(["avuc", "yumruk"], lambda x: np.array([[0.2, 0.8]]))
    olasiliklar = tahminci.tahmin_et(np.zeros(63))
    assert olasiliklar.shape == (2,)
    assert tahminci.en_olasi(olasiliklar) == ("yumruk", pytest.approx(0.8))


def test_model_yoksa_anlasilir_hata(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"jestkontrol\.egit"):
        Tahminci.yukle(tmp_path / "yok.keras", tmp_path / "etiket.json", tmp_path / "yok.tflite")


def test_varsayilan_modele_parmak_acilari_eklenir():
    gorulen = {}

    def fonk(x):
        gorulen["sekil"] = x.shape
        return np.array([[1.0]])

    Tahminci(["avuc"], fonk).tahmin_et(np.random.default_rng(0).normal(size=63))
    assert gorulen["sekil"] == (1, 83)


def test_eski_63_ozellikli_model_desteklenir():
    gorulen = {}

    def fonk(x):
        gorulen["sekil"] = x.shape
        return np.array([[1.0]])

    Tahminci(["avuc"], fonk, girdi_boyutu=63).tahmin_et(np.zeros(63))
    assert gorulen["sekil"] == (1, 63)


def test_desteklenmeyen_girdi_boyutu():
    with pytest.raises(ValueError, match="desteklenmiyor"):
        Tahminci(["avuc"], lambda x: x, girdi_boyutu=50)
