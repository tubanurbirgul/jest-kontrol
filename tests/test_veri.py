import numpy as np
import pytest

from jestkontrol import veri
from jestkontrol.ozellikler import normalize_et

from .conftest import sahte_el


def test_yazip_okuma(tmp_path, rng):
    yol = tmp_path / "alt" / "veri.csv"
    ornekler = [normalize_et(sahte_el(rng, i)) for i in range(3)]
    for etiket, x in zip(["avuc", "yumruk", "avuc"], ornekler, strict=True):
        veri.ornek_ekle(yol, etiket, x)

    x, y = veri.yukle(yol)
    assert x.shape == (3, 63)
    assert list(y) == ["avuc", "yumruk", "avuc"]
    assert np.allclose(x, np.stack(ornekler), atol=1e-4)
    assert veri.sayilar(yol) == {"avuc": 2, "yumruk": 1}


def test_eksik_dosya_anlasilir_hata(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"jestkontrol\.topla"):
        veri.yukle(tmp_path / "yok.csv")
    assert veri.sayilar(tmp_path / "yok.csv") == {}


def test_yanlis_ozellik_sayisi_reddedilir(tmp_path):
    with pytest.raises(ValueError):
        veri.ornek_ekle(tmp_path / "v.csv", "avuc", np.zeros(10))


def test_bozuk_baslik_reddedilir(tmp_path):
    yol = tmp_path / "v.csv"
    yol.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="başlık"):
        veri.yukle(yol)
