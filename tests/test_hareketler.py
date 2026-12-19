import pytest

from jestkontrol.hareketler import HAREKETLER, KILIT_HAREKETI, bul, kodlar


def test_kodlar_benzersiz_ve_ascii():
    assert len(set(kodlar())) == len(HAREKETLER)
    assert all(k.isascii() and k.isidentifier() for k in kodlar())


def test_kilit_hareketi_tanimli_ve_tus_yok():
    assert bul(KILIT_HAREKETI).tus is None


def test_bilinmeyen_kod():
    with pytest.raises(KeyError):
        bul("yok")
