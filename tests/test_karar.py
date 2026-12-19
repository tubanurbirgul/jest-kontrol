import numpy as np
import pytest

from jestkontrol.karar import Tetikleyici, Yumusatici


def kareler(t: Tetikleyici, hareket, sure, baslangic=0.0, fps=30, guven=0.95):
    """``sure`` saniye boyunca ``fps`` hızında kare gönderir, oluşan olayları döndürür."""
    olaylar = []
    for i in range(round(sure * fps)):
        olay = t.guncelle(hareket, guven, baslangic + i / fps)
        if olay:
            olaylar.append(olay)
    return olaylar


# --- Yumuşatma ---------------------------------------------------------------


def test_yumusatici_zaman_penceresinde_ortalama_alir():
    y = Yumusatici(pencere_sn=0.1)
    y.ekle(np.array([1.0, 0.0]), 0.00)
    assert np.allclose(y.ekle(np.array([0.0, 1.0]), 0.05), [0.5, 0.5])
    # 0.00'daki kare pencerenin (0.1 sn) dışına düştü
    assert np.allclose(y.ekle(np.array([0.0, 1.0]), 0.12), [0.0, 1.0])


def test_yumusatici_gecersiz_pencere():
    with pytest.raises(ValueError):
        Yumusatici(pencere_sn=0)


# --- Kararlılık ----------------------------------------------------------------


@pytest.mark.parametrize("fps", [30, 57, 60])
def test_onay_suresi_kamera_hizindan_bagimsiz(fps):
    """60 FPS kamerada da hareket ancak 0.35 sn sonra onaylanmalı (eski hata: 0.1 sn)."""
    t = Tetikleyici(kararlilik_sn=0.35)
    assert kareler(t, "avuc", 0.30, fps=fps) == []
    t = Tetikleyici(kararlilik_sn=0.35)
    assert len(kareler(t, "avuc", 0.40, fps=fps)) == 1


def test_gecis_sirasindaki_kisa_yanlis_tahmin_tetiklemez():
    """Yumruktan işaret parmağına geçerken 0.2 sn 'yumruk' görülse bile tetiklenmez."""
    t = Tetikleyici(kararlilik_sn=0.35)
    olaylar = kareler(t, "yumruk", 0.2)
    olaylar += kareler(t, "isaret_sag", 1.0, baslangic=0.2)
    assert [o.hareket for o in olaylar] == ["isaret_sag"]


def test_tek_seferlik_hareket_bir_kez_tetiklenir():
    t = Tetikleyici(kararlilik_sn=0.2)
    olaylar = kareler(t, "avuc", 2.0)
    assert [(o.hareket, o.tus) for o in olaylar] == [("avuc", "playpause")]


def test_tutulan_harekette_araya_giren_yanlis_kare_tekrar_tetiklemez():
    t = Tetikleyici(kararlilik_sn=0.2)
    assert len(kareler(t, "avuc", 1.0)) == 1
    kareler(t, "yumruk", 0.05, baslangic=1.0)  # tek bir yanlış kare
    t.guncelle("avuc", 0.4, 1.06)  # düşük güvenli kare
    assert kareler(t, "avuc", 1.0, baslangic=1.1) == []


def test_el_birakilip_tekrar_yapilinca_yeniden_tetiklenir():
    t = Tetikleyici(kararlilik_sn=0.1)
    assert len(kareler(t, "avuc", 0.5)) == 1
    kareler(t, None, 0.1, baslangic=0.5)
    assert len(kareler(t, "avuc", 0.5, baslangic=0.6)) == 1


def test_baska_hareketten_sonra_ayni_hareket_yeniden_tetiklenir():
    t = Tetikleyici(kararlilik_sn=0.1)
    olaylar = kareler(t, "isaret_sag", 0.5)
    olaylar += kareler(t, "yumruk", 0.5, baslangic=0.5)
    olaylar += kareler(t, "isaret_sag", 0.5, baslangic=1.0)
    assert [o.hareket for o in olaylar] == ["isaret_sag", "yumruk", "isaret_sag"]


def test_tekrarli_hareket_tutuldukca_tekrarlar():
    t = Tetikleyici(kararlilik_sn=0.1, tekrar_araligi=0.25)
    olaylar = kareler(t, "basparmak_yukari", 1.1)  # 0.1'de ilk, sonra her 0.25 sn
    assert all(o.tus == "volumeup" for o in olaylar)
    assert len(olaylar) == 4


def test_dusuk_guven_onayi_geciktirir():
    t = Tetikleyici(esik=0.85, kararlilik_sn=0.3)
    kareler(t, "avuc", 0.2)
    t.guncelle("avuc", 0.5, 0.2)  # güvensiz kare: sayaç baştan
    assert kareler(t, "avuc", 0.25, baslangic=0.21) == []
    assert len(kareler(t, "avuc", 0.2, baslangic=0.46)) == 1


def test_kilitliyken_tus_tetiklenmez_zafer_kilidi_acar():
    t = Tetikleyici(kararlilik_sn=0.1, baslangicta_kilitli=True)
    assert kareler(t, "avuc", 0.5) == []

    olaylar = kareler(t, "zafer", 0.5, baslangic=1)
    assert [o.tur for o in olaylar] == ["kilit"]
    assert t.kilitli is False

    assert [o.tus for o in kareler(t, "avuc", 0.5, baslangic=2)] == ["playpause"]

    kareler(t, "zafer", 0.5, baslangic=3)
    assert t.kilitli is True


def test_ilerleme_0_ile_1_arasinda():
    t = Tetikleyici(kararlilik_sn=0.4)
    assert t.ilerleme == 0
    t.guncelle("avuc", 0.95, 0.0)
    t.guncelle("avuc", 0.95, 0.2)
    assert t.ilerleme == pytest.approx(0.5)
    t.guncelle("avuc", 0.95, 1.0)
    assert t.ilerleme == 1.0
    t.guncelle(None, 0.0, 1.1)
    assert t.ilerleme == 0
