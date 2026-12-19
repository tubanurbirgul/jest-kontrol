import numpy as np
import pytest

from jestkontrol.ozellikler import OZELLIK_SAYISI, cogalt, normalize_et

from .conftest import sahte_el


def test_cikti_63_boyutlu_ve_bilek_orijinde(rng):
    x = normalize_et(sahte_el(rng, 0))
    assert x.shape == (OZELLIK_SAYISI,)
    assert np.allclose(x[:3], 0)


def test_konumdan_bagimsiz(rng):
    el = sahte_el(rng, 1)
    kaydirilmis = el + np.array([0.2, -0.1, 0.05], dtype=np.float32)
    assert np.allclose(normalize_et(el), normalize_et(kaydirilmis), atol=1e-5)


def test_olcekten_bagimsiz(rng):
    el = sahte_el(rng, 2)
    buyuk = (el - el[0]) * 1.7 + el[0]
    assert np.allclose(normalize_et(el), normalize_et(buyuk), atol=1e-5)


def test_en_uzak_nokta_birim_mesafede(rng):
    noktalar = normalize_et(sahte_el(rng, 3)).reshape(21, 3)
    assert np.isclose(np.max(np.linalg.norm(noktalar[:, :2], axis=1)), 1.0)


def test_yon_korunur():
    """Sağa ve sola bakan aynı el şekli farklı vektör üretmeli (döndürme normalize edilmez)."""
    sag = np.zeros((21, 3), dtype=np.float32)
    sag[1:, 0] = np.linspace(0.01, 0.2, 20)
    sol = sag.copy()
    sol[:, 0] *= -1
    assert not np.allclose(normalize_et(sag), normalize_et(sol))


@pytest.mark.parametrize("sekil", [(20, 3), (21, 2), (63,)])
def test_yanlis_sekil_reddedilir(sekil):
    with pytest.raises(ValueError):
        normalize_et(np.ones(sekil))


def test_tum_noktalar_ayni_yerdeyse_reddedilir():
    with pytest.raises(ValueError):
        normalize_et(np.full((21, 3), 0.5))


def test_cogaltma_boyut_ve_orijinal_korunur(rng):
    x = np.stack([normalize_et(sahte_el(rng, i % 3)) for i in range(10)])
    cogul = cogalt(x, rng, kopya=3)
    assert cogul.shape == (40, OZELLIK_SAYISI)
    assert np.array_equal(cogul[:10], x)
    assert not np.allclose(cogul[10:20], x)


def test_egme_olmadan_cogaltma_kucuk_degisiklik_yapar(rng):
    x = np.stack([normalize_et(sahte_el(rng, 0)) for _ in range(50)])
    cogul = cogalt(x, rng, kopya=1, max_egim_derece=0)
    fark = np.abs(cogul[50:] - x).mean()
    assert 0 < fark < 0.15


def test_cogaltma_parmak_acilarini_korur(rng):
    """3B eğme koordinatları değiştirir ama el şeklini (eklem açılarını) değiştirmez."""
    from jestkontrol.ozellikler import aci_ve_uzakliklar

    x = np.stack([normalize_et(sahte_el(rng, i % 3)) for i in range(60)])
    cogul = cogalt(x, rng, kopya=1, gurultu=0.0, olcek_araligi=(1.0, 1.0))
    assert np.abs(cogul[60:] - x).mean() > 0.05
    assert np.allclose(
        aci_ve_uzakliklar(cogul[60:])[:, :15], aci_ve_uzakliklar(x)[:, :15], atol=1e-4
    )


def test_cogaltma_sonrasi_olcek_normalize(rng):
    x = np.stack([normalize_et(sahte_el(rng, 1)) for _ in range(20)])
    cogul = cogalt(x, rng, kopya=2, gurultu=0.0, olcek_araligi=(1.0, 1.0)).reshape(-1, 21, 3)
    assert np.allclose(np.max(np.linalg.norm(cogul[..., :2], axis=2), axis=1), 1.0, atol=1e-5)


# --- Parmak açıları -------------------------------------------------------------

from jestkontrol.ozellikler import (  # noqa: E402
    MODEL_GIRDI_SAYISI,
    TURETILMIS_SAYISI,
    aci_ve_uzakliklar,
    model_girdisi,
)


def el(bukuk: dict[str, float]) -> np.ndarray:
    """Basit bir el iskeleti: her parmak düz (0) ile tamamen bükük (1) arasında."""
    noktalar = np.zeros((21, 3), dtype=np.float32)
    kokler = {
        "bas": (-0.3, -0.2),
        "isaret": (-0.15, -0.5),
        "orta": (0, -0.55),
        "yuzuk": (0.15, -0.5),
        "serce": (0.3, -0.42),
    }
    for p, (ad, (kx, ky)) in enumerate(kokler.items()):
        noktalar[1 + 4 * p] = (kx, ky, 0)
        yon = np.array([kx * 0.6, -0.35, 0.0])
        aci = bukuk.get(ad, 0.0) * np.deg2rad(80)
        nokta, yon_simdi = noktalar[1 + 4 * p].copy(), yon / np.linalg.norm(yon)
        for j in range(1, 4):
            # her eklemde parmak x ekseni etrafında avuç içine (z-) doğru bükülür
            c, s = np.cos(aci), np.sin(aci)
            y, z = yon_simdi[1], yon_simdi[2]
            yon_simdi = np.array([yon_simdi[0], y * c - z * s, y * s + z * c])
            nokta = nokta + 0.12 * yon_simdi
            noktalar[1 + 4 * p + j] = nokta
    return noktalar


def dondur(noktalar: np.ndarray, eksen: str, derece: float) -> np.ndarray:
    a = np.deg2rad(derece)
    c, s = np.cos(a), np.sin(a)
    m = {
        "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }[eksen]
    return (noktalar @ np.array(m, dtype=np.float32).T).astype(np.float32)


def test_aci_ozellikleri_boyut_ve_aralik():
    x = normalize_et(el({}))
    t = aci_ve_uzakliklar(x)
    assert t.shape == (TURETILMIS_SAYISI,)
    assert np.all((t[:15] >= 0) & (t[:15] <= 1))
    assert model_girdisi(x).shape == (MODEL_GIRDI_SAYISI,)
    assert model_girdisi(np.stack([x, x])).shape == (2, MODEL_GIRDI_SAYISI)
    assert np.array_equal(model_girdisi(x)[:63], x)


def test_duz_parmak_bukuk_parmaktan_ayirt_edilir():
    duz = aci_ve_uzakliklar(normalize_et(el({})))
    yumruk = aci_ve_uzakliklar(
        normalize_et(el({p: 1.0 for p in ["bas", "isaret", "orta", "yuzuk", "serce"]}))
    )
    # İşaret parmağının orta eklemleri (indeks 4, 5): düzde ~1, yumrukta belirgin şekilde küçük
    assert duz[4] > 0.95 and duz[5] > 0.95
    assert yumruk[4] < 0.6 and yumruk[5] < 0.6


@pytest.mark.parametrize(("eksen", "derece"), [("z", 70), ("x", 45), ("y", 60)])
def test_acilar_donmeden_etkilenmez(eksen, derece):
    """Koordinatlar dönünce değişir; eklem açıları değişmez."""
    isaret = el({"bas": 1, "orta": 1, "yuzuk": 1, "serce": 1})
    donuk = dondur(isaret, eksen, derece)
    assert not np.allclose(normalize_et(isaret), normalize_et(donuk), atol=0.05)
    assert np.allclose(
        aci_ve_uzakliklar(normalize_et(isaret))[:15],
        aci_ve_uzakliklar(normalize_et(donuk))[:15],
        atol=1e-4,
    )
