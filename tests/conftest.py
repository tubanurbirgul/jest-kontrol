import numpy as np
import pytest

from jestkontrol.ozellikler import normalize_et


def sahte_el(rng: np.random.Generator, sinif: int, gurultu: float = 0.01) -> np.ndarray:
    """Her sınıf için farklı, tutarlı bir 'el şekli' üretir (21, 3)."""
    taban = np.random.default_rng(1000 + sinif).uniform(0.2, 0.8, size=(21, 3))
    taban[0] = (0.5, 0.8, 0.0)
    konum = rng.uniform(-0.15, 0.15, size=(1, 3))
    olcek = rng.uniform(0.6, 1.4)
    return (
        (taban - taban[0]) * olcek + taban[0] + konum + rng.normal(0, gurultu, size=(21, 3))
    ).astype(np.float32)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def sahte_veri(tmp_path, rng):
    """3 sınıflı, sınıf başına 60 örnekli CSV veri dosyası."""
    from jestkontrol import veri

    yol = tmp_path / "veri.csv"
    for sinif, etiket in enumerate(["avuc", "yumruk", "zafer"]):
        for _ in range(60):
            veri.ornek_ekle(yol, etiket, normalize_et(sahte_el(rng, sinif)))
    return yol
