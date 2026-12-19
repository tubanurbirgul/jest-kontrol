import numpy as np
import pytest

pytest.importorskip("cv2")
from PIL import Image

from jestkontrol.gif import GifKaydedici, kucult


def kare(deger: int) -> np.ndarray:
    return np.full((480, 640, 3), (deger * 7) % 255, dtype=np.uint8)


def kaydet(g: GifKaydedici, kamera_fps: float, saniye: float) -> None:
    for i in range(int(kamera_fps * saniye)):
        g.ekle(kare(i % 255), zaman=i / kamera_fps)


def test_kayit_baslamadan_kare_alinmaz(tmp_path):
    g = GifKaydedici(tmp_path / "d.gif")
    g.ekle(kare(10), zaman=0)
    assert g.kare_sayisi == 0
    assert g.kaydet() is None
    assert not (tmp_path / "d.gif").exists()


@pytest.mark.parametrize("kamera_fps", [30, 57, 60])
def test_kare_sayisi_kamera_hizindan_bagimsiz(tmp_path, kamera_fps):
    g = GifKaydedici(tmp_path / "d.gif", fps=8)
    g.baslat()
    kaydet(g, kamera_fps, 2.0)
    assert 15 <= g.kare_sayisi <= 17  # ~8 kare/sn × 2 sn


def test_kareler_kucultulur_ve_kaydedilir(tmp_path):
    g = GifKaydedici(tmp_path / "alt" / "d.gif", genislik=320, fps=5)
    g.baslat()
    kaydet(g, 30, 1.0)
    yol = g.kaydet()
    assert yol is not None
    with Image.open(yol) as gif:
        assert gif.size == (320, 240)
        assert gif.n_frames == 5
        assert gif.info["duration"] == 200
    assert g.kayitta is False
    assert g.kare_sayisi == 0


def test_azami_sure_dolunca_kayit_durur(tmp_path):
    g = GifKaydedici(tmp_path / "d.gif", fps=10, max_sure=0.5)
    g.baslat()
    kaydet(g, 30, 3.0)
    assert g.kare_sayisi == 5
    assert g.kayitta is False


def test_var_olan_gif_kuculur(tmp_path):
    # 25 FPS (40 ms), 640 px genişliğinde 2,4 saniyelik "büyük" bir GIF
    rng = np.random.default_rng(0)
    kareler = [
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)) for _ in range(60)
    ]
    kaynak = tmp_path / "buyuk.gif"
    kareler[0].save(kaynak, save_all=True, append_images=kareler[1:], duration=40, loop=0)

    eski, yeni = kucult(kaynak, tmp_path / "kucuk.gif", genislik=320, fps=8)
    assert yeni < eski / 5
    with Image.open(tmp_path / "kucuk.gif") as gif:
        assert gif.size == (320, 240)
        assert gif.n_frames == 15  # 125 ms hedef → her 4. kare (160 ms)
