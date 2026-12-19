"""Kare kare gelen tahminleri güvenilir eylemlere dönüştürür.

Model her karede bir tahmin üretir (kameraya göre saniyede 30-60). Bunları doğrudan
tuşa çevirmek titreşimli, tekrar eden ve yanlış tetiklemelere yol açar. Bu modül üç
katman uygular:

1. **Yumuşatma** (:class:`Yumusatici`): son ``pencere_sn`` saniyenin olasılıkları ortalanır.
2. **Kararlılık + eşik** (:class:`Tetikleyici`): hareket ancak ``kararlilik_sn`` saniye
   boyunca kesintisiz ve yeterli güvenle görülürse kabul edilir.
3. **Tekrar koruması:** tek seferlik bir hareket, el kadrajdan çıkana ya da başka bir
   hareket onaylanana kadar yeniden tetiklenmez; tekrarlı hareketler (ses) belirli
   aralıkla tekrarlanır.

Süreler kare sayısı yerine **saniye** cinsindendir. İlk sürümde "art arda 6 kare"
kullanılıyordu; bu 30 FPS kamerada 0,2 sn iken 60 FPS kamerada 0,1 sn'ye düşüyor ve bir
hareketten diğerine geçerken eldeki ara şekiller (ör. yumruktan işaret parmağına
geçerken) yanlış hareket olarak onaylanabiliyordu.

Zaman dışarıdan verilir; böylece mantık kamera olmadan birim testleriyle doğrulanır.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .hareketler import KILIT_HAREKETI, bul


class Yumusatici:
    """Son ``pencere_sn`` saniyedeki olasılık vektörlerinin ortalamasını alır."""

    def __init__(self, pencere_sn: float = 0.15) -> None:
        if pencere_sn <= 0:
            raise ValueError("pencere_sn pozitif olmalı")
        self.pencere_sn = pencere_sn
        self._kareler: deque[tuple[float, np.ndarray]] = deque()

    def ekle(self, olasiliklar: np.ndarray, zaman: float) -> np.ndarray:
        self._kareler.append((zaman, np.asarray(olasiliklar, dtype=np.float32)))
        while zaman - self._kareler[0][0] > self.pencere_sn:
            self._kareler.popleft()
        return np.mean([p for _, p in self._kareler], axis=0)

    def sifirla(self) -> None:
        self._kareler.clear()


@dataclass
class Olay:
    hareket: str
    tus: str | None
    tur: str
    """``"tus"``: tuşa basılmalı; ``"kilit"``: kontrol kilitlendi/açıldı."""


class Tetikleyici:
    def __init__(
        self,
        esik: float = 0.85,
        kararlilik_sn: float = 0.35,
        tekrar_araligi: float = 0.25,
        baslangicta_kilitli: bool = False,
    ) -> None:
        self.esik = esik
        self.kararlilik_sn = kararlilik_sn
        self.tekrar_araligi = tekrar_araligi
        self.kilitli = baslangicta_kilitli

        self._aday: str | None = None
        self._aday_baslangic = 0.0
        self._son_zaman = 0.0
        self._onaylanan: str | None = None
        """En son onaylanan hareket; el kadrajdan çıkınca sıfırlanır."""
        self._son_tekrar = 0.0

    def guncelle(self, hareket: str | None, guven: float, zaman: float) -> Olay | None:
        """Yeni karenin (yumuşatılmış) tahminini işler.

        ``hareket`` ``None`` ise karede el yok demektir. Bir eylem gerekiyorsa
        :class:`Olay` döndürür, aksi halde ``None``.
        """
        self._son_zaman = zaman
        if hareket is None:
            self._aday = None
            self._onaylanan = None  # el bırakıldı: aynı hareket yeniden yapılabilir
            return None
        if guven < self.esik:
            self._aday = None  # emin değiliz; ama tek bir kötü kare tekrar tetiklemesin
            return None

        if hareket != self._aday:
            self._aday, self._aday_baslangic = hareket, zaman
        if zaman - self._aday_baslangic < self.kararlilik_sn:
            return None

        tanim = bul(hareket)
        ilk_onay = hareket != self._onaylanan
        self._onaylanan = hareket

        if hareket == KILIT_HAREKETI:
            if not ilk_onay:
                return None
            self.kilitli = not self.kilitli
            return Olay(hareket, None, "kilit")

        if self.kilitli or tanim.tus is None:
            return None

        if ilk_onay:
            self._son_tekrar = zaman
            return Olay(hareket, tanim.tus, "tus")

        if tanim.tekrarli and zaman - self._son_tekrar >= self.tekrar_araligi:
            self._son_tekrar = zaman
            return Olay(hareket, tanim.tus, "tus")
        return None

    @property
    def ilerleme(self) -> float:
        """Aday hareketin onaylanmaya ne kadar yakın olduğu (0-1), arayüz için."""
        if self._aday is None:
            return 0.0
        return min((self._son_zaman - self._aday_baslangic) / self.kararlilik_sn, 1.0)
