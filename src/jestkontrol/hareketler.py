"""Tanınan el hareketleri ve her birine bağlı bilgisayar eylemi.

Bir hareket eklemek için ``HAREKETLER`` listesine yeni bir ``Hareket`` ekleyin,
veri toplayıp modeli yeniden eğitin. Sınıf sırası etiket dosyasından okunduğu için
listenin sırası eğitilmiş modelle uyumsuzluk yaratmaz.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hareket:
    kod: str
    """Veri dosyasında ve modelde kullanılan ASCII etiket."""

    ad: str
    """Ekranda gösterilen Türkçe ad."""

    tus: str | None
    """pyautogui tuş adı; ``None`` ise hareket bir eylem tetiklemez."""

    tekrarli: bool = False
    """``True`` ise hareket tutulduğu sürece eylem belirli aralıklarla tekrarlanır
    (ör. ses açma). ``False`` ise hareket başına yalnızca bir kez tetiklenir."""

    aciklama: str = ""


HAREKETLER: tuple[Hareket, ...] = (
    Hareket("avuc", "Açık avuç", "playpause", aciklama="Oynat / duraklat"),
    Hareket("yumruk", "Yumruk", "volumemute", aciklama="Sesi kapat / aç"),
    Hareket(
        "basparmak_yukari", "Başparmak yukarı", "volumeup", tekrarli=True, aciklama="Sesi artır"
    ),
    Hareket(
        "basparmak_asagi", "Başparmak aşağı", "volumedown", tekrarli=True, aciklama="Sesi azalt"
    ),
    Hareket("isaret_sag", "İşaret parmağı sağa", "right", aciklama="Sonraki slayt / ileri sar"),
    Hareket("isaret_sol", "İşaret parmağı sola", "left", aciklama="Önceki slayt / geri sar"),
    Hareket("zafer", "Zafer (V)", None, aciklama="Kontrolü kilitle / kilidi aç"),
)

KILIT_HAREKETI = "zafer"
"""Bu hareket eylemleri açıp kapatır; böylece el kameraya yanlışlıkla
girdiğinde istenmeyen tuşlara basılmaz."""

_SOZLUK = {h.kod: h for h in HAREKETLER}


def bul(kod: str) -> Hareket:
    """Kodu verilen hareketi döndürür; bilinmeyen kodda ``KeyError`` fırlatır."""
    return _SOZLUK[kod]


def kodlar() -> list[str]:
    return [h.kod for h in HAREKETLER]
