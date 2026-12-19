"""Konsol çıktısını Türkçe karakterlere hazırlar."""

from __future__ import annotations

import contextlib
import sys


def hazirla() -> None:
    """stdout/stderr'i UTF-8'e çevirir.

    Windows'ta çıktı bir dosyaya veya başka bir programa yönlendirildiğinde Python
    eski kod sayfasını (cp1252) kullanır; "ş, ğ, ı, →" yazdırmak ``UnicodeEncodeError``
    ile programı çökertir. Yazılamayan karakter olursa çökme yerine yerine "?" basılır.
    """
    for akis in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            akis.reconfigure(encoding="utf-8", errors="replace")
