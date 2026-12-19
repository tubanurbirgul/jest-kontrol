"""Eğitilmiş modeli yükleyip tek bir el için hareket tahmini yapar.

Gerçek zamanlı kullanımda varsayılan olarak TFLite modeli çalıştırılır. Ölçümlerde
tek kare için Keras modelini doğrudan çağırmak ~15 ms, ``tf.function`` ile derlemek
~2,5 ms, TFLite yorumlayıcısı ise ~0,01 ms sürdü (bkz. ``raporlar/metrikler.json``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .ozellikler import MODEL_GIRDI_SAYISI, OZELLIK_SAYISI, model_girdisi
from .yollar import ETIKET_YOLU, KERAS_MODEL_YOLU, TFLITE_MODEL_YOLU

Fonksiyon = Callable[[np.ndarray], np.ndarray]


def tflite_calistirici(model_baytlari: bytes) -> Fonksiyon:
    """TFLite modelini (bayt olarak) yükleyip ``(1, girdi) → (1, sınıf)`` fonksiyonu döndürür.

    Fonksiyonun ``girdi_boyutu`` niteliği modelin beklediği özellik sayısını verir.
    """
    try:
        # TensorFlow 2.20'den itibaren önerilen çalıştırıcı: LiteRT (eski adıyla TFLite)
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter

    yorumlayici = Interpreter(model_content=model_baytlari)
    yorumlayici.allocate_tensors()
    girdi_bilgisi = yorumlayici.get_input_details()[0]
    girdi = girdi_bilgisi["index"]
    cikti = yorumlayici.get_output_details()[0]["index"]

    def calistir(x: np.ndarray) -> np.ndarray:
        yorumlayici.set_tensor(girdi, np.asarray(x, dtype=np.float32))
        yorumlayici.invoke()
        return yorumlayici.get_tensor(cikti).copy()

    calistir.girdi_boyutu = int(girdi_bilgisi["shape"][-1])
    return calistir


def keras_calistirici(model) -> Fonksiyon:
    """Keras modelini ``tf.function`` ile derler (doğrudan çağrıdan ~6 kat hızlı)."""
    import tensorflow as tf

    boyut = int(model.input_shape[-1])
    derlenmis = tf.function(
        lambda x: model(x, training=False),
        input_signature=[tf.TensorSpec((1, boyut), tf.float32)],
    )

    def calistir(x: np.ndarray) -> np.ndarray:
        return derlenmis(np.asarray(x, dtype=np.float32)).numpy()

    calistir.girdi_boyutu = boyut
    return calistir


class Tahminci:
    """``tahmin_et`` olasılık vektörü, ``en_olasi`` (etiket, güven) döndürür.

    Kurucuya doğrudan bir fonksiyon verilebilir; testlerde sahte model kullanmak için.
    """

    def __init__(
        self,
        siniflar: list[str],
        fonksiyon: Fonksiyon,
        tur: str = "ozel",
        girdi_boyutu: int = MODEL_GIRDI_SAYISI,
    ) -> None:
        if girdi_boyutu not in (OZELLIK_SAYISI, MODEL_GIRDI_SAYISI):
            raise ValueError(f"Model {girdi_boyutu} özellik bekliyor; desteklenmiyor.")
        self.siniflar = list(siniflar)
        self.tur = tur
        self.girdi_boyutu = girdi_boyutu
        """83: koordinat + parmak açıları. 63: yalnızca koordinat (ilk sürümle eğitilmiş model)."""
        self._fonksiyon = fonksiyon

    @classmethod
    def yukle(
        cls,
        model_yolu: Path = KERAS_MODEL_YOLU,
        etiket_yolu: Path = ETIKET_YOLU,
        tflite_yolu: Path | None = TFLITE_MODEL_YOLU,
    ) -> Tahminci:
        """TFLite modeli varsa onu, yoksa Keras modelini yükler."""
        if tflite_yolu is not None and tflite_yolu.exists():
            fonksiyon, tur = tflite_calistirici(tflite_yolu.read_bytes()), "tflite"
        elif model_yolu.exists():
            import tensorflow as tf

            fonksiyon, tur = keras_calistirici(tf.keras.models.load_model(model_yolu)), "keras"
        else:
            raise FileNotFoundError(
                f"{model_yolu} bulunamadı. Önce 'python -m jestkontrol.egit' ile modeli eğitin."
            )
        siniflar = json.loads(etiket_yolu.read_text(encoding="utf-8"))
        boyut = fonksiyon.girdi_boyutu
        fonksiyon(np.zeros((1, boyut), dtype=np.float32))  # ısınma
        return cls(siniflar, fonksiyon, tur, boyut)

    def tahmin_et(self, ozellik: np.ndarray) -> np.ndarray:
        """63 normalize koordinatı alır; model gerektiriyorsa parmak açılarını ekler."""
        x = np.asarray(ozellik, dtype=np.float32).reshape(1, OZELLIK_SAYISI)
        if self.girdi_boyutu == MODEL_GIRDI_SAYISI:
            x = model_girdisi(x)
        return np.asarray(self._fonksiyon(x), dtype=np.float32).reshape(-1)

    def en_olasi(self, olasiliklar: np.ndarray) -> tuple[str, float]:
        i = int(np.argmax(olasiliklar))
        return self.siniflar[i], float(olasiliklar[i])
