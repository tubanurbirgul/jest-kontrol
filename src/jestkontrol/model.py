"""TensorFlow/Keras sınıflandırma modeli.

Girdi görüntü değil; 63 normalize el koordinatı ve bunlardan türetilen 20 parmak
açısı/uzaklığından oluşan 83 boyutlu bir vektördür (bkz. ``ozellikler.model_girdisi``).
Bu sayede küçük bir çok katmanlı ağ (MLP) yeterli olur: CPU'da milisaniyenin altında çalışır ve
birkaç yüz örnekle yüksek doğruluğa ulaşır. Görüntüden doğrudan öğrenen bir CNN'e
göre çok daha az veri ister ve arka plana/ışığa duyarlı değildir; görüntü
işleme işini MediaPipe üstlenir.
"""

from __future__ import annotations

from .ozellikler import MODEL_GIRDI_SAYISI


def olustur(sinif_sayisi: int, ogrenme_orani: float = 1e-3, girdi_sayisi: int = MODEL_GIRDI_SAYISI):
    import tensorflow as tf

    girdi = tf.keras.Input(shape=(girdi_sayisi,), name="el_ozellikleri")
    x = tf.keras.layers.Dense(128, activation="relu")(girdi)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    cikti = tf.keras.layers.Dense(sinif_sayisi, activation="softmax", name="hareket")(x)

    model = tf.keras.Model(girdi, cikti, name="jest_siniflandirici")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(ogrenme_orani),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
