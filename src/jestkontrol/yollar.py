"""Proje genelinde kullanılan dosya yolları (proje köküne göre)."""

from __future__ import annotations

from pathlib import Path

KOK = Path(__file__).resolve().parents[2]

VERI_YOLU = KOK / "data" / "veri.csv"
MODEL_KLASORU = KOK / "models"
KERAS_MODEL_YOLU = MODEL_KLASORU / "jest_model.keras"
TFLITE_MODEL_YOLU = MODEL_KLASORU / "jest_model.tflite"
ETIKET_YOLU = MODEL_KLASORU / "etiketler.json"
EL_MODELI_YOLU = MODEL_KLASORU / "hand_landmarker.task"
RAPOR_KLASORU = KOK / "raporlar"

EL_MODELI_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
