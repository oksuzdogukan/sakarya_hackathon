"""Yollar, cihaz seçimi ve sabitler."""
from __future__ import annotations

import os
from pathlib import Path

import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent
ASSETS_DIR = Path(os.environ.get("ASSETS_DIR", REPO_DIR / "assets"))

FLAME_DIR = ASSETS_DIR / "flame"
FLAME_PKL = FLAME_DIR / "flame2023_Open.pkl"
FLAME_MASKS = FLAME_DIR / "FLAME_masks.pkl"
FLAME_UV = FLAME_DIR / "flame_uv.npz"

MEDIAPIPE_DIR = ASSETS_DIR / "mediapipe"
FACE_LANDMARKER_TASK = MEDIAPIPE_DIR / "face_landmarker.task"
MP_CANONICAL_OBJ = MEDIAPIPE_DIR / "canonical_face_model.obj"
SEGMENTER_TFLITE = MEDIAPIPE_DIR / "selfie_multiclass_256x256.tflite"
MICA_EMBEDDING = ASSETS_DIR / "mica" / "mediapipe_landmark_embedding.npz"

# Çalışma zamanı klasörleri (hepsi .gitignore'da — yüz verisi içerir)
CACHE_DIR = BACKEND_DIR / "cache"          # yüz içermeyen ön hesaplar (UV rasterı vb.)
OUTPUTS_DIR = BACKEND_DIR / "outputs"      # üretilen GLB / PNG
UPLOADS_DIR = BACKEND_DIR / "uploads"
DEBUG_DIR = BACKEND_DIR / "debug"
DEBUG = os.environ.get("NOSE_DEBUG", "1") == "1"

TEXTURE_SIZE = int(os.environ.get("TEXTURE_SIZE", "2048"))
IRIS_DIAMETER_M = 0.0117
N_SHAPE = 300
N_EXPR = 100


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()

for _d in (CACHE_DIR, OUTPUTS_DIR, UPLOADS_DIR, DEBUG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# yüz ovali landmark'ları siluete kayar (fit.py, "kayan kontur")
CONTOUR = os.environ.get("CONTOUR", "1") == "1"
