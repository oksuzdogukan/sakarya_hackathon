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
# kulak dokusunun kaynağı: "45" → kulak + çevresi yalnız aynı taraftaki 45° fotoğraftan,
# "90" → yalnız aynı taraftaki 90° fotoğraftan (yoksa / hizalanamadıysa 45°'ye düşer),
# "mix" → eski davranış (kulak 45°'lerden, çevresi en iyi görenden)
EAR_SOURCE = os.environ.get("EAR_SOURCE", "45")
# burun dokusu: "single" → burun tek kaynaktan (alt yüzü alttan fotoğraf varsa ondan, gerisi ön fotoğraftan);
# yan fotoğraflar burun deliklerini mesh'in farklı yerine düşürüp kopya delik izi bırakıyordu.
# "mix" → eski davranış (yan görüntüler burunda %95 kısılır ama yine kazanabilir)
NOSE_SOURCE = os.environ.get("NOSE_SOURCE", "single")
# burun deliği oyuğu: hiçbir fotoğraf deliğin içini görmüyor; doku orayı ten rengiyle dolduruyordu (alttan bakınca
# düz pembe yama). Oyuğun derinine doğru doku kişinin teninin koyu tonuna geçer. 0 → kapalı, 1 → tam
NOSTRIL_DARK = float(os.environ.get("NOSTRIL_DARK", "1.0"))
# burun altı şekli (nostril.py): fit'in bozduğu delikler / burun altı şablonun damla şeklindeki delikleriyle
# değiştirilir (kişinin burun tabanına afin oturtulur, profil çizgisi korunur). 0 → kapalı
NOSTRIL_SHAPE = os.environ.get("NOSTRIL_SHAPE", "1") == "1"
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

# video: yalnız dokuya ek kareler (video.py). VIDEO=0 → video tamamen yok sayılır (acil kapama)
VIDEO = os.environ.get("VIDEO", "1") == "1"
VIDEO_MAX_FRAMES = int(os.environ.get("VIDEO_MAX_FRAMES", "4"))
VIDEO_BUDGET_S = float(os.environ.get("VIDEO_BUDGET_S", "6"))     # video çözme süresi sınırı
VIDEO_TEX_GAIN = float(os.environ.get("VIDEO_TEX_GAIN", "0.5"))   # dokuda video karelerinin ağırlık çarpanı

# EXIF'siz fotoğraflarda odak tahmini (fit.estimate_focal). FOCAL_ESTIMATE=0 → varsayılan telefon odağı (acil kapama)
FOCAL_ESTIMATE = os.environ.get("FOCAL_ESTIMATE", "1") == "1"

# yüz ovali landmark'ları siluete kayar (fit.py, "kayan kontur")
CONTOUR = os.environ.get("CONTOUR", "1") == "1"

# saç hacmi (hair.py): kafa derisi fotoğraftaki baş siluetine kadar dışa itilir. Varsayılan AÇIK (HAIR=0 kapatır).
# Kullanıcı uygulamada model oluşturmadan önce açıp kapatabilir (/reconstruct `hair` alanı); alan yoksa bu değer.
HAIR = os.environ.get("HAIR", "1") == "1"
HAIR_MAX_M = float(os.environ.get("HAIR_MAX_M", "0.05"))          # dışa en fazla (m)
