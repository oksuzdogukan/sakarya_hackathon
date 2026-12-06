"""Videodan doku için ek kareler.

Video FLAME fit'ine (şekle / burna) GİRMEZ. Buradan seçilen birkaç kare, fit bittikten sonra sabit mesh'e göre
yalnız kamera olarak hizalanır (fit.fit_cameras) ve dokuya düşük ağırlıkla eklenir: fotoğrafların zayıf
gördüğü ara açıları (±20–30°, ±60°) doldurur. Her adım süre sınırlı; hata olursa çağıran taraf videoyu atlar.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .landmarks import MAX_SIDE, View, detect, segment

log = logging.getLogger("video")

N_SAMPLES = 30          # videodan eşit aralıkla örneklenen en fazla kare
MIN_FACE_FRAC = 0.18    # yüz genişliği / kare genişliği
MAX_ABS_YAW = 70.0      # daha dönük karelerde MediaPipe noktaları güvenilmez
MAX_ABS_PITCH = 25.0
MAX_JAW_OPEN = 0.15     # konuşurken açık ağız dudak dokusunu bozmasın
# netlik (yüz kırpıntısında Laplacian varyansı) videonun kendi içinde göreli: düşük çözünürlüklü videoda kırpıntı
# büyütüldüğü için mutlak değer küçük kalır; asıl atılması gereken hareket bulanıklığı olan kareler
MIN_SHARPNESS = 5.0
REL_SHARPNESS = 0.6     # videonun ortanca netliğinin bu oranının altındaki kareler atılır
MIN_YAW_GAP = 12.0      # seçilen kare, fotoğraflardan ve diğer karelerden en az bu kadar farklı açıda
YAW_GAP_CAP = 30.0      # bundan büyük açı farkları eşit sayılır; aralarında keskinlik seçer
VIDEO_FOCAL_35 = 28.0   # telefon videosu: sabitleme kırpması nedeniyle fotoğraftan biraz dar

MSG_UNREADABLE = "Video okunamadı; yalnız fotoğraflar kullanıldı."
MSG_NO_FRAMES = "Videoda kullanılabilir kare bulunamadı; yalnız fotoğraflar kullanıldı."


def _focal(w: int, h: int) -> float:
    return VIDEO_FOCAL_35 * math.hypot(w, h) / math.hypot(36.0, 24.0)


def _read_frames(path: Path, deadline: float) -> list[np.ndarray] | None:
    """Eşit aralıklı kareler (RGB, en fazla MAX_SIDE). Açılamazsa None."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        try:   # iPhone videolarındaki döndürme bilgisi
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:  # noqa: BLE001
            pass
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, n // N_SAMPLES) if n > 0 else 5
        frames, i = [], 0
        # sıralı grab (yalnız seçilen karelerde retrieve): seek, anahtar kareden itibaren tekrar çözdüğü için yavaş
        while len(frames) < N_SAMPLES:
            if time.perf_counter() > deadline:
                log.warning("video: süre doldu, %d kare okundu (%d. karede)", len(frames), i)
                break
            if not cap.grab():
                break
            if i % step == 0:
                ok, fr = cap.retrieve()
                if ok and fr is not None and fr.ndim == 3:
                    h, w = fr.shape[:2]
                    s = min(1.0, MAX_SIDE / max(h, w))
                    if s < 1.0:
                        fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            i += 1
        log.info("video: %d kare (toplam ~%d, adım %d)", len(frames), n, step)
        return frames
    finally:
        cap.release()


def _sharpness(v: View) -> float:
    h, w = v.hw
    x0, y0 = np.maximum(v.lmk.min(0), 0).astype(int)
    x1, y1 = np.minimum(v.lmk.max(0), [w - 1, h - 1]).astype(int)
    crop = v.image[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (256, max(1, round(256 * g.shape[0] / max(g.shape[1], 1)))))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _usable(v: View) -> float | None:
    """Kare dokuya uygunsa netliği (göreli eşik extract_frames içinde), değilse None."""
    if v.lmk is None or v.n_faces != 1 or v.yaw_deg is None or v.pitch_deg is None:
        return None
    h, w = v.hw
    x0, y0 = v.lmk.min(0); x1, y1 = v.lmk.max(0)
    if x0 < 2 or y0 < 2 or x1 > w - 2 or y1 > h - 2 or (x1 - x0) / w < MIN_FACE_FRAC:
        return None
    if abs(v.yaw_deg) > MAX_ABS_YAW or abs(v.pitch_deg) > MAX_ABS_PITCH:
        return None
    if v.blend.get("jawOpen", 0.0) > MAX_JAW_OPEN:
        return None
    return _sharpness(v)


def _select(cands: list[tuple[View, float]], photo_yaws: list[float], k: int) -> list[View]:
    """Açıya göre açgözlü en uzak nokta: fotoğrafların ve önceki seçimlerin kapsamadığı açılar önce."""
    taken = list(photo_yaws)
    chosen: list[View] = []
    pool = list(cands)
    while pool and len(chosen) < k:
        def gap(c):
            return min((abs(c[0].yaw_deg - y) for y in taken), default=180.0)
        best = max(pool, key=lambda c: (min(gap(c), YAW_GAP_CAP), c[1]))
        if gap(best) < MIN_YAW_GAP:
            break
        chosen.append(best[0]); taken.append(best[0].yaw_deg)
        pool.remove(best)
    chosen.sort(key=lambda v: v.yaw_deg)
    for i, v in enumerate(chosen, 1):
        v.name = f"video{i}"
    return chosen


def extract_frames(data: bytes, filename: str | None, photo_yaws: list[float]) -> tuple[list[View], list[str]]:
    """Döner: (seçilen kareler — landmark + segmentasyon hazır, kullanıcı uyarıları)."""
    t0 = time.perf_counter()
    suffix = Path(filename or "").suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"):
        suffix = ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix, dir=config.UPLOADS_DIR)   # uploads/ .gitignore'da
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        frames = _read_frames(Path(tmp), t0 + config.VIDEO_BUDGET_S)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    if frames is None:
        return [], [MSG_UNREADABLE]
    if not frames:
        return [], [MSG_NO_FRAMES]

    cands: list[tuple[View, float]] = []
    for i, img in enumerate(frames):
        h, w = img.shape[:2]
        v = detect(View(f"vf{i}", img, _focal(w, h)))
        s = _usable(v)
        if s is not None:
            cands.append((v, s))
    if cands:
        floor = max(MIN_SHARPNESS, REL_SHARPNESS * float(np.median([c[1] for c in cands])))
        cands = [c for c in cands if c[1] >= floor]
    chosen = _select(cands, photo_yaws, config.VIDEO_MAX_FRAMES)
    for v in chosen:
        segment(v)
    log.info("video: %d kare okundu, %d uygun, seçilen yaw %s (%.2fs)", len(frames), len(cands),
             [round(v.yaw_deg, 1) for v in chosen], time.perf_counter() - t0)
    if not chosen:
        return [], [MSG_NO_FRAMES]
    return chosen, []
