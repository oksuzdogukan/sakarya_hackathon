"""Kaydedilmiş modeller: outputs/<id>/ klasörleri (model.glb + meta.json + thumb.jpg + saved.json).

saved.json kullanıcı tarafı bilgiyi tutar: {name, edits: {araç: değer}}. Yalnız bu bilgisayarda kalır.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import config

_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")


def model_dir(model_id: str) -> Path | None:
    if not _ID_RE.match(model_id):
        return None
    d = config.OUTPUTS_DIR / model_id
    return d if (d / "model.glb").exists() else None


def save_thumbnail(out_dir: Path, image_rgb: np.ndarray, lmk: np.ndarray | None, size: int = 320) -> None:
    """Ön fotoğraftan yüze kırpılmış kare küçük resim."""
    h, w = image_rgb.shape[:2]
    if lmk is not None:
        x0, y0 = lmk.min(0); x1, y1 = lmk.max(0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * 0.75
    else:
        cx, cy, half = w / 2, h / 2, min(w, h) / 2
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    c, d = int(min(w, cx + half)), int(min(h, cy + half))
    crop = image_rgb[b:d, a:c]
    if crop.size == 0:
        crop = image_rgb
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / "thumb.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _entry(d: Path) -> dict:
    meta = _read_json(d / "meta.json")
    saved = _read_json(d / "saved.json")
    created = meta.get("created_at") or datetime.fromtimestamp(
        (d / "model.glb").stat().st_mtime, timezone.utc).isoformat()
    return {
        "id": d.name,
        "name": saved.get("name") or "",
        "created_at": created,
        "glb_url": f"/outputs/{d.name}/model.glb",
        "thumb_url": f"/outputs/{d.name}/thumb.jpg" if (d / "thumb.jpg").exists() else None,
        "edits": saved.get("edits") or {},
        "warnings": meta.get("warnings") or [],
    }


def list_models() -> list[dict]:
    out = [_entry(d) for d in config.OUTPUTS_DIR.iterdir() if d.is_dir() and model_dir(d.name)]
    return sorted(out, key=lambda e: e["created_at"], reverse=True)


def get_model(model_id: str) -> dict | None:
    d = model_dir(model_id)
    if d is None:
        return None
    e = _entry(d)
    e["meta"] = _read_json(d / "meta.json")
    return e


def update_model(model_id: str, name: str | None, edits: dict | None) -> dict | None:
    d = model_dir(model_id)
    if d is None:
        return None
    saved = _read_json(d / "saved.json")
    if name is not None:
        saved["name"] = name.strip()[:80]
    if edits is not None:
        saved["edits"] = {str(k): float(v) for k, v in edits.items() if isinstance(v, (int, float))}
    (d / "saved.json").write_text(json.dumps(saved, ensure_ascii=False))
    return _entry(d)


def delete_model(model_id: str) -> bool:
    d = model_dir(model_id)
    if d is None:
        return False
    shutil.rmtree(d)
    return True
