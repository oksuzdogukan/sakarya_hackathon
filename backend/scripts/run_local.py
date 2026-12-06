"""Klasördeki fotoğraflarla pipeline'ı sunucusuz çalıştırır.
Kullanım: python scripts/run_local.py data/ben   (front.*, right45.*, left45.*, ops. right90.*, left90.*, bottom.*, video.*)"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
from app import pipeline  # noqa: E402

d = Path(sys.argv[1])
imgs = {}
for p in sorted(d.iterdir()):
    if p.stem in ("front", "right45", "left45", "right90", "left90", "bottom") and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"):
        imgs[p.stem] = p.read_bytes()
vid = next(((p.read_bytes(), p.name) for p in sorted(d.iterdir())
            if p.stem == "video" and p.suffix.lower() in (".mp4", ".mov", ".m4v", ".webm")), None)
print("görüntüler:", list(imgs), "+ video" if vid else "")
pipeline.warmup()
res = pipeline.reconstruct(imgs, out_id=sys.argv[2] if len(sys.argv) > 2 else d.name, video=vid)
m = res["meta"]
print(json.dumps({k: m[k] for k in ("timings", "fit_error_px", "scale_factor", "warnings", "photo_warnings", "video_frames")}, indent=1, ensure_ascii=False))
print("GLB:", res["glb_url"])
