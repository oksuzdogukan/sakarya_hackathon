"""Uçtan uca: fotoğraflar → landmark → FLAME fit → metrik ölçek → doku → GLB + meta."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from . import config
from .export import seam_duplicates, write_glb
from .fit import fit, metric_scale
from .flame import get_flame, get_masks
from .landmarks import POSE_YAW, View, detect, load_image, quality_check, segment
from .render import shade
from .texture import build_texture
from .topology import get_topology

log = logging.getLogger("pipeline")
_lock = threading.Lock()   # GPU tek iş: istekleri sıraya koy


class Timer:
    def __init__(self):
        self.t: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def __call__(self, name):
        s = time.perf_counter()
        yield
        self.t[name] = round(time.perf_counter() - s, 3)
        log.info("%-10s %.2fs", name, self.t[name])

    def total(self):
        self.t["total"] = round(time.perf_counter() - self._t0, 3)
        return self.t


def check_photo(data: bytes, pose: str) -> dict:
    v = detect(load_image(data, pose))
    segment(v)   # alın / saç kontrolü; yüz noktası bulunamayan profilde kafa siluetinin varlığı
    warns = quality_check(v, pose)
    return {"ok": len(warns) == 0, "warnings": warns,
            "yaw_deg": None if v.yaw_deg is None else round(float(v.yaw_deg), 1)}


def _debug_views(dbg: Path, views: list[View], verts, Rs, ts, Ks):
    from .embedding import get_embedding
    from .fit import project_landmarks

    emb = get_embedding()
    f = get_flame().faces
    for v, R, t, K in zip(views, Rs, ts, Ks):
        img = cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR).copy()
        h, w = v.hw
        sc = min(1.0, 900 / max(h, w))
        ren, depth, _, _ = shade(verts @ R.T + t, f, K, h, w, scale=sc)
        small = cv2.resize(img, (ren.shape[1], ren.shape[0]))
        hit = np.isfinite(depth)
        over = small.copy()
        over[hit] = (0.5 * small[hit] + 0.5 * cv2.cvtColor(ren, cv2.COLOR_RGB2BGR)[hit]).astype(np.uint8)
        uv, act = project_landmarks(verts, R, t, K)   # fit'in kullandığı (kayan kontur dahil)
        lm = small.copy()
        for (a, b), (c, d), ac in zip(v.lmk[emb.mp_idx] * sc, uv * sc, act):
            cv2.circle(lm, (int(a), int(b)), 2, (0, 255, 0), -1)
            cv2.circle(lm, (int(c), int(d)), 2, (255, 0, 255) if ac else (0, 0, 255), -1)
        cv2.imwrite(str(dbg / f"{v.name}_overlay.jpg"), np.hstack([lm, over]))


def reconstruct(images: dict[str, bytes], out_id: str | None = None) -> dict:
    """images: poz adı → dosya baytları ('front' zorunlu)."""
    with _lock:
        return _reconstruct(images, out_id)


def _reconstruct(images: dict[str, bytes], out_id: str | None) -> dict:
    T = Timer()
    out_id = out_id or uuid.uuid4().hex[:12]
    out_dir = config.OUTPUTS_DIR / out_id
    out_dir.mkdir(parents=True, exist_ok=True)
    dbg = config.DEBUG_DIR / out_id
    if config.DEBUG:
        dbg.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    with T("load"):
        order = [k for k in ("front", "right45", "left45", "right90", "left90", "bottom") if k in images]
        order += [k for k in images if k not in order]
        views = [load_image(images[k], k) for k in order]
    with T("landmarks"):
        for v in views:
            detect(v)
            segment(v)
            v.warnings = quality_check(v, v.name if v.name in POSE_YAW or v.name == "bottom" else None)
    if views[0].lmk is None:
        raise ValueError("Ön fotoğrafta yüz bulunamadı. Yüzünüzün tamamen göründüğü bir fotoğraf çekin.")
    used = [v for v in views if v.lmk is not None]
    for v in views:
        if v.lmk is None and not v.name.endswith("90"):
            warnings.append(f"'{v.name}' fotoğrafında yüz bulunamadı; bu fotoğraf kullanılmadı.")

    from .silhouette import PROFILE_MIN_YAW, silhouette_debug
    # Not: ±90° fotoğrafında yüz bulunursa landmark'ları fit'e GİRER (burun şekli için belirleyici; dışarıda
    # bırakmak dev setinde burnu belirgin şekilde bozdu).
    # siluet görünümleri: çok dönük (ör. ±60–90°) ya da yüzü bulunamayan profil fotoğrafları
    sil_views = [v for v in views if v.seg is not None and (
        (v.lmk is not None and v.yaw_deg is not None and abs(v.yaw_deg) >= PROFILE_MIN_YAW)
        or (v.lmk is None and v.name.endswith("90")))]
    with T("fit"):
        r = fit(used, sil_views=sil_views)
    # profil (±90°) burun hattı için kullanılamadıysa sessiz kalma: burun bu durumda ortalamaya yakın kalır
    for v in views:
        if v.name.endswith("90"):
            e = r.sil_err.get(v.name)
            if e is None or e[1] is None:
                log.warning("siluet: %s burun hattı için kullanılamadı (hata %s)", v.name, e)
                warnings.append(f"'{v.name}' profil fotoğrafından burun hattı çıkarılamadı. Sade bir arka planın "
                                "önünde, tam yandan ve saçlar yüzü kapatmayacak şekilde tekrar çekin.")
    with T("scale"):
        s, w = metric_scale(used, r.verts)
        if w:
            warnings.append(w)
    tex_views = used + [e[0] for e in r.extra_views]
    with T("texture"):
        tex = build_texture([v.image for v in tex_views], r.R + [e[1] for e in r.extra_views],
                            r.t + [e[2] for e in r.extra_views], r.K + [e[3] for e in r.extra_views], r.verts,
                            segs=[v.seg for v in tex_views], nose_pref=[v.name in ("front", "bottom") for v in tex_views],
                            no_ear=[v.name.endswith("90") for v in tex_views],
                            names=[v.name for v in tex_views],
                            debug_prefix=str(dbg / "tex") if config.DEBUG else None)
        cv2.imwrite(str(out_dir / "texture.png"), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
    with T("export"):
        verts_m = r.verts * s
        write_glb(out_dir / "model.glb", verts_m, tex)
        np.save(out_dir / "verts.npy", verts_m.astype(np.float32))
    if config.DEBUG:
        with T("debug"):
            _debug_views(dbg, used, r.verts, r.R, r.t, r.K)
            for tg, R, t, K, vb, (Rb, tb) in r.sil_targets:
                silhouette_debug(dbg / f"{tg.view.name}_silhouette_before.jpg", tg, vb, Rb, tb, K)
                silhouette_debug(dbg / f"{tg.view.name}_silhouette_after.jpg", tg, r.verts, R, t, K)
            cv2.imwrite(str(dbg / "texture.jpg"), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))

    topo = get_topology()
    meta = {
        "units": "m",
        "vertex_count": int(r.verts.shape[0]),
        "anchors": topo["anchors"],
        "nose_vertex_ids": topo["nose_vertex_ids"],
        "mirror_map": topo["mirror_map"],
        "seam_duplicates": seam_duplicates(),
        "scale_factor": round(s, 4),
        "fit_error_px": {v.name: round(e, 2) for v, e in zip(used, r.lmk_err_px)},
        "silhouette_error_pct": {k: list(e) for k, e in r.sil_err.items()},
        "photo_warnings": {v.name: v.warnings for v in views if v.warnings},
        "warnings": warnings,
        "timings": T.total(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    log.info("reconstruct %s bitti: %.2fs, hata px %s", out_id, meta["timings"]["total"], meta["fit_error_px"])
    return {"id": out_id, "glb_url": f"/outputs/{out_id}/model.glb",
            "texture_url": f"/outputs/{out_id}/texture.png", "meta": meta}


def warmup():
    """Sunucu açılışında: modeller, cache'ler, CUDA çekirdekleri. Sentetik (yüzsüz) bir çalıştırma."""
    t = time.perf_counter()
    from .embedding import get_embedding
    from .export import glb_layout
    from .landmarks import get_landmarker
    from .render import look_at_cam
    from .texture import uv_raster

    get_flame(); get_masks(); get_embedding(); get_topology(); glb_layout(); uv_raster(config.TEXTURE_SIZE)
    get_landmarker()
    from .landmarks import get_segmenter
    get_segmenter()
    # sahte landmark'larla fit + doku (CUDA ısınması)
    fl = get_flame(); emb = get_embedding()
    v0 = fl()[0].detach().cpu().numpy()
    P = (v0[fl.faces[emb.face_idx]] * emb.bary[:, :, None]).sum(1)
    H, W = 800, 600
    fpx = 26 * np.hypot(W, H) / np.hypot(36, 24)
    K = np.array([[fpx, 0, W / 2], [0, fpx, H / 2], [0, 0, 1]])
    views = []
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45)):
        R, tt = look_at_cam(yaw, 0.45)
        uv = (P @ R.T + tt) @ K.T
        lm = np.zeros((478, 2), np.float32); lm[emb.mp_idx] = uv[:, :2] / uv[:, 2:]
        vv = View(name, np.full((H, W, 3), 128, np.uint8), fpx); vv.lmk = lm; vv.yaw_deg = yaw
        views.append(vv)
    r = fit(views, iters_rigid=5, iters_shape=10, iters_nose=5)
    build_texture([v.image for v in views], r.R, r.t, r.K, r.verts)
    wv = View("warm", np.full((480, 640, 3), 128, np.uint8), 500.0)
    detect(wv); segment(wv)
    log.info("ısınma bitti: %.1fs (cihaz: %s)", time.perf_counter() - t, config.DEVICE)
