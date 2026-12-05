"""3. adım: profil siluetiyle burun inceltme (rasterizer'sız).

- Fotoğrafta kafanın dış sınırı: MediaPipe segmenter (256 px'lik model, kaba) → baş çevresinde GrabCut ile
  görüntü kenarlarına oturtulur.
- Mesh'in dış sınırı: Open3D raycast maskesinin kenarına düşen, kameraya yandan bakan vertex'ler; yalnız orta
  çizgi profili (alın altı, burun, dudak, çene) adaydır.
- Kayıp: mesh siluet vertex'i → en yakın fotoğraf sınır noktası ve burun penceresinde fotoğraf sınırı → en
  yakın mesh siluet vertex'i (iki yönlü 2D chamfer), eşik üstü (saç, sakal, gözlük) atılır.
- MediaPipe'ın yüz bulamadığı ±90° fotoğrafların kamerası: ön kameranın ±90° dönmüşü, uzaklık yüz cildi
  yüksekliğinden, konum burun ucundan; sonra siluetle rijit hizalama.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .flame import get_flame, get_masks
from .landmarks import SEG_BACKGROUND, SEG_FACE, SEG_HAIR, View
from .render import raycast
from .topology import get_topology

log = logging.getLogger(__name__)

PROFILE_MIN_YAW = 55.0     # bu açıdan fazla dönük (veya yüzü bulunamayan *90) görüntüler siluet görünümü
SEL_SIDE = 400             # siluet vertex seçimi için raycast çözünürlüğü


@dataclass
class SilTarget:
    view: View
    pts: np.ndarray        # (N,2) fotoğraf sınır noktaları (piksel)
    tree: cKDTree
    nose_dir: int          # burnun görüntüde baktığı yön: +1 sağ, -1 sol
    mask: np.ndarray       # (h,w) uint8 ön plan


def _largest_cc(m: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return m
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def refined_mask(view: View) -> np.ndarray:
    """Ön plan maskesi; baş bölgesinde GrabCut ile görüntü kenarına oturtulur."""
    seg = view.seg
    fg = (seg != SEG_BACKGROUND).astype(np.uint8)
    fg = _largest_cc(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    head = np.isin(seg, (SEG_HAIR, SEG_FACE)) & (fg > 0)
    ys, xs = np.nonzero(head)
    if len(ys) < 500:
        return fg
    h, w = fg.shape
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py, px = int(0.15 * (y1 - y0)), int(0.15 * (x1 - x0))
    y0, y1, x0, x1 = max(y0 - py, 0), min(y1 + py, h), max(x0 - px, 0), min(x1 + px, w)
    crop = view.image[y0:y1, x0:x1]
    f = fg[y0:y1, x0:x1]
    sc = min(1.0, 640 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    fs = cv2.resize(f, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = np.ones((7, 7), np.uint8)
    gc = np.where(fs > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[cv2.erode(fs, k, iterations=2) > 0] = cv2.GC_FGD
    gc[cv2.dilate(fs, k, iterations=2) == 0] = cv2.GC_BGD
    try:
        bgm, fgm = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc, None, bgm, fgm, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fg
    ref = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    ref = cv2.resize(ref, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
    out = fg.copy()
    out[y0:y1, x0:x1] = ref
    return _largest_cc(out)


def nose_direction(view: View) -> int | None:
    """Profilde burun hangi yöne bakıyor: yüz cildi ağırlık merkezi saçın önündedir."""
    seg = view.seg
    fy, fx = np.nonzero(seg == SEG_FACE)
    hy, hx = np.nonzero(seg == SEG_HAIR)
    if len(fx) < 300 or len(hx) < 300:
        return None
    d = fx.mean() - hx.mean()
    if abs(d) < 0.02 * view.hw[1]:
        return None
    return 1 if d > 0 else -1


def make_target(view: View) -> SilTarget | None:
    if view.seg is None:
        return None
    m = refined_mask(view)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float32)
    if len(c) < 50:
        return None
    # yön: önce landmark yaw'ı, sonra poz adı (right* → burun görüntüde sağa); saç/yüz tahmini yalnız son çare
    if view.yaw_deg is not None:
        nd = 1 if view.yaw_deg > 0 else -1
    elif view.name.startswith("right"):
        nd = 1
    elif view.name.startswith("left"):
        nd = -1
    else:
        nd = nose_direction(view) or 1
    return SilTarget(view, c, cKDTree(c), nd, m)


@lru_cache(maxsize=1)
def profile_candidates() -> np.ndarray:
    """Orta çizgi profili vertex'leri (şablonda): alın altı → burun → dudak → çene."""
    fl, m = get_flame(), get_masks()
    v0 = fl()[0].detach().cpu().numpy()
    eye_y = 0.5 * (v0[m["left_eyeball"]][:, 1].mean() + v0[m["right_eyeball"]][:, 1].mean())
    region = np.zeros(len(v0), bool)
    for k in ("face", "nose", "lips", "forehead"):
        region[m[k]] = True
    for k in ("left_eyeball", "right_eyeball"):
        region[m[k]] = False
    sel = region & (np.abs(v0[:, 0]) < 0.03) & (v0[:, 1] < eye_y + 0.035)
    return sel


def _vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def silhouette_vertices(verts: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, hw) -> np.ndarray:
    """Mesh'in bu kameradaki dış sınırına düşen orta çizgi profili vertex id'leri."""
    f = get_flame().faces
    h, w = hw
    vc = verts @ R.T + t
    sc = min(1.0, SEL_SIDE / max(h, w))
    depth, prim, _ = raycast(vc, f, K, h, w, scale=sc)
    m = (prim >= 0).astype(np.uint8)
    bnd = cv2.dilate(m - cv2.erode(m, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
    z = vc[:, 2]
    u = K[0, 0] * vc[:, 0] / z + K[0, 2]
    v = K[1, 1] * vc[:, 1] / z + K[1, 2]
    hs, ws = m.shape
    ui = np.clip(((u + 0.5) * sc - 0.5).round().astype(int), 0, ws - 1)
    vi = np.clip(((v + 0.5) * sc - 0.5).round().astype(int), 0, hs - 1)
    vn = _vertex_normals(vc, f)
    facing = -(vn * vc / np.linalg.norm(vc, axis=1, keepdims=True)).sum(1)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    sel = profile_candidates() & inside & (bnd[vi, ui] > 0) & (np.abs(facing) < 0.4)
    return np.nonzero(sel)[0]


def _Ry(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def head_attitude(R_front: np.ndarray, R_view: np.ndarray) -> tuple[float, np.ndarray]:
    """R_view = R_front @ Ry(yaw) @ E ayrıştırması: yaw (°) ve kalan eğim/yatma E."""
    rel = R_front.T @ R_view
    yaw = float(np.degrees(np.arctan2(rel[0, 2], rel[2, 2])))
    return yaw, _Ry(yaw).T @ rel


@lru_cache(maxsize=1)
def _profile_tri() -> np.ndarray:
    f = get_flame().faces
    return profile_candidates()[f].all(1)


def silhouette_points(verts: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, hw,
                      side: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Mesh'in bu kameradaki dış sınırı üzerindeki yüzey noktaları (yalnız orta çizgi profili):
    render maskesinin sınır piksellerinde ışının çarptığı üçgen + barycentric. Döner: face_idx, bary (N,3)."""
    f = get_flame().faces
    h, w = hw
    sc = min(1.0, side / max(h, w))
    _, prim, uv = raycast(verts @ R.T + t, f, K, h, w, scale=sc)
    m = (prim >= 0).astype(np.uint8)
    bnd = (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    ys, xs = np.nonzero(bnd)
    fi = prim[ys, xs]
    ok = _profile_tri()[fi]
    fi, b = fi[ok], uv[ys[ok], xs[ok]]
    bary = np.stack([1 - b[:, 0] - b[:, 1], b[:, 0], b[:, 1]], 1).astype(np.float32)
    return fi.astype(np.int64), bary


def init_profile_camera(tg: SilTarget, verts: np.ndarray, R_front: np.ndarray, t_front: np.ndarray,
                        K_front: np.ndarray, front_view: View, K: np.ndarray, E: np.ndarray | None = None):
    """Yüzü bulunamayan profil fotoğrafı için kamera başlangıcı. E: aynı taraftaki 45° görünümün
    eğim/yatması (kişi başını iki çekimde benzer tutar; dev setinde fark ≤ 3°)."""
    R = R_front @ _Ry(90.0 * tg.nose_dir) @ (np.eye(3) if E is None else E)
    # uzaklık: yüz cildi yüksekliği oranı (ön ↔ profil) ve odak uzaklıkları
    def face_h(view):
        ys = np.nonzero((view.seg == SEG_FACE).any(1))[0]
        return float(ys.max() - ys.min()) if len(ys) else None
    hf, hp = face_h(front_view), face_h(tg.view)
    z = float(t_front[2])
    if hf and hp and hp > 50:
        z = z * (hf / hp) * (K[0, 0] / K_front[0, 0])
    z = float(np.clip(z, 0.15, 3.0))
    # konum: mesh burun ucu ↔ fotoğrafta yüz bölgesindeki en öndeki sınır noktası
    tip = verts[get_topology()["anchors"]["pronasale"]]
    face_rows = np.nonzero((tg.view.seg == SEG_FACE).any(1))[0]
    pts = tg.pts
    if len(face_rows):
        r0, r1 = face_rows.min(), face_rows.min() + 0.8 * (face_rows.max() - face_rows.min())
        cand = pts[(pts[:, 1] >= r0) & (pts[:, 1] <= r1)]
        if len(cand):
            pts = cand
    p_img = pts[np.argmax(pts[:, 0] * tg.nose_dir)]
    tc = R @ tip
    t = np.array([(p_img[0] - K[0, 2]) * z / K[0, 0] - tc[0], (p_img[1] - K[1, 2]) * z / K[1, 1] - tc[1],
                  z - tc[2]])
    return R, t


def silhouette_debug(path, tg: SilTarget, verts, R, t, K, verts_before=None):
    """Fotoğraf sınırı (yeşil), mesh siluet vertex'leri (kırmızı; öncesi mavi), burun çevresine kırpılmış."""
    img = cv2.cvtColor(tg.view.image, cv2.COLOR_RGB2BGR).copy()
    cv2.polylines(img, [tg.pts.astype(np.int32)], True, (0, 255, 0), 2)
    tip = None
    for vv, col in ((verts_before, (255, 128, 0)), (verts, (0, 0, 255))):
        if vv is None:
            continue
        fi, bary = silhouette_points(vv, R, t, K, tg.view.hw)
        f = get_flame().faces
        pc = vv @ R.T + t
        P = (pc[f[fi]] * bary[:, :, None]).sum(1)
        uv = P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        for p in uv[::2]:
            cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1)
        pt = pc[get_topology()["anchors"]["pronasale"]]
        tip = pt[:2] / pt[2] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    if tip is not None:
        h, w = img.shape[:2]
        s = int(0.06 * max(h, w))
        x0, y0 = int(np.clip(tip[0] - 1.6 * s, 0, w - 1)), int(np.clip(tip[1] - 1.5 * s, 0, h - 1))
        x1, y1 = int(np.clip(tip[0] + 1.6 * s, 1, w)), int(np.clip(tip[1] + 1.5 * s, 1, h))
        if tg.nose_dir > 0:
            x0, x1 = int(np.clip(tip[0] - 2.4 * s, 0, w - 1)), int(np.clip(tip[0] + 0.8 * s, 1, w))
        else:
            x0, x1 = int(np.clip(tip[0] - 0.8 * s, 0, w - 1)), int(np.clip(tip[0] + 2.4 * s, 1, w))
        if x1 > x0 + 10 and y1 > y0 + 10:
            img = img[y0:y1, x0:x1]
    cv2.imwrite(str(path), img)
