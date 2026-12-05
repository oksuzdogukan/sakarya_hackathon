"""MICA'sız MediaPipe → FLAME eşlemesi (yalnız Apache-2.0 canonical mesh + CC-BY FLAME şablonu).

1. Anatomik özellik eşleşmeleri: göz kapağı konturları ve dudak dış konturu (yay uzunluğuyla), burun ucu,
   burun kökü, subnasale, çene ucu. FLAME tarafı şablonun önden raycast render'ından çıkarılır.
2. Benzerlik dönüşümü + TPS bükme.
3. Esnek ICP: özellikler sabit tutularak tüm yüzey FLAME yüzeyine birkaç turda oturtulur.
4. En yakın yüzey noktası → (üçgen, barycentric).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator

from . import config
from .flame import get_flame, get_masks

import os

ICP_MODE = os.environ.get("ICP_MODE", "plane")
USE_CHIN = os.environ.get("USE_CHIN", "1") == "1"

# MediaPipe kontur indeksleri (köşeden başlayıp sırayla)
MP_EYE_R = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]       # x<0
MP_EYE_L = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]    # x>0
MP_LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]


def _o3d_scene(v, f):
    import open3d as o3d
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(f.astype(np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(mesh)
    return sc


def _ortho_front(v, f, res=0.0002, box=None):
    """Önden ortografik raycast: piksel → (üçgen id, 3B nokta)."""
    import open3d as o3d
    x0, x1, y0, y1 = box
    xs = np.arange(x0, x1, res); ys = np.arange(y1, y0, -res)
    X, Y = np.meshgrid(xs, ys)
    rays = np.stack([X, Y, np.full_like(X, 0.3), np.zeros_like(X), np.zeros_like(X), -np.ones_like(X)], -1)
    r = _o3d_scene(v, f).cast_rays(o3d.core.Tensor(rays.reshape(-1, 6).astype(np.float32)))
    prim = r["primitive_ids"].numpy().astype(np.int64).reshape(X.shape)
    t = r["t_hit"].numpy().reshape(X.shape)
    prim[~np.isfinite(t)] = -1
    P = np.stack([X, Y, 0.3 - t], -1)
    return prim, P


def _contour_from_mask(mask, P, start_idx_fn):
    """İkili maskenin dış konturu → 3B noktalar, start_idx_fn ile seçilen köşeden başlayarak."""
    import cv2
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0]          # (N,2) x,y piksel
    pts = P[c[:, 1], c[:, 0]]
    s = start_idx_fn(pts)
    return np.roll(pts, -s, 0)


def _resample_closed(pts, n, reverse=False):
    """Kapalı eğriyi yay uzunluğuyla n noktaya örnekle (ilk nokta sabit)."""
    if reverse:
        pts = np.concatenate([pts[:1], pts[1:][::-1]])
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    out = []
    closed = np.vstack([pts, pts[:1]])
    for k in range(n):
        s = L * k / n
        i = np.searchsorted(cum, s, side="right") - 1
        a = (s - cum[i]) / max(seg[i], 1e-12)
        out.append(closed[i] * (1 - a) + closed[i + 1] * a)
    return np.array(out)


def _mp_curve_param(canon, idx):
    """MP kontur noktalarının kendi eğrileri üzerindeki yay uzunluğu oranları (0..1)."""
    pts = canon[idx]
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    return cum[:-1] / cum[-1]


def _sample_at(curve_pts, fracs):
    seg = np.linalg.norm(np.diff(np.vstack([curve_pts, curve_pts[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    closed = np.vstack([curve_pts, curve_pts[:1]])
    out = []
    for fr in fracs:
        s = fr * cum[-1]
        i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        a = (s - cum[i]) / max(seg[i], 1e-12)
        out.append(closed[i] * (1 - a) + closed[i + 1] * a)
    return np.array(out)


def flame_features(v, f):
    """FLAME şablonunda göz kapağı ve dudak konturları (3B, MP sırasıyla aynı yönde)."""
    m = get_masks()
    feats = {}
    face_ids = np.arange(len(f))
    eyeball_faces = {}
    for side in ("left", "right"):
        eb = set(m[f"{side}_eyeball"].tolist())
        eyeball_faces[side] = np.array([all(int(a) in eb for a in t) for t in f])
    lips = set(m["lips"].tolist())
    lip_faces = np.array([all(int(a) in lips for a in t) for t in f])

    for side, sgn in (("left", 1), ("right", -1)):
        feats[f"eye_{side}"] = _eye_contour(v, f, m, side, sgn, eyeball_faces[side])
    feats.update(_lip_curves(v, f, m))
    _ = face_ids
    return feats


def _eye_contour(v, f, m, side, sgn, eyeball_face_mask, res=0.0002):
    """Göz açıklığı: göz kapağı yüzeyinin morfolojik kapanışından 1.5 mm daha derindeki bölge (göz küresi +
    iç köşedeki çukur). Kontur noktaları kapak yüzeyine (kapanış derinliği) yerleştirilir; dış köşeden başlar."""
    import cv2
    c = v[m[f"{side}_eyeball"]].mean(0)
    prim, P = _ortho_front(v, f, res=res, box=(c[0] - 0.03, c[0] + 0.03, c[1] - 0.02, c[1] + 0.02))
    Z = np.where(prim >= 0, P[..., 2], np.nan)
    Z = np.where(np.isnan(Z), np.nanmin(Z), Z).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.008 / res) | 1,) * 2)
    Zc = cv2.morphologyEx(Z, cv2.MORPH_CLOSE, k)
    deep = ((Zc - Z) > 0.0015).astype(np.uint8)
    eb = ((prim >= 0) & eyeball_face_mask[np.clip(prim, 0, None)]).astype(np.uint8)
    region = cv2.morphologyEx(deep | eb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(region)
    cy, cx = np.argwhere(eb).mean(0).astype(int)
    region = (lab == lab[cy, cx]).astype(np.uint8)
    cs, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cont = max(cs, key=len)[:, 0]
    pts = P[cont[:, 1], cont[:, 0]].copy()
    pts[:, 2] = Zc[cont[:, 1], cont[:, 0]]
    start = int(np.argmax(pts[:, 0] * sgn))
    return np.roll(pts, -start, 0)


def alar_groove(v, f, res=0.0002):
    """Kanat–yanak birleşim oluğu (kişinin solu, x>0): satır başına en dik düşüşten sonra eğimin söndüğü
    ilk nokta. Döner (N,3), y azalan sırada; son nokta subalare (oluğun alt ucu)."""
    prim, P = _ortho_front(v, f, res=res, box=(0.004, 0.03, -0.03, -0.004))
    Z = np.where(prim >= 0, P[..., 2], np.nan)
    out = []
    for r in range(Z.shape[0]):
        z = Z[r]
        if np.isnan(z).any():
            continue
        g = np.gradient(z, res)                    # dz/dx (x>0 tarafında dışa doğru negatif)
        c = int(np.argmin(g))
        if g[c] > -2.0:                            # dik duvar yok → kanat bitti
            continue
        j = c
        while j < len(z) - 1 and g[j] < 0.25 * g[c]:
            j += 1
        step = z[max(c - int(0.002 / res), 0)] - z[j]
        if step > 0.0015:
            out.append(P[r, j].copy())
    out = np.array(out)
    # en uzun ardışık (y bakımından sürekli) parçayı al
    ys = out[:, 1]
    breaks = np.where(np.abs(np.diff(ys)) > 3 * res)[0]
    segs = np.split(np.arange(len(out)), breaks + 1)
    best = max(segs, key=len)
    return out[best]


def _lip_curves(v, f, m, res=0.0002):
    """Dudak çizgileri önden derinlik profilinden (x'in fonksiyonu olarak):
    seam: dudakların birleştiği oluk; upper/lower: kırmızı dudak sınırı (sırt + içe kıvrılma)."""
    L = v[m["lips"]]
    prim, P = _ortho_front(v, f, res=res, box=(L[:, 0].min(), L[:, 0].max(), L[:, 1].min() - 0.004, L[:, 1].max() + 0.004))
    Z = np.where(prim >= 0, P[..., 2], -np.inf)
    ys = P[:, 0, 1]
    cols = {"seam": [], "upper": [], "lower": []}
    xs_ok = []
    mid_seam_y = None
    for c in range(P.shape[1]):
        z = Z[:, c]
        if not np.isfinite(z).any():
            continue
        # oluk: orta bölgedeki yerel minimum (önceki sütunun oluğuna yakın ara)
        if mid_seam_y is None:
            rng = (ys < L[:, 1].max() - 0.008) & (ys > L[:, 1].min() + 0.008)
        else:
            rng = np.abs(ys - mid_seam_y) < 0.003
        if not rng.any():
            continue
        r_seam = np.where(rng)[0][np.argmin(np.where(rng, z, np.inf)[rng])]
        up = np.arange(max(r_seam - int(0.012 / res), 0), r_seam)       # satır küçük = y büyük (yukarı)
        lo = np.arange(r_seam + 1, min(r_seam + int(0.014 / res), len(ys)))
        if len(up) < 3 or len(lo) < 3:
            continue
        ru = up[np.argmax(z[up])]; rl = lo[np.argmax(z[lo])]
        depth = min(z[ru], z[rl]) - z[r_seam]
        xs_ok.append((c, r_seam, ru, rl, depth))
    # köşe: oluk derinliği 0.4 mm altına düştüğü yer (merkezden dışa doğru)
    xs_ok = np.array(xs_ok)
    xc = P[0, xs_ok[:, 0].astype(int), 0]
    keep = np.zeros(len(xs_ok), bool)
    center = np.argmin(np.abs(xc))
    for direction in (1, -1):
        i = center
        while 0 <= i < len(xs_ok) and xs_ok[i, 4] > 0.0004:
            keep[i] = True; i += direction
    xs_ok = xs_ok[keep]
    for c, rs, ru, rl, _ in xs_ok.astype(int):
        z = Z[:, c]
        # üst sınır: sırttan yukarı z 0.3 mm düşene kadar; alt sınır: sırttan aşağı 1.0 mm düşene kadar
        r = ru
        while r > 0 and z[r - 1] > z[ru] - 0.0003:
            r -= 1
        cols["upper"].append(P[r, c])
        r = rl
        while r < len(ys) - 1 and z[r + 1] > z[rl] - 0.0010:
            r += 1
        cols["lower"].append(P[r, c])
        cols["seam"].append(P[rs, c])
    out = {k: np.array(vv) for k, vv in cols.items()}
    # köşelere yaklaşırken üst/alt sınır oluğa kapanır (son 6 mm, kosinüs geçiş)
    sx = out["seam"][:, 0]
    xl, xr = sx.max(), sx.min()
    dist_to_corner = np.minimum(xl - sx, sx - xr)
    w = np.clip(dist_to_corner / 0.006, 0, 1)
    w = (0.5 - 0.5 * np.cos(np.pi * w))[:, None]
    for k in ("upper", "lower"):
        out[k] = out["seam"] + (out[k] - out["seam"]) * w
    return out


def _map_by_x(curve, canon, idx, corner_l_mp, corner_r_mp):
    """MP noktalarını, köşeler arası normalize x konumlarıyla x'e göre sıralı FLAME eğrisine eşle."""
    xm = canon[idx, 0]
    a, b = canon[corner_r_mp, 0], canon[corner_l_mp, 0]
    fr = (xm - a) / (b - a)
    xc = curve[:, 0]
    xf = xc.min() + fr * (xc.max() - xc.min())
    return np.stack([np.interp(xf, xc, curve[:, k]) for k in range(3)], 1)


MP_LIP_UP = [185, 40, 39, 37, 0, 267, 269, 270, 409]
MP_LIP_LO = [146, 91, 181, 84, 17, 314, 405, 321, 375]
MP_LIP_IN = [61, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 95, 88, 178, 87, 14, 317, 402, 318, 324]


def _orient_like(curve, ref_second_point):
    """Eğri yönünü MP sırasıyla eşleştir: 2. nokta ref'e yakın olan yön."""
    fwd = curve[len(curve) // 8]
    bwd = curve[-(len(curve) // 8)]
    if np.linalg.norm(bwd - ref_second_point) < np.linalg.norm(fwd - ref_second_point):
        curve = np.concatenate([curve[:1], curve[1:][::-1]])
    return curve


def build_own(n_icp: int = 4, debug: bool = False):
    import cv2  # noqa: F401
    from .embedding import _read_obj_vertices, _similarity
    from .topology import get_topology

    flame = get_flame()
    v = flame()[0].detach().cpu().numpy().astype(np.float64)
    f = flame.faces
    canon = _read_obj_vertices(config.MP_CANONICAL_OBJ)
    anchors = get_topology()["anchors"]
    m = get_masks()

    # ön hizalama: göz merkezleri, burun ucu, ağız ortası
    feats = flame_features(v, f)
    src0 = np.array([canon[MP_EYE_L].mean(0), canon[MP_EYE_R].mean(0), canon[4], canon[[13, 14]].mean(0), canon[152]])
    chin = _chin(v, m)
    dst0 = np.array([feats["eye_left"].mean(0), feats["eye_right"].mean(0), v[anchors["pronasale"]],
                     feats["seam"][np.argmin(np.abs(feats["seam"][:, 0]))], chin])
    s, R, t = _similarity(src0, dst0)
    C = (s * (R @ canon.T)).T + t

    # özellik eşleşmeleri
    src_idx, dst_pts = [], []
    for key, idx in (("eye_left", MP_EYE_L), ("eye_right", MP_EYE_R)):
        curve = _orient_like(feats[key], C[idx[1]])
        fr = _mp_curve_param(C, idx)
        src_idx += idx; dst_pts += list(_sample_at(curve, fr))
    for key, idx in (("upper", MP_LIP_UP), ("lower", MP_LIP_LO), ("seam", MP_LIP_IN)):
        cur = feats[key]
        cur = cur[np.argsort(cur[:, 0])]
        # köşeler (61/291) oluğun uçlarıdır; üst/alt eğri de aynı x aralığını kapsar
        src_idx += idx; dst_pts += list(_map_by_x(cur, canon, idx, 291, 61))
    point_feats = [(4, v[anchors["pronasale"]]), (168, v[anchors["nasion"]]), (2, v[anchors["subnasale"]])]
    if USE_CHIN:
        point_feats.append((152, chin))
    for mp_i, p in point_feats:
        src_idx.append(mp_i); dst_pts.append(p)
    # burun kanadı oluğu: 129/358 (oransal yükseklik), 98/327 (subalare)
    groove = alar_groove(v, f)
    tip, sn = v[anchors["pronasale"]], v[anchors["subnasale"]]
    for mp_i, sgn in ((358, 1), (129, -1)):
        fr = (canon[mp_i, 1] - canon[4, 1]) / (canon[2, 1] - canon[4, 1])
        yq = tip[1] + fr * (sn[1] - tip[1])
        g = groove[np.argmin(np.abs(groove[:, 1] - yq))].copy()
        g[0] *= sgn
        src_idx.append(mp_i); dst_pts.append(g)
    for mp_i, sgn in ((327, 1), (98, -1)):
        g = groove[-1].copy(); g[0] *= sgn
        src_idx.append(mp_i); dst_pts.append(g)
    src_idx = np.array(src_idx); dst_pts = np.array(dst_pts)

    sc = _o3d_scene(v, f)
    import open3d as o3d
    W = C.copy()
    feat_set = set(src_idx.tolist())
    others = np.array([i for i in range(len(canon)) if i not in feat_set])
    for it in range(n_icp + 1):
        if it == 0:
            ctrl_src, ctrl_dst, smooth = C[src_idx], dst_pts, 1e-6
        else:
            q = sc.compute_closest_points(o3d.core.Tensor(W[others].astype(np.float32)))
            cp = q["points"].numpy().astype(np.float64)
            d = np.linalg.norm(cp - W[others], axis=1)
            ok = d < 0.01
            if ICP_MODE == "plane":
                # yalnız yüzey normali yönünde düzelt: yüzey boyunca kayma (teğetsel sürüklenme) olmasın
                nrm = q["primitive_normals"].numpy().astype(np.float64)
                cp = W[others] + ((cp - W[others]) * nrm).sum(1, keepdims=True) * nrm
            ctrl_src = np.vstack([C[src_idx], C[others][ok]])
            ctrl_dst = np.vstack([dst_pts, cp[ok]])
            smooth = 1e-5
        disp = RBFInterpolator(ctrl_src, ctrl_dst - ctrl_src, kernel="thin_plate_spline",
                               smoothing=smooth)(C)
        W = C + disp
        W[src_idx] = dst_pts if it == 0 else W[src_idx]

    q = sc.compute_closest_points(o3d.core.Tensor(W.astype(np.float32)))
    pid = q["primitive_ids"].numpy().astype(np.int64)
    uv = q["primitive_uvs"].numpy().astype(np.float64)
    dist = np.linalg.norm(q["points"].numpy() - W, axis=1)
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    out = dict(W=W, pid=pid, bary=bary, dist=dist, src_idx=src_idx, dst_pts=dst_pts, feats=feats)
    return out


def _chin(v, m):
    """Çene ucu: yüz maskesinde orta hatta, dudakların altında en önde/aşağıdaki nokta."""
    face = m["face"]
    P = v[face]
    lip_y = v[m["lips"]][:, 1].min()
    sel = (np.abs(P[:, 0]) < 0.003) & (P[:, 1] < lip_y - 0.02)
    ids = np.where(sel)[0]
    # menton/pogonion arası: z - |y| ağırlıklı en uç
    score = P[ids, 2] * 0.5 - P[ids, 1]
    return P[ids[np.argmax(score)]]
