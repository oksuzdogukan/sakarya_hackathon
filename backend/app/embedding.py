"""MediaPipe (478) → FLAME yüzey noktası eşlemesi. Varsayılan: embedding_own (MICA'sız).
Aşağıdaki MICA yolu yalnız karşılaştırma için (EMBEDDING=mica):

MICA'nın 105 noktalık barycentric eşlemesi (NC lisans) çekirdek olarak kullanılır; MediaPipe canonical
mesh bu 105 noktayla FLAME şablonuna benzerlik dönüşümü + TPS ile bükülür ve kalan noktalar FLAME
yüzeyindeki en yakın noktaya iz düşürülür. Sonuç cache/ altına yazılır (yüz verisi içermez).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config
from .flame import get_flame

import os

# "own": MICA'sız, tamamen bize ait eşleme. "mica": MICA çekirdeği (⚠️ NC, dağıtılamaz) — karar verilene kadar varsayılan.
EMBEDDING_KIND = os.environ.get("EMBEDDING", "own")
CACHE = config.CACHE_DIR / f"mp_flame_embedding_{EMBEDDING_KIND}_v2.npz"
BROWS = {46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336}
# kafa konturu / göz içi gibi güvenilmez noktaları dışla; iris (468+) ölçek için ayrı kullanılır
MAX_DIST_M = 0.006


@dataclass
class Embedding:
    mp_idx: np.ndarray      # (K,) MediaPipe landmark indeksleri
    face_idx: np.ndarray    # (K,) FLAME üçgen indeksi
    bary: np.ndarray        # (K,3)
    weight: np.ndarray      # (K,) 1.0 = MICA çekirdek, <1 genişletilmiş


def _read_obj_vertices(path):
    return np.array([[float(x) for x in l.split()[1:4]] for l in open(path) if l.startswith("v ")])


def _similarity(src, dst):
    """src→dst ölçekli Procrustes: dst ≈ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, md - s * R @ ms


def build_own_embedding() -> Embedding:
    from .embedding_own import build_own

    o = build_own(n_icp=int(os.environ.get("ICP_ITERS", "0")))
    feat = set(o["src_idx"].tolist())
    mp_idx, face_idx, bc, w = [], [], [], []
    for i in range(468):
        if o["dist"][i] > MAX_DIST_M:
            continue
        mp_idx.append(i); face_idx.append(o["pid"][i]); bc.append(o["bary"][i])
        w.append(0.3 if i in BROWS else (1.0 if i in feat else 0.5))
    emb = Embedding(np.array(mp_idx), np.array(face_idx), np.array(bc, dtype=np.float32),
                    np.array(w, dtype=np.float32))
    np.savez(CACHE, mp_idx=emb.mp_idx, face_idx=emb.face_idx, bary=emb.bary, weight=emb.weight, dist=o["dist"])
    return emb


def build() -> Embedding:
    if EMBEDDING_KIND == "own":
        return build_own_embedding()
    import open3d as o3d
    from scipy.interpolate import RBFInterpolator

    flame = get_flame()
    v = flame()[0].detach().cpu().numpy()
    f = flame.faces
    mica = np.load(config.MICA_EMBEDDING)
    core_mp = mica["landmark_indices"].astype(np.int64)
    core_face = mica["lmk_face_idx"].astype(np.int64)
    core_bary = mica["lmk_b_coords"].astype(np.float64)
    core_xyz = (v[f[core_face]] * core_bary[:, :, None]).sum(1)

    canon = _read_obj_vertices(config.MP_CANONICAL_OBJ)  # (468,3) cm
    s, R, t = _similarity(canon[core_mp], core_xyz)
    canon_al = (s * (R @ canon.T)).T + t
    disp = RBFInterpolator(canon_al[core_mp], core_xyz - canon_al[core_mp],
                           kernel="thin_plate_spline", smoothing=1e-6)(canon_al)
    warped = canon_al + disp

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(f.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    q = scene.compute_closest_points(o3d.core.Tensor(warped.astype(np.float32)))
    pid = q["primitive_ids"].numpy().astype(np.int64)
    uv = q["primitive_uvs"].numpy().astype(np.float64)
    pts = q["points"].numpy()
    dist = np.linalg.norm(pts - warped, axis=1)
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)

    core_set = set(core_mp.tolist())
    mp_idx, face_idx, bc = list(core_mp), list(core_face), list(core_bary)
    w = [0.3 if i in BROWS else 1.0 for i in core_mp]
    for i in range(468):
        if i in core_set or dist[i] > MAX_DIST_M:
            continue
        mp_idx.append(i); face_idx.append(pid[i]); bc.append(bary[i]); w.append(0.3 if i in BROWS else 0.5)
    emb = Embedding(np.array(mp_idx), np.array(face_idx), np.array(bc, dtype=np.float32),
                    np.array(w, dtype=np.float32))
    np.savez(CACHE, mp_idx=emb.mp_idx, face_idx=emb.face_idx, bary=emb.bary, weight=emb.weight,
             dist=dist)
    return emb


@lru_cache(maxsize=1)
def get_embedding() -> Embedding:
    if CACHE.exists():
        d = np.load(CACHE)
        return Embedding(d["mp_idx"], d["face_idx"], d["bary"], d["weight"])
    return build()
