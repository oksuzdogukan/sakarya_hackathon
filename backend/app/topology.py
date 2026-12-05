"""FLAME topolojisine bağlı, kişiden bağımsız sabitler: burun anchor'ları, ayna eşlemesi, komşuluk."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import config
from .flame import get_flame, get_masks

CACHE = config.CACHE_DIR / "topology_v1.json"


def _template():
    return get_flame()().detach().cpu().numpy()[0]


def compute_mirror_map(v: np.ndarray) -> np.ndarray:
    mv = v * np.array([-1.0, 1.0, 1.0])
    _, idx = cKDTree(v).query(mv)
    return idx.astype(np.int64)


def compute_anchors(v: np.ndarray, nose: np.ndarray, mirror: np.ndarray) -> dict[str, int]:
    """Şablon geometrisinden burun anchor'ları (FLAME: +x kişinin solu, +y yukarı, +z ileri)."""
    m = get_masks()
    P = v[nose]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    mid = np.abs(x) < 0.0015
    eye_y = 0.5 * (v[m["left_eyeball"]][:, 1].mean() + v[m["right_eyeball"]][:, 1].mean())

    def pick(mask, score):
        ids = np.where(mask)[0]
        return int(nose[ids[np.argmax(score[ids])]])

    pronasale = pick(mid, z)
    tip = v[pronasale]
    # nasion: göz hizası civarında orta hattaki en geride kalan nokta
    nasion = pick(mid & (np.abs(y - eye_y) < 0.012), -z)
    # subnasale: uç altındaki orta hatta, columella'nın dudağa birleştiği en geri nokta
    below = mid & (y < tip[1] - 0.008)
    subnasale = pick(below, -z - 2.0 * np.abs(y - (tip[1] - 0.018)))
    sn = v[subnasale]
    # columella: uç ile subnasale arasının ortası, orta hatta
    cm = 0.5 * (tip + sn)
    columella = pick(mid & (y < tip[1]) & (y > sn[1]), -np.linalg.norm(P - cm, axis=1))
    # rhinion: nasion→uç sırtının ~%40'ı
    na = v[nasion]
    rh = na + 0.4 * (tip - na)
    ridge = mid & (y > tip[1]) & (y < na[1])
    rhinion = pick(ridge, -np.abs(y - rh[1]) * 3 + z)
    # alar: kanadın en yanal noktası (yanağı dışlamak için derinlik eşiği); sağ taraf ayna eşlemesinden
    low = (y < tip[1] + 0.004) & (y > sn[1] - 0.004) & (x > 0)
    alar_l = pick(low & (z > tip[2] - 0.022), x)
    # alar crease: kanadın yanağa birleştiği oluk (kanadın arkası)
    alar_crease_l = pick(low & (z > tip[2] - 0.026) & (z <= tip[2] - 0.022), x)
    alar_r = int(mirror[alar_l])
    alar_crease_r = int(mirror[alar_crease_l])
    return dict(nasion=nasion, rhinion=rhinion, pronasale=pronasale, subnasale=subnasale,
                columella=columella, alar_l=alar_l, alar_r=alar_r,
                alar_crease_l=alar_crease_l, alar_crease_r=alar_crease_r)


@lru_cache(maxsize=1)
def get_topology() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    v = _template()
    nose = get_masks()["nose"]
    mirror = compute_mirror_map(v)
    anchors = compute_anchors(v, nose, mirror)
    topo = {"anchors": anchors, "nose_vertex_ids": nose.tolist(), "mirror_map": mirror.tolist()}
    CACHE.write_text(json.dumps(topo))
    return topo


@lru_cache(maxsize=1)
def vertex_neighbors() -> list[np.ndarray]:
    f = get_flame().faces
    n = int(f.max()) + 1
    nb = [set() for _ in range(n)]
    for a, b, c in f:
        nb[a].update((b, c)); nb[b].update((a, c)); nb[c].update((a, b))
    return [np.array(sorted(s), dtype=np.int64) for s in nb]
