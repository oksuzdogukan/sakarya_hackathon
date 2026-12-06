"""Burun delikleri: burun altının şekli ve delik içi doku ağırlıkları (FLAME topolojisine bağlı, kişiden bağımsız).

Sorun: hiçbir fotoğraf burun deliğinin içini ve burun altını iyi görmüyor. Fit burun altını yalnız yatık açıdan
görülen gürültülü landmark'larla şekillendiriyor (delikler kenarlara itilmiş ince yarıklar, kolumella aşırı geniş);
doku da orayı ten rengiyle dolduruyordu (alttan bakınca düz pembe yama).

1) Şekil: burun altı (delik oyukları, iç duvarlar, delik çevresi) FLAME şablonunun temiz damla şeklindeki
   delikleriyle değiştirilir. Şablon, kişinin fit edilmiş burun tabanına afin dönüşümle oturtulur (dönüşüm geçiş
   halkasının dışındaki bant vertex'lerinden en küçük kareler); halka halka yumuşak geçiş, orta hat (kolumella
   profili) korunur. Burun sırtı, uç, dış kanatlar ve profil çizgisi kişinin kendi fit'inden kalır.
2) Doku ağırlıkları: oyuğun içi (zarf derinliği × ambient occlusion) ve derinlik geçişi.
"""
from __future__ import annotations

import logging
from collections import deque
from functools import lru_cache

import numpy as np

from .flame import get_flame, get_masks

log = logging.getLogger(__name__)

CORE_DEPTH = 0.0015      # oyuk çekirdeği: burun zarfının bu kadar (m) içinde, burun ucunun altında
AO_RADIUS = 0.006        # AO yalnız çekirdeğe bu mesafedeki (m) vertex'lerde
INSIDE_OCC = (0.25, 0.45)    # örtülme bu aralıkta → oyuğun içi (doku koyulaşmaya başlar)
INSIDE_DEPTH = (0.0002, 0.0012)  # ... ve zarfın bu kadar (m) içinde: delik çevresindeki tene hale taşmasın
DEEP_OCC = (0.45, 0.85)      # oyuğun içinde kenardan (kırmızımsı ten) dibe (koyu) geçiş
# şekil aktarımı: oyuk çekirdeğinden halka (kenar) mesafesine göre şablon ağırlığı; bant afin dönüşümü belirler
BLEND_BY_RING = {0: 1.0, 1: 1.0, 2: 0.8, 3: 0.45, 4: 0.15}
BAND_RINGS = (4, 7)
MIDLINE = (0.0008, 0.002)    # orta hattan bu uzaklıkta (m) şablon ağırlığı 0 → 1 (kolumella profili korunur)
AFFINE_SV = (0.6, 1.7)       # afin dönüşümün tekil değerleri bu aralık dışındaysa (bozuk fit) şekil aktarılmaz
AFFINE_MAX_RES = 0.004       # bant noktalarında ortalama kalıntı (m) bundan büyükse aktarılmaz


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=1)
def _template():
    v = get_flame()().detach().cpu().numpy()[0].astype(np.float64)
    return v, get_flame().faces


@lru_cache(maxsize=1)
def cavity_maps() -> tuple[np.ndarray, np.ndarray]:
    """Vertex başına (inside, deep), 0..1, şablondan bir kez.
    inside: oyuğun içi (doku buradan itibaren delik rengine geçer), deep: oyuğun içinde kenardan dibe geçiş."""
    import open3d as o3d
    from scipy.spatial import ConvexHull, cKDTree

    from .texture import vertex_normals
    from .topology import get_topology

    v, f = _template()
    n = len(v)
    inside, deep = np.zeros(n, np.float32), np.zeros(n, np.float32)
    nose = get_masks()["nose"]
    P = v[nose]
    eq = ConvexHull(P).equations                     # n·x + d <= 0 zarfın içi
    depth = np.zeros(n)
    depth[nose] = np.min(-(P @ eq[:, :3].T + eq[:, 3]), axis=1)
    tip_y = v[get_topology()["anchors"]["pronasale"], 1]
    core = nose[(depth[nose] > CORE_DEPTH) & (P[:, 1] < tip_y + 0.002)]
    if len(core) < 4:
        log.warning("burun deliği oyuğu bulunamadı (%d vertex)", len(core))
        return inside, deep
    ids = np.where(cKDTree(v[core]).query(v)[0] < AO_RADIUS)[0]

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(f.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    rng = np.random.default_rng(0)
    n_rays = 128
    u1, u2 = rng.random(n_rays), rng.random(n_rays)
    r, phi = np.sqrt(u1), 2 * np.pi * u2
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u1)], 1)   # kosinüs ağırlıklı yarım küre
    vn = vertex_normals(v, f)[ids]
    helper = np.where(np.abs(vn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    t1 = np.cross(vn, helper); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(vn, t1)
    dirs = (local[None, :, :1] * t1[:, None] + local[None, :, 1:2] * t2[:, None]
            + local[None, :, 2:] * vn[:, None])                               # (V,R,3)
    org = np.repeat((v[ids] + vn * 2e-4)[:, None], n_rays, 1)
    rays = np.concatenate([org, dirs], -1).reshape(-1, 6).astype(np.float32)
    occ = (scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(len(ids), n_rays) < 0.012).mean(1)
    inside[ids] = _smooth(occ, *INSIDE_OCC) * _smooth(depth[ids], *INSIDE_DEPTH)
    deep[ids] = _smooth(occ, *DEEP_OCC)
    log.info("burun deliği oyuğu: %d vertex iç, %d vertex dip", int((inside > 0.01).sum()), int((deep > 0.5).sum()))
    return inside, deep


@lru_cache(maxsize=1)
def _regions():
    """(şablon ağırlığı (n,), bant vertex id'leri): oyuk çekirdeğinden halka mesafesi."""
    from .topology import get_topology, vertex_neighbors

    v, _ = _template()
    inside, _ = cavity_maps()
    core = np.where(inside > 0.05)[0]
    ring = np.full(len(v), 99, np.int64)
    ring[core] = 0
    q = deque(core.tolist())
    nb = vertex_neighbors()
    while q:
        i = q.popleft()
        if ring[i] >= BAND_RINGS[1]:
            continue
        for j in nb[i]:
            if ring[j] > ring[i] + 1:
                ring[j] = ring[i] + 1
                q.append(j)
    wb = np.array([BLEND_BY_RING.get(int(r), 0.0) for r in ring])
    x0 = v[get_topology()["anchors"]["pronasale"], 0]
    wb *= _smooth(np.abs(v[:, 0] - x0), *MIDLINE)
    band = np.where((ring >= BAND_RINGS[0]) & (ring <= BAND_RINGS[1]))[0]
    return wb, band


def apply_template_shape(verts: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Burun altını şablon şekliyle değiştirir. Döner: (yeni vertex'ler, atlandıysa nedeni)."""
    v_t, _ = _template()
    wb, band = _regions()
    if len(band) < 20 or not (wb > 0).any():
        return verts, "bölge bulunamadı"
    X = np.hstack([v_t[band], np.ones((len(band), 1))])
    M, *_ = np.linalg.lstsq(X, verts[band], rcond=None)
    sv = np.linalg.svd(M[:3], compute_uv=False)
    res = float(np.linalg.norm(X @ M - verts[band], axis=1).mean())
    if not (np.isfinite(M).all() and AFFINE_SV[0] <= sv.min() and sv.max() <= AFFINE_SV[1] and res <= AFFINE_MAX_RES):
        return verts, f"afin uygun değil (tekil değerler {np.round(sv, 2).tolist()}, kalıntı {res * 1000:.1f} mm)"
    target = np.hstack([v_t, np.ones((len(v_t), 1))]) @ M
    out = verts + wb[:, None] * (target - verts)
    log.info("burun altı şablon şekli: en büyük yer değiştirme %.1f mm, bant kalıntısı %.1f mm",
             float(np.linalg.norm(out - verts, axis=1).max() * 1000), res * 1000)
    return out, None
