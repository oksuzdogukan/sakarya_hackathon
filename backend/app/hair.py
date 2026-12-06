"""Saç hacmi (rasterizer'sız visual hull).

FLAME kafası keldir; saç rengi dokuda olsa da kafatasına boyanır → profilde basık, "takke" görünümü.
Burada kafa derisi vertex'leri, kafa merkezinden dışa doğru bir ışın boyunca, fotoğraflardaki baş maskesinin
(saç ∪ yüz) içinde kalan en uzak noktaya kadar itilir: nokta tüm görünümlerde maskenin içinde kalmalı.
Kameralar arası küçük hizalama farkı kesişimi küçültür → hata yönü "az saç" olur, taşma olmaz.

- Topoloji değişmez (5023 vertex): GLB sözleşmesi, frontend ve burun araçları etkilenmez.
- Yalnız yüz / kulak / boyun / alın maskeleri dışındaki vertex'ler hareket eder; bu maskelere yaklaştıkça
  ağırlık yumuşakça 0'a iner.
- Dışa itme yalnız saç olan yerde (vertex'i gören fotoğraflarda saç sınıfı); kel / dar kafada FLAME kafatası
  fotoğraftan taşıyorsa en fazla HAIR_MIN kadar içe çekilir.
- Sınır: uzun saç, at kuyruğu, kulağı örten saç yapılamaz (FLAME'de o bölgede geometri yok).
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import config
from .flame import get_flame, get_masks
from .landmarks import SEG_BODY, SEG_FACE, SEG_HAIR, View
from .render import raycast

log = logging.getLogger(__name__)

HAIR_MIN = -0.008      # içe en fazla (m): FLAME kafatası kişininkinden büyükse
STEP = 0.002           # ışın adımı (m)
FALLOFF = 0.02         # yüz / kulak / boyun maskesinden bu uzaklıkta ağırlık tam (m)
SMOOTH_ITERS = 10
CENTER_UP = 0.02       # ışın merkezi: kulakların ortasının bu kadar yukarısı (m)
EXCLUDE = ("face", "forehead", "left_ear", "right_ear", "neck", "boundary", "left_eyeball", "right_eyeball",
           "eye_region", "nose", "lips")


@lru_cache(maxsize=1)
def _regions() -> tuple[np.ndarray, np.ndarray]:
    m = get_masks()
    ex = np.unique(np.concatenate([m[k] for k in EXCLUDE]))
    n = get_flame().v_template.shape[0]
    cand = np.setdiff1d(np.arange(n), ex)
    return cand, ex


@lru_cache(maxsize=1)
def _adjacency() -> sp.csr_matrix:
    """Satır-normalize komşuluk: (A @ x)[i] = i'nin 1-halka komşularının ortalaması."""
    f = get_flame().faces
    n = get_flame().v_template.shape[0]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(1.0 / np.maximum(deg, 1)) @ A


def _head_mask(view: View) -> np.ndarray:
    """Baş maskesi: GrabCut'la kenara oturtulmuş ön plan ∩ (saç ∪ yüz) biraz genişletilmiş (kaba segmenter)."""
    from .silhouette import refined_mask
    fg = refined_mask(view)
    head = np.isin(view.seg, (SEG_HAIR, SEG_FACE)).astype(np.uint8)
    k = max(3, int(0.02 * max(view.hw)) | 1)
    head = cv2.dilate(head, np.ones((k, k), np.uint8))
    return (fg > 0) & (head > 0)


def _project(P: np.ndarray, R, t, K):
    Pc = P @ R.T + t
    z = Pc[..., 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    return K[0, 0] * Pc[..., 0] / zs + K[0, 2], K[1, 1] * Pc[..., 1] / zs + K[1, 2], z


def _hair_fraction(V: np.ndarray, cand: np.ndarray, cams: list) -> np.ndarray:
    """Her vertex için: onu gören fotoğraflarda saç sınıfına düşme oranı (görülmeyenler komşulardan)."""
    from .texture import vertex_normals
    f = get_flame().faces
    n = len(V)
    hair = np.zeros(n)
    known = np.zeros(n)
    vn = vertex_normals(V, f)
    for view, R, t, K, _ in cams:
        h, w = view.hw
        sc = min(1.0, 480 / max(h, w))
        depth, _, _ = raycast(V @ R.T + t, f, K, h, w, scale=sc)
        u, v, z = _project(V[cand], R, t, K)
        dh, dw = depth.shape
        ui = np.clip(((u + 0.5) * sc - 0.5).round().astype(int), 0, dw - 1)
        vi = np.clip(((v + 0.5) * sc - 0.5).round().astype(int), 0, dh - 1)
        dmin = depth[vi, ui]
        Pc = V[cand] @ R.T + t
        facing = -((vn[cand] @ R.T) * Pc).sum(1) / (np.linalg.norm(Pc, axis=1) + 1e-12) > -0.05
        vis = facing & (~np.isfinite(dmin) | (z <= dmin + 0.004))
        inimg = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1) & (z > 0)
        lab = view.seg[np.clip(v.round().astype(int), 0, h - 1), np.clip(u.round().astype(int), 0, w - 1)]
        use = vis & inimg & np.isin(lab, (SEG_HAIR, SEG_FACE, SEG_BODY))
        hair[cand[use]] += lab[use] == SEG_HAIR
        known[cand[use]] += 1
    frac = np.full(n, 0.5)
    ok = known > 0
    frac[ok] = hair[ok] / known[ok]
    unk = np.zeros(n, bool)
    unk[cand] = ~ok[cand]
    A = _adjacency()
    for _ in range(30):
        frac[unk] = (A @ frac)[unk]
    return frac


def add_hair_volume(verts: np.ndarray, cams: list, debug_dir: Path | None = None) -> np.ndarray:
    """verts: (5023,3) FLAME (ölçeklenmemiş). cams: [(View, R, t, K)] — siluet maskesi alınabilen görünümler.
    Döner: saç hacmi eklenmiş yeni verts (başarısızsa / yetersiz veri varsa aynısı)."""
    from .texture import vertex_normals
    cams = [(v, R, t, K) for v, R, t, K in cams if v.seg is not None and v.name != "bottom"]
    if len(cams) < 2:
        log.info("saç: yeterli görünüm yok (%d), atlandı", len(cams))
        return verts
    cams = [(v, R, t, K, _head_mask(v)) for v, R, t, K in cams]
    V = verts.astype(np.float64)
    f = get_flame().faces
    m = get_masks()
    cand, ex = _regions()

    # ışın yönü: kafa merkezinden radyal + yüzey normali (ikisinin ortası; komşu ışınlar kesişmesin)
    ear = np.concatenate([m["left_ear"], m["right_ear"]])
    c = V[ear].mean(0)
    c[0] = 0.0
    c[1] += CENTER_UP
    rad = V[cand] - c
    rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12
    vn = vertex_normals(V, f)
    A = _adjacency()
    for _ in range(3):
        vn = A @ vn
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    dirs = rad + vn[cand]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12

    # visual hull: her adımda nokta, onu kadrajda gören tüm fotoğraflarda baş maskesinin içinde mi
    ds = np.arange(HAIR_MIN, config.HAIR_MAX_M + 1e-9, STEP)
    k0 = int(np.argmin(np.abs(ds)))
    ds = ds - ds[k0]                              # tam 0 adımı
    P = V[cand][:, None] + ds[None, :, None] * dirs[:, None]
    ok = np.ones(P.shape[:2], bool)
    cnt = np.zeros(P.shape[:2], np.int32)
    for view, R, t, K, mask in cams:
        h, w = mask.shape
        u, v, z = _project(P, R, t, K)
        inimg = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1) & (z > 0)
        inside = mask[np.clip(v.round().astype(int), 0, h - 1), np.clip(u.round().astype(int), 0, w - 1)]
        ok &= inside | ~inimg               # kadraj dışı (fotoğraf başı kesmiş) → bu görünüm kısıt koymaz
        cnt += inimg
    # en az 2 görünümün görmediği nokta sınırsız büyüyebilir → kabul etme
    okc = ok & (cnt >= 2)
    out_len = np.cumprod(okc[:, k0:], axis=1).sum(1)         # d=0'dan dışa kesintisiz içeride kalan adım sayısı
    d_out = ds[k0 + np.maximum(out_len - 1, 0)]
    inner = okc[:, :k0][:, ::-1]                              # d=0 dışarıdaysa içe doğru ilk içeride adım
    d_in = np.where(inner.any(1), ds[k0 - 1 - np.argmax(inner, axis=1)], ds[0]) if k0 > 0 else np.zeros(len(cand))
    d = np.where(out_len > 0, d_out, d_in)
    d[cnt[:, k0] < 2] = 0.0                                   # yeterince görülmüyor: dokunma

    # dışa itme yalnız saçta; içe çekme her yerde (kel / dar kafa)
    frac = _hair_fraction(V, cand, cams)[cand]
    gate = np.clip((frac - 0.2) / 0.5, 0.0, 1.0)
    gate = gate * gate * (3 - 2 * gate)
    d = np.where(d > 0, d * gate, d)

    # yüz / kulak / boyun sınırında yumuşak geçiş
    de, _ = cKDTree(V[ex]).query(V[cand])
    wr = np.clip(de / FALLOFF, 0.0, 1.0)
    wr = wr * wr * (3 - 2 * wr)

    full = np.zeros(len(V))
    full[cand] = d
    # tek tük aykırı ışınlar (maske gürültüsü): 1-halka medyanı
    nb = _neighbors()
    full[cand] = np.array([np.median(np.append(full[nb[i]], full[i])) for i in cand])
    for _ in range(SMOOTH_ITERS):                             # aday dışı sabit 0 → kenarda yumuşak geçiş
        full[cand] = 0.5 * full[cand] + 0.5 * (A @ full)[cand]
    full[cand] *= wr
    full = np.clip(full, HAIR_MIN, config.HAIR_MAX_M)
    if not np.isfinite(full).all():
        log.warning("saç: sonsuz/NaN değer, atlandı")
        return verts

    out = V.copy()
    out[cand] += full[cand, None] * dirs
    log.info("saç: %d vertex, kaydırma mm: medyan %.1f, en çok %.1f, en az %.1f; saç oranı %.2f; görünüm %s",
             len(cand), 1000 * np.median(full[cand]), 1000 * full.max(), 1000 * full.min(), float(frac.mean()),
             [cm[0].name for cm in cams])
    if debug_dir is not None:
        for view, R, t, K, mask in cams:
            try:
                _debug(debug_dir / f"{view.name}_hair.jpg", view, mask, R, t, K, V, out, f)
            except Exception:   # noqa: BLE001 — debug görüntüsü modeli engellemesin
                log.exception("saç debug yazılamadı")
    return out.astype(verts.dtype)


@lru_cache(maxsize=1)
def _neighbors():
    from .topology import vertex_neighbors
    return vertex_neighbors()


def _debug(path: Path, view: View, mask, R, t, K, v0, v1, f):
    """Yeşil: fotoğraftaki baş maskesi, kırmızı: saçsız mesh, sarı: saçlı mesh."""
    h, w = view.hw
    sc = min(1.0, 900 / max(h, w))
    img = cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR)
    small = None
    for verts, col in ((v0, (0, 0, 255)), (v1, (0, 255, 255))):
        depth, _, _ = raycast(verts @ R.T + t, f, K, h, w, scale=sc)
        if small is None:
            small = cv2.resize(img, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
        cs, _ = cv2.findContours(np.isfinite(depth).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(small, cs, -1, col, 2)
    ms = cv2.resize(mask.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(small, cs, -1, (0, 255, 0), 1)
    cv2.imwrite(str(path), small)
