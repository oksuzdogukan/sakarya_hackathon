"""Çoklu görüntü FLAME fit: ortak shape β + ifade ψ + çene, görüntü başına kamera (R, t).

Kayıp: MediaPipe landmark reprojection (Charbonnier, görünürlük ağırlıklı) + regularizasyon.
Ardından burun maskesine sınırda sönen vertex offset'leri + Laplacian düzgünlüğü.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import cv2
from scipy.spatial import cKDTree
import numpy as np
import torch

from . import config
from .embedding import get_embedding
from .flame import batch_rodrigues, get_flame, get_masks
from .landmarks import View, focal_px_from_f35
from .topology import vertex_neighbors

log = logging.getLogger(__name__)

FACE_OVAL = {10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176, 234, 251,
             284, 288, 297, 323, 332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454}
N_SHAPE_FIT = 300
N_EXPR_FIT = 50


@dataclass
class FitResult:
    verts: np.ndarray            # (5023,3) FLAME koordinatı, metre (ölçeklenmemiş)
    R: list[np.ndarray]          # görüntü başına (3,3)
    t: list[np.ndarray]          # görüntü başına (3,)
    K: list[np.ndarray]          # görüntü başına (3,3)
    shape: np.ndarray
    expr: np.ndarray
    lmk_err_px: list[float]      # görüntü başına ortalama reprojection hatası
    nose_offset_mm: float
    # siluet aşaması: yüzü bulunamayan profil fotoğraflarının kameraları ve siluet hataları
    extra_views: list = field(default_factory=list)      # [(View, R, t, K)]
    sil_err: dict = field(default_factory=dict)          # görünüm adı → (öncesi, sonrası) medyan %
    sil_targets: list = field(default_factory=list)      # [(SilTarget, R, t, K, verts_before)] debug


def _K(view: View) -> np.ndarray:
    h, w = view.hw
    return np.array([[view.focal_px, 0, w / 2], [0, view.focal_px, h / 2], [0, 0, 1]], np.float64)


def _bary_points(verts: torch.Tensor, faces: torch.Tensor, face_idx: torch.Tensor, bary: torch.Tensor):
    tri = verts[..., faces[face_idx], :]                       # (...,K,3,3)
    return (tri * bary[..., None]).sum(-2)


def _face_normals_at(verts, faces, face_idx):
    tri = verts[faces[face_idx]]
    n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    return n / (n.norm(dim=-1, keepdim=True) + 1e-12)


def _nose_falloff(nose: np.ndarray, n_verts: int, rings: int = 4) -> np.ndarray:
    """Maske sınırından içeri doğru 0→1 yükselen ağırlık (sınırda dikiş olmasın)."""
    nb = vertex_neighbors()
    inside = np.zeros(n_verts, bool); inside[nose] = True
    dist = np.full(n_verts, -1, np.int64)
    frontier = [i for i in nose if any(not inside[j] for j in nb[i])]
    for i in frontier:
        dist[i] = 0
    d = 0
    while frontier:
        d += 1
        nxt = []
        for i in frontier:
            for j in nb[i]:
                if inside[j] and dist[j] < 0:
                    dist[j] = d; nxt.append(j)
        frontier = nxt
    w = np.clip(dist[nose] / rings, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * w)   # yumuşak geçiş


def _laplacian(n_verts: int, device) -> torch.Tensor:
    nb = vertex_neighbors()
    rows, cols, vals = [], [], []
    for i, js in enumerate(nb):
        rows.append(i); cols.append(i); vals.append(1.0)
        for j in js:
            rows.append(i); cols.append(int(j)); vals.append(-1.0 / len(js))
    idx = torch.tensor([rows, cols], dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32), (n_verts, n_verts),
                                   check_invariants=False).coalesce().to(device)


_LAP = None

# --- Kayan kontur (dinamik siluet) landmark'ları
# MediaPipe'ın yüz ovali noktaları yüzde sabit bir yere değil, o bakış açısındaki dış sınıra (siluet)
# oturur: yan dönüşte uzak yanak/çene hattı kayar. Sabit eşleme burada hep yanlıştır. Her kontur
# landmark'ı için şablonda noktadan geçen, dış yöne (normalin xy bileşeni) ve z eksenine paralel bir
# düzlem dilimindeki yüz vertex'leri aday hattıdır; her iterasyonda görüntüde dış yöne en uçta kalan
# aday (= o dilimin silueti) hedefe eşlenir. Yalnız nokta kameraya yandan bakıyorsa (|cos| küçük)
# devreye girer; kameraya dönük yakın yandaki noktalar sabit eşlemeyle kalır.
CONTOUR_MIN_ABS_X = 0.025     # çene ucu / alın orta noktaları hariç
CONTOUR_MAX_Y_ABOVE_EYE = 0.012
CONTOUR_SLAB = 0.004          # dilim yarı kalınlığı (m)
CONTOUR_FACING = (-0.15, 0.5)  # yalnız görünür + yandan bakan: MediaPipe arkada kalan ovali siluete değil, kendi 3D tahminine koyar
CONTOUR_WEIGHT = 0.5

# Kulakta landmark yok: shape serbestken yüksek dereceli bileşenler kulağı bükebiliyor. Kulağın yerel
# şeklini (Laplacian) şablona yakın tutan ceza; konum/ölçek serbest. 0 = kapalı (eski davranış).
EAR_REG = float(os.environ.get("EAR_REG", "0"))


@dataclass
class _Contour:
    rows: torch.Tensor     # (C,) embedding satırları
    cand: torch.Tensor     # (C,M) vertex id (dolgu: ilk aday)
    valid: torch.Tensor    # (C,M) bool
    out_dir: torch.Tensor  # (C,3) şablon koordinatında dış yön


_CONTOUR = None


def _contour_setup(dev) -> _Contour | None:
    global _CONTOUR
    if _CONTOUR is not None:
        return _CONTOUR
    flame, emb, m = get_flame(), get_embedding(), get_masks()
    v0 = flame()[0].detach().cpu().numpy().astype(np.float64)
    f = flame.faces
    P = (v0[f[emb.face_idx]] * emb.bary[:, :, None]).sum(1)
    tri = v0[f[emb.face_idx]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    eye_y = 0.5 * (v0[m["left_eyeball"]][:, 1].mean() + v0[m["right_eyeball"]][:, 1].mean())
    face = np.asarray(m["face"])
    fv = v0[face]
    rows, cands, dirs = [], [], []
    for r, mp in enumerate(emb.mp_idx):
        p = P[r]
        if int(mp) not in FACE_OVAL or abs(p[0]) < CONTOUR_MIN_ABS_X or p[1] > eye_y + CONTOUR_MAX_Y_ABOVE_EYE:
            continue
        o = np.array([n[r, 0], n[r, 1], 0.0])
        if np.sign(o[0]) != np.sign(p[0]):
            o[0] = np.sign(p[0]) * abs(o[0])
        o /= np.linalg.norm(o) + 1e-12
        perp = np.cross(o, [0.0, 0.0, 1.0])
        d = fv - p
        sel = (np.abs(d @ perp) < CONTOUR_SLAB) & (np.sign(fv[:, 0]) == np.sign(p[0])) & \
              (np.abs(fv[:, 0]) > 0.01) & (np.abs(d @ o) < 0.03)
        ids = face[sel]
        if len(ids) < 3:
            continue
        rows.append(r); cands.append(ids); dirs.append(o)
    if not rows:
        return None
    M = max(len(c) for c in cands)
    cand = np.stack([np.concatenate([c, np.full(M - len(c), c[0])]) for c in cands])
    valid = np.stack([np.arange(M) < len(c) for c in cands])
    _CONTOUR = _Contour(torch.tensor(rows, device=dev), torch.tensor(cand, device=dev),
                        torch.tensor(valid, device=dev), torch.tensor(np.stack(dirs), device=dev, dtype=torch.float32))
    log.info("kayan kontur: %d landmark, aday/landmark ≤ %d", len(rows), M)
    return _CONTOUR


def _correspond(v, faces_t, face_idx, bary, R, trans, Kt, contour: _Contour | None):
    """Landmark'ların kamera koordinatı, görüntü konumu ve görünürlüğü; kontur noktaları kaydırılmış.
    Döner: Pc (V,K,3), uv (V,K,2), vis (V,K), active (V,K) bool."""
    P = _bary_points(v, faces_t, face_idx, bary)                        # (K,3)
    n = _face_normals_at(v, faces_t, face_idx)
    Pc = torch.einsum("vij,kj->vki", R, P) + trans[:, None]             # (V,K,3)
    nc = torch.einsum("vij,kj->vki", R, n)
    view_dir = Pc / Pc.norm(dim=-1, keepdim=True)
    facing = (-(nc * view_dir).sum(-1)).detach()
    vis = torch.clamp(facing / 0.25, 0, 1)
    active = torch.zeros_like(vis, dtype=torch.bool)
    if contour is not None:
        rows = contour.rows
        Vc = v[contour.cand]                                             # (C,M,3)
        Pcc = torch.einsum("vij,cmj->vcmi", R, Vc) + trans[:, None, None]  # (V,C,M,3)
        with torch.no_grad():
            uvc = torch.einsum("vij,vcmj->vcmi", Kt, Pcc)
            uvc = uvc[..., :2] / uvc[..., 2:].clamp(min=1e-4)
            # dış yönün görüntüdeki karşılığı: noktayı dış yöne 1 cm kaydırıp projekte et
            p0 = Pc[:, rows].detach()
            p1 = p0 + torch.einsum("vij,cj->vci", R, contour.out_dir) * 0.01
            u0 = torch.einsum("vij,vcj->vci", Kt, p0); u0 = u0[..., :2] / u0[..., 2:].clamp(min=1e-4)
            u1 = torch.einsum("vij,vcj->vci", Kt, p1); u1 = u1[..., :2] / u1[..., 2:].clamp(min=1e-4)
            od = u1 - u0
            od = od / od.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            score = (uvc * od[:, :, None]).sum(-1).masked_fill(~contour.valid[None], -1e9)
            sel = score.argmax(-1)                                       # (V,C)
            f_c = facing[:, rows]
            act = (f_c > CONTOUR_FACING[0]) & (f_c < CONTOUR_FACING[1])
        Psel = torch.gather(Pcc, 2, sel[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]   # (V,C,3)
        Pc = Pc.clone()
        Pc[:, rows] = torch.where(act[..., None], Psel, Pc[:, rows])
        vis = vis.clone(); vis[:, rows] = torch.where(act, torch.ones_like(vis[:, rows]), vis[:, rows])
        active[:, rows] = act
    uv = torch.einsum("vij,vkj->vki", Kt, Pc)
    uv = uv[..., :2] / uv[..., 2:].clamp(min=1e-4)
    return Pc, uv, vis, active


def project_landmarks(verts: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray):
    """Tek görünüm için fit'in kullandığı landmark izdüşümleri (kontur kaydırılmış). Döner: uv (K,2), active (K,)."""
    dev = config.DEVICE
    flame, emb = get_flame(), get_embedding()
    tt = lambda x: torch.tensor(np.asarray(x), device=dev, dtype=torch.float32)
    with torch.no_grad():
        _, uv, _, act = _correspond(tt(verts), flame.faces_t, torch.tensor(emb.face_idx, device=dev),
                                    tt(emb.bary), tt(R)[None], tt(t)[None], tt(K)[None], _contour_setup(dev))
    return uv[0].cpu().numpy(), act[0].cpu().numpy()


def fit_cameras(views: list[View], verts: np.ndarray, iters: int = 80, max_err: float = 0.02) -> list:
    """Sabit (fit edilmiş) mesh'e göre yalnız kamera: shape / burun değişmez. Video kareleri için.
    Döner: görünüm başına (R, t, K, hata_px) ya da hizalanamadıysa None (ortalama hata > max_err × yüz köşegeni)."""
    dev = config.DEVICE
    flame, emb = get_flame(), get_embedding()
    faces_t = flame.faces_t
    nose_set = set(get_masks()["nose"].tolist())
    out: list = [None] * len(views)
    idx = [i for i, v in enumerate(views) if v.lmk is not None]
    if not idx:
        return out
    vs = [views[i] for i in idx]

    is_nose_lmk = np.array([all(int(x) in nose_set for x in flame.faces[f]) for f in emb.face_idx])
    base_w = emb.weight.astype(np.float32).copy()
    base_w[np.isin(emb.mp_idx, list(FACE_OVAL))] *= 0.3
    base_w[is_nose_lmk] *= 2.0
    face_idx = torch.tensor(emb.face_idx, device=dev)
    bary = torch.tensor(emb.bary, device=dev, dtype=torch.float32)
    w_base = torch.tensor(base_w, device=dev)
    w_contour = torch.full_like(w_base, CONTOUR_WEIGHT)
    targets = torch.tensor(np.stack([v.lmk[emb.mp_idx] for v in vs]), device=dev)
    Ks = [_K(v) for v in vs]
    Kt = torch.tensor(np.stack(Ks), device=dev, dtype=torch.float32)
    diag = np.array([np.linalg.norm(v.lmk.max(0) - v.lmk.min(0)) for v in vs])
    scale = torch.tensor(diag, device=dev)
    vt = torch.tensor(verts, device=dev, dtype=torch.float32)

    lmk3d = _bary_points(vt, faces_t, face_idx, bary).cpu().numpy().astype(np.float64)
    rvecs, tvecs = [], []
    for v, K in zip(vs, Ks):
        p2 = v.lmk[emb.mp_idx].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(lmk3d, p2, K, None, flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(lmk3d, p2, K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            rvec = cv2.Rodrigues(np.diag([1.0, -1.0, -1.0]))[0]; tvec = np.array([[0], [0], [0.5]])
        rvecs.append(rvec.ravel()); tvecs.append(tvec.ravel())
    rot = torch.tensor(np.stack(rvecs), device=dev, dtype=torch.float32, requires_grad=True)
    trans = torch.tensor(np.stack(tvecs), device=dev, dtype=torch.float32, requires_grad=True)
    contour = _contour_setup(dev) if config.CONTOUR else None

    def loss_fn(use_contour: bool):
        R = batch_rodrigues(rot)
        _, uv, vis, active = _correspond(vt, faces_t, face_idx, bary, R, trans, Kt,
                                         contour if use_contour else None)
        d = (uv - targets) / scale[:, None, None] * 100.0
        rho = torch.sqrt((d ** 2).sum(-1) + 0.01)
        w = torch.where(active, w_contour[None].expand_as(vis), w_base[None]) * vis
        per = (w * rho).sum(1) / w.sum(1).clamp(min=1e-6)
        px = ((uv - targets).norm(dim=-1) * (vis > 0.5)).sum(1) / (vis > 0.5).sum(1).clamp(min=1)
        return per.mean(), px

    # fit'teki gibi: önce sabit eşlemeyle kaba poz, sonra kayan konturla ince ayar
    half = iters // 2
    opt = torch.optim.Adam([rot, trans], lr=0.01)
    for _ in range(half):
        opt.zero_grad(); loss_fn(False)[0].backward(); opt.step()
    opt = torch.optim.Adam([{"params": [rot], "lr": 0.003}, {"params": [trans], "lr": 0.001}])
    for _ in range(iters - half):
        opt.zero_grad(); loss_fn(contour is not None)[0].backward(); opt.step()

    with torch.no_grad():
        _, px = loss_fn(contour is not None)
        R = batch_rodrigues(rot).cpu().numpy().astype(np.float64)
        tt = trans.detach().cpu().numpy().astype(np.float64)
        px = px.cpu().numpy()
    for j, i in enumerate(idx):
        err = float(px[j])
        ok = np.isfinite(R[j]).all() and np.isfinite(tt[j]).all() and np.isfinite(err) and tt[j][2] > 0
        if ok and err <= max_err * diag[j]:
            out[i] = (R[j], tt[j], Ks[j], err)
        else:
            log.warning("video karesi %s hizalanamadı: hata %.1f px (sınır %.1f)", vs[j].name, err, max_err * diag[j])
    return out


def fit(views: list[View], iters_rigid: int = 60, iters_shape: int = 300, iters_nose: int = 150,
        sil_views: list[View] | None = None, iters_sil: int = 120) -> FitResult:
    global _LAP
    dev = config.DEVICE
    flame = get_flame()
    emb = get_embedding()
    faces_t = flame.faces_t
    nose = get_masks()["nose"]
    nose_set = set(nose.tolist())
    views = [v for v in views if v.lmk is not None]
    if not views:
        raise ValueError("Hiçbir fotoğrafta yüz bulunamadı.")

    # landmark ağırlıkları
    is_nose_lmk = np.array([all(int(x) in nose_set for x in flame.faces[f]) for f in emb.face_idx])
    base_w = emb.weight.astype(np.float32).copy()
    base_w[np.isin(emb.mp_idx, list(FACE_OVAL))] *= 0.3
    base_w[is_nose_lmk] *= 2.0

    face_idx = torch.tensor(emb.face_idx, device=dev)
    bary = torch.tensor(emb.bary, device=dev, dtype=torch.float32)
    w_base = torch.tensor(base_w, device=dev)
    targets = torch.tensor(np.stack([v.lmk[emb.mp_idx] for v in views]), device=dev)   # (V,K,2)
    Ks = [_K(v) for v in views]
    Kt = torch.tensor(np.stack(Ks), device=dev, dtype=torch.float32)
    # görüntü başına normalize ölçek: yüz kutusunun köşegeni
    scale = torch.tensor([np.linalg.norm(v.lmk.max(0) - v.lmk.min(0)) for v in views], device=dev)

    # --- PnP ile kamera başlangıcı (ortalama şablon üzerinde)
    v0 = flame()[0].detach()
    lmk3d = _bary_points(v0, faces_t, face_idx, bary).cpu().numpy().astype(np.float64)
    rvecs, tvecs = [], []
    for v, K in zip(views, Ks):
        ok, rvec, tvec = cv2.solvePnP(lmk3d, v.lmk[emb.mp_idx].astype(np.float64), K, None,
                                      flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(lmk3d, v.lmk[emb.mp_idx].astype(np.float64), K, None,
                                          rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            rvec = cv2.Rodrigues(np.diag([1.0, -1.0, -1.0]))[0]; tvec = np.array([[0], [0], [0.5]])
        rvecs.append(rvec.ravel()); tvecs.append(tvec.ravel())

    rot = torch.tensor(np.stack(rvecs), device=dev, dtype=torch.float32, requires_grad=True)
    trans = torch.tensor(np.stack(tvecs), device=dev, dtype=torch.float32, requires_grad=True)
    shape = torch.zeros(1, config.N_SHAPE, device=dev, requires_grad=True)
    expr = torch.zeros(1, config.N_EXPR, device=dev, requires_grad=True)
    jaw = torch.zeros(1, 3, device=dev, requires_grad=True)
    nose_t = torch.tensor(nose, device=dev)
    falloff = torch.tensor(_nose_falloff(nose, v0.shape[0]), device=dev, dtype=torch.float32)
    delta = torch.zeros(len(nose), 3, device=dev, requires_grad=True)
    shape_mask = torch.zeros(1, config.N_SHAPE, device=dev); shape_mask[:, :N_SHAPE_FIT] = 1
    expr_mask = torch.zeros(1, config.N_EXPR, device=dev); expr_mask[:, :N_EXPR_FIT] = 1
    if _LAP is None:
        _LAP = _laplacian(v0.shape[0], dev)
    m_all = get_masks()
    ear_t = torch.tensor(np.concatenate([m_all["left_ear"], m_all["right_ear"]]), device=dev)
    lap_tmpl_ear = torch.sparse.mm(_LAP, v0)[ear_t]

    def ear_loss(v):
        if EAR_REG <= 0:
            return v.sum() * 0.0
        return EAR_REG * ((torch.sparse.mm(_LAP, v)[ear_t] - lap_tmpl_ear) ** 2).sum(-1).mean()

    contour = _contour_setup(dev) if config.CONTOUR else None
    w_contour = torch.full_like(w_base, CONTOUR_WEIGHT)
    use_contour = False   # rijit aşamada kapalı: önce sabit eşlemeyle kaba poz

    extra_off = {}   # siluet aşaması: ek (düzgün, simetrik) burun deformasyonu

    def mesh(with_delta: bool):
        pose = torch.zeros(1, 5, 3, device=dev)
        pose = torch.cat([pose[:, :2], jaw[:, None], pose[:, 3:]], 1)
        v = flame(shape=shape * shape_mask, expr=expr * expr_mask, pose=pose)[0]
        if with_delta:
            off = delta * falloff[:, None]
            if "fn" in extra_off:
                off = off + extra_off["fn"]() * falloff[:, None]
            v = v + torch.zeros_like(v).index_add(0, nose_t, off)
        return v

    def lmk_loss(v, per_view=False):
        R = batch_rodrigues(rot)                                        # (V,3,3)
        _, uv, vis, active = _correspond(v, faces_t, face_idx, bary, R, trans, Kt,
                                         contour if use_contour else None)
        d = (uv - targets) / scale[:, None, None] * 100.0              # ≈ yüz boyunun %'si
        rho = torch.sqrt((d ** 2).sum(-1) + 0.01)
        w = torch.where(active, w_contour[None].expand_as(vis), w_base[None]) * vis
        per = (w * rho).sum(1) / w.sum(1).clamp(min=1e-6)
        if per_view:
            px = ((uv - targets).norm(dim=-1) * (vis > 0.5)).sum(1) / (vis > 0.5).sum(1).clamp(min=1)
            return per.mean(), px
        return per.mean()

    # 1) rijit
    opt = torch.optim.Adam([rot, trans], lr=0.01)
    v_fixed = mesh(False).detach()
    for _ in range(iters_rigid):
        opt.zero_grad(); loss = lmk_loss(v_fixed); loss.backward(); opt.step()

    # 2) shape + ifade + kamera
    use_contour = contour is not None
    opt = torch.optim.Adam([{"params": [shape], "lr": 0.05}, {"params": [expr, jaw], "lr": 0.02},
                            {"params": [rot], "lr": 0.005}, {"params": [trans], "lr": 0.002}])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters_shape * 0.6), int(iters_shape * 0.85)], 0.3)
    for _ in range(iters_shape):
        opt.zero_grad()
        v = mesh(False)
        loss = lmk_loss(v) + 2e-3 * (shape ** 2).sum() + 2e-3 * (expr ** 2).sum() + 1.0 * (jaw ** 2).sum() + ear_loss(v)
        loss.backward(); opt.step(); sched.step()

    # 3) burun vertex offset'leri (FLAME uzayının ötesi), güçlü düzgünlük
    v_base = mesh(False).detach()
    lap0 = torch.sparse.mm(_LAP, v_base)
    opt = torch.optim.Adam([{"params": [delta], "lr": 5e-4}, {"params": [rot], "lr": 1e-3},
                            {"params": [trans], "lr": 5e-4}])
    for _ in range(iters_nose):
        opt.zero_grad()
        v = mesh(True)
        lap = torch.sparse.mm(_LAP, v) - lap0
        loss = lmk_loss(v) + 2e5 * (lap[nose_t] ** 2).sum(-1).mean() + 2e3 * (delta ** 2).sum(-1).mean()
        loss.backward(); opt.step()

    # 4) profil siluetiyle burun inceltme (hata olursa 3. aşama sonucu kalır)
    extra, sil_err, sil_dbg = [], {}, []
    if sil_views and iters_sil > 0:
        # aşama shape/rot/trans'ı yerinde günceller ve extra_off'a burun fonksiyonu ekler:
        # hata ya da sayısal bozulma olursa hepsi 3. aşama sonucuna geri alınır
        saved = {p: p.detach().clone() for p in (shape, rot, trans, delta)}

        def rollback(reason: str):
            with torch.no_grad():
                for p, val in saved.items():
                    p.copy_(val)
            delta.requires_grad_(True)
            extra_off.clear()
            log.warning("siluet aşaması geri alındı: %s", reason)
            return [], {}, []

        try:
            extra, sil_err, sil_dbg = _silhouette_stage(
                views, sil_views, mesh, delta, rot, trans, Ks, lmk_loss, lap0, nose_t, iters_sil,
                shape=shape, extra_off=extra_off, ear_loss=ear_loss)
            with torch.no_grad():
                ok = all(bool(torch.isfinite(p).all()) for p in saved) and bool(torch.isfinite(mesh(True)).all())
            if not ok:
                extra, sil_err, sil_dbg = rollback("sonuçta NaN/sonsuz değer")
        except Exception:   # noqa: BLE001 — sağlamlık: siluet aşaması isteğe bağlı
            log.exception("siluet aşaması hata verdi")
            extra, sil_err, sil_dbg = rollback("hata")

    with torch.no_grad():
        v = mesh(True)
        _, px = lmk_loss(v, per_view=True)
        R = batch_rodrigues(rot).cpu().numpy()
        off_mm = float((delta * falloff[:, None]).norm(dim=-1).max() * 1000)
    return FitResult(
        verts=v.cpu().numpy().astype(np.float64),
        R=[r.astype(np.float64) for r in R],
        t=[t.astype(np.float64) for t in trans.detach().cpu().numpy()],
        K=Ks,
        shape=shape.detach().cpu().numpy()[0],
        expr=expr.detach().cpu().numpy()[0],
        lmk_err_px=[float(x) for x in px.cpu().numpy()],
        nose_offset_mm=off_mm,
        extra_views=extra, sil_err=sil_err, sil_targets=sil_dbg,
    )


SIL_WEIGHT = 1.0
SIL_TAU = 0.05        # siluet eşleşmesi kabul eşiği (profil yüksekliğinin oranı): saç / sakal / gözlük atılır
SIL_TAU_FAR = float(os.environ.get("SIL_TAU_FAR", "0.15"))
SIL_MAX_ERR = float(os.environ.get("SIL_MAX_ERR", "3.5"))     # rijit hizalamadan sonra medyan hata (% profil yüksekliği) bunu aşarsa görünüm atılır


def _sil_loss(v, R, t, K, tg, sel, tau, nose_mask, use_nose=True):
    """İki yönlü 2D chamfer (% profil yüksekliği, Charbonnier). Döner: kayıp, medyan hata.
    use_nose=False: burun vertex'leri hariç (kamera hizalaması burundan bağımsız olsun)."""
    dev = v.device
    fi, bary = sel
    fcs = get_flame().faces
    is_nose = nose_mask[fcs[fi]].any(1)
    if not use_nose:
        fi, bary, is_nose = fi[~is_nose], bary[~is_nose], is_nose[~is_nose]
        if len(fi) < 5:
            return v.sum() * 0.0, float("inf")
    tri = v[torch.as_tensor(fcs[fi], device=dev)]                       # (N,3,3)
    P = (tri * torch.as_tensor(bary, device=dev)[:, :, None]).sum(1) @ R.T + t
    uv = torch.stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]], -1)
    uvn = uv.detach().cpu().numpy()
    scale = max(float(np.ptp(uvn[:, 1])), 1.0)
    d, j = tg.tree.query(uvn)
    tgt = torch.tensor(tg.pts[j], device=dev)
    e = (uv - tgt).norm(dim=-1) / scale * 100.0
    # burun dışı profil (alın altı, dudak, çene) ölçek ve eğimi kilitler: daha geniş eşik
    tau_pt = np.where(is_nose, tau, max(tau, SIL_TAU_FAR))
    w = torch.tensor(d < tau_pt * scale, device=dev, dtype=torch.float32)
    loss = (torch.sqrt(e ** 2 + 0.01) * w).sum() / w.sum().clamp(min=1)
    med = float(np.median(d) / scale * 100.0)
    if not use_nose:
        return loss, med
    # ters yön: burun penceresindeki fotoğraf sınırı → en yakın mesh siluet vertex'i (burun kısa kalmasın)
    nm = is_nose
    if nm.sum() >= 3:
        un = uvn[nm]
        lo, hi = un.min(0), un.max(0)
        pad = 0.3 * (hi - lo).max()
        q = tg.pts[np.all((tg.pts >= lo - pad) & (tg.pts <= hi + pad), axis=1)]
        if len(q) >= 3:
            d2, j2 = cKDTree(uvn).query(q)
            ok = d2 < tau * scale
            if ok.sum() >= 3:
                e2 = (uv[torch.tensor(j2[ok], device=dev)] - torch.tensor(q[ok], device=dev)).norm(dim=-1)
                e2 = e2 / scale * 100.0
                loss = loss + torch.sqrt(e2 ** 2 + 0.01).mean()
    return loss, med


SIL_YAW_PRIOR = 200.0  # yüzü bulunamayan profilde baş dönüşünü ±90°'de tutan önsel (rad² başına)
SIL_TILT_PRIOR = 100.0 # eğim/yatma: aynı taraftaki 45° görünümünkine yakın (3° ≈ 0.27 kayıp)


SIL_RBF_SIGMA = 0.008   # ek burun deformasyonunun yayılımı (m)
SIL_RBF_N = 24
SIL_COEF_LR = float(os.environ.get("SIL_COEF_LR", "3e-4"))   # RBF burun deformasyonu öğrenme oranı


def _nose_rbf(nose_np, v_tmpl, dev):
    """Burun vertex'leri için Gauss RBF tabanı (kontrol noktaları: en uzak nokta örneklemesi)."""
    P = v_tmpl[nose_np]
    ctrl = [int(np.argmax(P[:, 2]))]
    d = np.linalg.norm(P - P[ctrl[0]], axis=1)
    for _ in range(SIL_RBF_N - 1):
        ctrl.append(int(np.argmax(d))); d = np.minimum(d, np.linalg.norm(P - P[ctrl[-1]], axis=1))
    D = np.linalg.norm(P[:, None] - P[ctrl][None], axis=-1)
    G = np.exp(-0.5 * (D / SIL_RBF_SIGMA) ** 2)
    return torch.tensor(G, device=dev, dtype=torch.float32)


def _silhouette_stage(views, sil_views, mesh, delta, rot, trans, Ks, lmk_loss, lap0, nose_t, iters,
                      shape=None, extra_off=None, ear_loss=None):
    from .silhouette import head_attitude, init_profile_camera, make_target, silhouette_points
    from .topology import get_topology

    dev = delta.device
    nose_np = nose_t.cpu().numpy()
    nose_mask = np.zeros(lap0.shape[0], bool); nose_mask[nose_np] = True
    mirror = np.asarray(get_topology()["mirror_map"])
    # delta satırları nose sırasında; ayna vertex'in delta satırı (burun dışına düşen ayna yoksa kendisi)
    row_of = {int(vid): k for k, vid in enumerate(nose_np)}
    mrow = torch.tensor([row_of.get(int(mirror[vid]), k) for k, vid in enumerate(nose_np)], device=dev)
    flipx = torch.tensor([-1.0, 1.0, 1.0], device=dev)
    delta3 = delta.detach().clone()

    with torch.no_grad():
        v0 = mesh(True)
    v0n = v0.cpu().numpy().astype(np.float64)
    R_l = batch_rodrigues(rot).detach().cpu().numpy().astype(np.float64)
    t_l = trans.detach().cpu().numpy().astype(np.float64)

    tgs = []   # (target, lmk index | None, ext index | None)
    ext_base, ext_t0, ext_K = [], [], []
    for sv in sil_views:
        tg = make_target(sv)
        if tg is None:
            log.info("siluet: %s için sınır bulunamadı", sv.name)
            continue
        idx = next((i for i, v in enumerate(views) if v is sv), None)
        if idx is None:
            Kx = _K(sv)
            # aynı taraftaki en dönük landmark'lı görünümün eğim/yatması
            side = [(abs(y), E) for y, E in (head_attitude(R_l[0], R_l[j]) for j in range(1, len(views)))
                    if np.sign(y) == tg.nose_dir and abs(y) > 15]
            E = max(side, key=lambda x: x[0])[1] if side else None
            R0, t0 = init_profile_camera(tg, v0n, R_l[0], t_l[0], Ks[0], views[0], Kx, E)
            tgs.append((tg, None, len(ext_base)))
            ext_base.append(R0); ext_t0.append(t0); ext_K.append(Kx)
        else:
            tgs.append((tg, idx, None))
    if not tgs:
        return [], {}, []
    n_ext = len(ext_base)
    Rb = torch.tensor(np.array(ext_base).reshape(-1, 3, 3), device=dev, dtype=torch.float32)
    w_x = torch.zeros(n_ext, 3, device=dev, requires_grad=True)      # baş koordinatında küçük dönüş
    trans_x = torch.tensor(np.array(ext_t0).reshape(-1, 3), device=dev, dtype=torch.float32, requires_grad=True)
    Kt = [torch.tensor(Ks[i] if i is not None else ext_K[e], device=dev, dtype=torch.float32) for _, i, e in tgs]

    def cam(k):
        _, i, e = tgs[k]
        if i is not None:
            return batch_rodrigues(rot[i:i + 1])[0], trans[i]
        return Rb[e] @ batch_rodrigues(w_x[e:e + 1])[0], trans_x[e]

    def select(v):
        out = []
        vn = v.detach().cpu().numpy().astype(np.float64)
        for k, (tg, _, _) in enumerate(tgs):
            R, t = cam(k)
            out.append(silhouette_points(vn, R.detach().cpu().numpy().astype(np.float64),
                                           t.detach().cpu().numpy().astype(np.float64),
                                           Kt[k].cpu().numpy().astype(np.float64), tg.view.hw))
        return out

    # a) ek kameraların rijit hizalaması: mesh sabit, burun hariç profil (alın, dudak, çene), eşik gevşekten sıkıya
    if n_ext:
        opt = torch.optim.Adam([{"params": [w_x], "lr": 0.01}, {"params": [trans_x], "lr": 0.003}])
        n_rig = 80
        for it in range(n_rig):
            if it % 5 == 0:
                ids = select(v0)
            tau = 0.25 + (SIL_TAU - 0.25) * min(1.0, it / (0.7 * n_rig))
            opt.zero_grad()
            loss = SIL_YAW_PRIOR * (w_x[:, 1] ** 2).sum() + SIL_TILT_PRIOR * (w_x[:, [0, 2]] ** 2).sum()
            for k, (tg, i, e) in enumerate(tgs):
                if i is None and len(ids[k][0]) >= 10:
                    R, t = cam(k)
                    l, _ = _sil_loss(v0, R, t, Kt[k], tg, ids[k], tau, nose_mask)
                    loss = loss + l
            loss.backward(); opt.step()

    # kalite kapısı: hizalanamayan görünümleri at
    ids = select(v0)
    keep, err0 = [], {}
    with torch.no_grad():
        for k, (tg, i, e) in enumerate(tgs):
            if len(ids[k][0]) < 10:
                log.info("siluet: %s mesh siluet noktası az (%d)", tg.view.name, len(ids[k][0])); continue
            R, t = cam(k)
            _, med = _sil_loss(v0, R, t, Kt[k], tg, ids[k], SIL_TAU, nose_mask)
            err0[tg.view.name] = med
            if med > SIL_MAX_ERR:
                log.info("siluet: %s hizalanamadı (medyan %.2f%%), kullanılmıyor", tg.view.name, med); continue
            keep.append(k)
    if not keep:
        return [], {n: (round(e, 3), None) for n, e in err0.items()}, []
    cams_before = {k: tuple(x.detach().cpu().numpy().astype(np.float64) for x in cam(k)) for k in keep}

    # b) ortak: FLAME şekli + düzgün simetrik burun deformasyonu (RBF) + landmark kameraları; ek kameralar sabit.
    # Vertex başına serbest offset burada sivri çıkıntı üretiyordu → düşük boyutlu, düzgün parametreler.
    with torch.no_grad():
        v_tmpl = get_flame()()[0].cpu().numpy()
    G = _nose_rbf(nose_np, v_tmpl, dev)
    coef = torch.zeros(G.shape[1], 3, device=dev, requires_grad=True)

    def rbf_off():
        o = G @ coef
        return 0.5 * (o + o[mrow] * flipx)          # tam simetrik

    extra_off["fn"] = rbf_off
    params = [{"params": [coef], "lr": SIL_COEF_LR}, {"params": [rot], "lr": 5e-4}, {"params": [trans], "lr": 2e-4},
              {"params": [w_x], "lr": 2e-3}, {"params": [trans_x], "lr": 5e-4}]
    if shape is not None:
        params.append({"params": [shape], "lr": 0.01})
    delta.requires_grad_(False)
    opt = torch.optim.Adam(params)
    for it in range(iters):
        if it % 5 == 0:
            ids = select(mesh(True))
        opt.zero_grad()
        v = mesh(True)
        off = v - mesh(False)
        lap = torch.sparse.mm(_LAP, off)
        loss = lmk_loss(v) + 2e5 * (lap[nose_t] ** 2).sum(-1).mean() + 2e3 * (rbf_off() ** 2).sum(-1).mean() \
            + SIL_YAW_PRIOR * (w_x[:, 1] ** 2).sum() + SIL_TILT_PRIOR * (w_x[:, [0, 2]] ** 2).sum()
        if shape is not None:
            loss = loss + 2e-3 * (shape ** 2).sum()
        if ear_loss is not None:
            loss = loss + ear_loss(v)
        for k in keep:
            if len(ids[k][0]) >= 10:
                R, t = cam(k)
                l, _ = _sil_loss(v, R, t, Kt[k], tgs[k][0], ids[k], SIL_TAU, nose_mask)
                loss = loss + SIL_WEIGHT * l
        loss.backward(); opt.step()

    delta.requires_grad_(True)
    with torch.no_grad():
        v = mesh(True)
        ids = select(v)
        sil_err, dbg, extra = {}, [], []
        for k in keep:
            tg, i, _ = tgs[k]
            R, t = cam(k)
            _, med = _sil_loss(v, R, t, Kt[k], tg, ids[k], SIL_TAU, nose_mask)
            sil_err[tg.view.name] = (round(err0[tg.view.name], 3), round(med, 3))
            Rn, tn = R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64)
            Kn = Kt[k].cpu().numpy().astype(np.float64)
            dbg.append((tg, Rn, tn, Kn, v0n, cams_before[k]))
            if i is None:
                extra.append((tg.view, Rn, tn, Kn))
    log.info("siluet: %s", sil_err)
    return extra, sil_err, dbg


# --- EXIF'siz fotoğraflarda odak tahmini
# Odak bilinmezse perspektif (kamera uzaklığı) yüz şekliyle karışır: kısa odak varsayımı kamerayı yüze çok
# yaklaştırır, fit de geride kalan yanak / çene / boynu genişleterek telafi eder → model önden "şişman" görünür
# (uzun odaklı stüdyo ya da yapay zekâ portrelerinde belirgin). Aday odaklarla kısa fit (rijit + shape) yapılır,
# landmark hatası + shape cezası en düşük odak seçilir. Dev setinde (iPhone, EXIF 24 mm; EXIF yok sayılarak)
# kişi 2, 3 ve düşük kaliteli kişi 1'de 24 mm'yi buldu. Yalnız EXIF'i olmayan fotoğraflarda çalışır.
FOCAL_CANDIDATES = tuple(float(x) for x in os.environ.get("FOCAL_CANDIDATES", "24,30,38,50,70").split(","))
FOCAL_ITERS_SHAPE = int(os.environ.get("FOCAL_ITERS_SHAPE", "150"))
FOCAL_PROBE_VIEWS = ("front", "right45", "left45")   # profil landmark'ları güvenilmez: tahmine girmez


def estimate_focal(views: list[View]) -> float | None:
    """EXIF'i olmayan görünümler için ortak 35 mm eşdeğer odak (mm); bu görünümlerin focal_px'i yerinde güncellenir.
    Hepsinde EXIF varsa ya da tahmin yapılamazsa None döner ve focal_px'ler değişmez."""
    unknown = [v for v in views if not v.focal_exif]
    probe = [v for v in unknown if v.lmk is not None and v.name in FOCAL_PROBE_VIEWS]
    if not unknown or not any(v.name == "front" for v in probe):
        return None
    saved = [v.focal_px for v in unknown]

    def set_f35(f35: float):
        for v in unknown:
            h, w = v.hw
            v.focal_px = focal_px_from_f35(f35, w, h)

    diag = np.array([np.linalg.norm(v.lmk.max(0) - v.lmk.min(0)) for v in probe])
    energies = []
    try:
        for f35 in FOCAL_CANDIDATES:
            set_f35(f35)
            r = fit(probe, iters_shape=FOCAL_ITERS_SHAPE, iters_nose=0)
            e = float(np.mean(np.asarray(r.lmk_err_px) / diag * 100.0) + 2e-3 * float((r.shape ** 2).sum()))
            energies.append(e if np.isfinite(e) else np.inf)
    except Exception:  # noqa: BLE001 — sağlamlık: tahmin isteğe bağlı, varsayılan odakla devam
        log.exception("odak tahmini başarısız; varsayılan odak kullanılıyor")
        for v, f in zip(unknown, saved):
            v.focal_px = f
        return None
    E = np.asarray(energies)
    if not np.isfinite(E).any():
        for v, f in zip(unknown, saved):
            v.focal_px = f
        return None
    i = int(np.argmin(E))
    best = FOCAL_CANDIDATES[i]
    if 0 < i < len(E) - 1 and np.isfinite(E[i - 1:i + 2]).all():
        # komşu üç adayla log(odak) üzerinde parabol: aday aralığının arasını da yakala
        x = np.log(np.asarray(FOCAL_CANDIDATES[i - 1:i + 2]))
        a, b, _ = np.polyfit(x, E[i - 1:i + 2], 2)
        if a > 0:
            best = float(np.exp(np.clip(-b / (2 * a), x[0], x[2])))
    set_f35(best)
    log.info("odak tahmini (EXIF yok): %.0f mm  [%s]", best,
             ", ".join(f"{f:.0f}:{e:.3f}" for f, e in zip(FOCAL_CANDIDATES, energies)))
    return best


def metric_scale(views: list[View], verts: np.ndarray) -> tuple[float, str | None]:
    """İris çapı ≈ 11.7 mm varsayımıyla mesh'i metrik ölçeğe getiren çarpan.
    Yaklaşım: görüntüde (iris çapı / göz bebekleri arası) oranı kameradan bağımsızdır."""
    from .landmarks import iris_diameter_px

    m = get_masks()
    ipd_mesh = np.linalg.norm(verts[m["left_eyeball"]].mean(0) - verts[m["right_eyeball"]].mean(0))
    ests = []
    for v in views:
        if v.lmk is None or v.yaw_deg is None or abs(v.yaw_deg) > 15 or v.name == "bottom":   # yatık baş: iris kısalır
            continue
        dl, dr = iris_diameter_px(v)
        ipd_px = np.linalg.norm(v.lmk[468] - v.lmk[473])
        ests.append(config.IRIS_DIAMETER_M * ipd_px / (0.5 * (dl + dr)))
    if not ests:
        return 1.0, "Ölçek tahmini yapılamadı; ortalama kafa boyutu kullanıldı."
    ipd_real = float(np.median(ests))
    warn = None
    # sınır mesh'e oranla değil, gerçek göz bebekleri arası mesafe üzerinden (yetişkin ≈ 54–74 mm):
    # böylece seçilen landmark eşlemesinden bağımsız
    if not 0.054 <= ipd_real <= 0.074:
        warn = "Ölçek tahmini sınır dışında; ortalama boyuta yakın bir değer kullanıldı."
        ipd_real = float(np.clip(ipd_real, 0.054, 0.074))
    return float(ipd_real / ipd_mesh), warn
