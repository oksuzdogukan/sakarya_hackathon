"""Fotoğraflardan FLAME UV dokusu.

- texel → (üçgen, barycentric) eşlemesi bir kez hesaplanıp cache'lenir (kişiden bağımsız).
- Her görüntü için texel'ler projekte edilir; görünürlük Open3D raycast derinlik haritasıyla,
  ağırlık cos(normal, bakış)^k ve görüntü kenarına yakınlıkla.
- Görüntüler arası renk eşitleme (ön görüntüye göre, Lab ortalama/std), ağırlıklı karışım,
  çok bantlı (Laplacian piramidi) birleştirme, görünmeyen yerler pull-push ile doldurulur.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import cv2
import numpy as np

from . import config
from .flame import get_flame, get_masks, get_uv
from .render import raycast

log = logging.getLogger(__name__)

NOSE_FALLOFF = 0.012     # burun maskesinden bu mesafede (m) ön-görüntü önceliği sıfıra iner
NOSE_SIDE_DAMP = 0.95    # burunda yan görüntülerin ağırlığı bu oranda kısılır
EAR_FALLOFF = 0.01       # profil görüntülerinin kulaktan dışlanma geçişi (m)
EAR_CORE = 0.02          # tek kaynak modunda: kulak maskesinden bu mesafeye (m) kadar yalnız seçilen fotoğraf,
EAR_BAND = 0.035         # ... bu mesafede kural sıfıra iner (kişinin kulağı FLAME kulağından 1–2 cm kayık olabilir)
EYE_FALLOFF = 0.008      # göz bölgesinden bu mesafede (m) "yalnız ön fotoğraf" kuralı sıfıra iner
# burun deliği içi (nostril.cavity_maps): kenarda kırmızımsı ten, dibe doğru koyu. Renk = burun teni × bu katsayılar
NOSTRIL_RIM_TINT = np.array([0.56, 0.36, 0.33], np.float32)
NOSTRIL_DEEP_TINT = np.array([0.13, 0.085, 0.08], np.float32)
# burun altı: hiçbir fotoğrafın iyi görmediği (en iyi ağırlık bundan küçük ≈ cos < 0.3) texel'ler fotoğraftan
# alınmaz, çevredeki tenle doldurulur — yatık projeksiyonda fotoğraftaki delik lekesi burun altına bulaşıyordu
UNDER_MIN_WEIGHT = 0.03


UNDER_DARK = (0.45, 0.70)   # burun teni parlaklığına oran: altı atılır, üstü tutulur (arası yumuşak)


def _lum(c: np.ndarray) -> np.ndarray:
    return c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114


def _suppress_dark_underside(cols, wts, tri, bary, nose_w, under_w, front_index) -> None:
    """Delik oyuğu dışındaki burun altı texel'lerinde burun teninden belirgin koyu fotoğraf renklerinin ağırlığını
    düşürür (yerinde). Ten referansı: ön fotoğrafta iyi görülen burun texel'lerinin ortanca parlaklığı."""
    from .nostril import cavity_maps

    inside_t = (cavity_maps()[0][tri] * bary).sum(1)
    region = (nose_w > 0.3) & (under_w > 0.1) & (inside_t < 0.5)   # deliğin ağzı dahil (rengini _darken_nostrils verir)
    ref_sel = (nose_w > 0.5) & (wts[front_index] > 0.3)
    if not region.any() or ref_sel.sum() < 50:
        return
    ref_lum = float(np.median(_lum(cols[front_index][ref_sel])))
    if ref_lum < 1.0:
        return
    lo, hi = UNDER_DARK
    for c, w in zip(cols, wts):
        keep = np.clip((_lum(c[region]) / ref_lum - lo) / (hi - lo), 0.0, 1.0)
        w[region] = w[region] * keep


def _darken_nostrils(tex: np.ndarray, ty, tx, tri, bary, ref_sel: np.ndarray) -> None:
    """Burun deliği oyuğundaki texel'leri (yerinde) kişinin teninden türetilen delik rengine geçirir:
    oyuğun ağzında kırmızımsı ten, dibe doğru koyu. ref_sel: burun teninin rengini veren iyi görülmüş texel'ler."""
    from .nostril import cavity_maps

    inside_v, deep_v = cavity_maps()
    a = (inside_v[tri] * bary).sum(1) * float(np.clip(config.NOSTRIL_DARK, 0.0, 1.0))
    sel = a > 1e-3
    if not sel.any():
        return
    ref = tex[ty[ref_sel], tx[ref_sel]] if ref_sel.sum() >= 50 else tex[ty, tx]
    skin = np.median(ref, axis=0)
    g = (deep_v[tri[sel]] * bary[sel]).sum(1)[:, None]
    tone = skin * (NOSTRIL_RIM_TINT * (1 - g) + NOSTRIL_DEEP_TINT * g)
    aa = a[sel][:, None]
    tex[ty[sel], tx[sel]] = tex[ty[sel], tx[sel]] * (1 - aa) + tone * aa


@lru_cache(maxsize=2)
def uv_raster(size: int):
    """Döner: tex_y, tex_x (N,) texel konumları, face (N,), bary (N,3)."""
    path = config.CACHE_DIR / f"uv_raster_{size}_v1.npz"
    if path.exists():
        d = np.load(path)
        return d["ty"], d["tx"], d["face"], d["bary"]
    vt, ft = get_uv()
    px = np.stack([vt[:, 0] * size - 0.5, (1 - vt[:, 1]) * size - 0.5], 1)   # görüntü satırı = 1-v
    ids = np.zeros((size, size), np.int32)
    for i, tri in enumerate(ft):
        pts = np.round(px[tri] * 4).astype(np.int32)
        cv2.fillConvexPoly(ids, pts, i + 1, lineType=cv2.LINE_8, shift=2)
    ty, tx = np.nonzero(ids)
    face = ids[ty, tx] - 1
    a, b, c = px[ft[face, 0]], px[ft[face, 1]], px[ft[face, 2]]
    p = np.stack([tx, ty], 1).astype(np.float64)
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    bary /= bary.sum(1, keepdims=True)
    np.savez(path, ty=ty.astype(np.int32), tx=tx.astype(np.int32), face=face.astype(np.int32),
             bary=bary.astype(np.float32))
    return ty.astype(np.int32), tx.astype(np.int32), face.astype(np.int32), bary.astype(np.float32)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def _pull_push(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Boş texel'leri çevre renklerle yumuşakça doldur (mipmap pull-push)."""
    levels = []
    c, w = img.astype(np.float32) * mask[..., None], mask.astype(np.float32)
    while min(c.shape[:2]) > 4:
        levels.append((c, w))
        c = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, (w.shape[1] // 2, w.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cur = c / np.maximum(w, 1e-6)[..., None]
    for c, w in reversed(levels):
        up = cv2.resize(cur, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        ww = np.clip(w * 4, 0, 1)[..., None]   # kısmi kapsama → yumuşak geçiş
        cur = (c / np.maximum(w, 1e-6)[..., None]) * ww + up * (1 - ww)
    return cur


def _multiband(colors: list[np.ndarray], weights: list[np.ndarray], levels: int = 5) -> np.ndarray:
    """Laplacian piramidi ile karışım: düşük frekans geniş, yüksek frekans keskin ağırlıkla."""
    def gp(x, n):
        out = [x]
        for _ in range(n):
            x = cv2.pyrDown(x); out.append(x)
        return out

    acc, wacc = None, None
    for col, w in zip(colors, weights):
        g = gp(col, levels)
        lp = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(levels)] + [g[-1]]
        wp = gp(w, levels)
        if acc is None:
            acc = [l * ww[..., None] for l, ww in zip(lp, wp)]
            wacc = [ww.copy() for ww in wp]
        else:
            for i in range(levels + 1):
                acc[i] += lp[i] * wp[i][..., None]; wacc[i] += wp[i]
    bands = [a / np.maximum(w, 1e-6)[..., None] for a, w in zip(acc, wacc)]
    out = bands[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(bands[i].shape[1], bands[i].shape[0])) + bands[i]
    return out


def _match_color(src: np.ndarray, ref: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """src texel renklerini (N,3 float RGB 0-255) ortak bölgede ref'e Lab mean/std ile eşitle."""
    if overlap.sum() < 200:
        return src
    s = cv2.cvtColor(src[None].astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
    r = cv2.cvtColor(ref[None].astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
    ms, ss = s[overlap].mean(0), s[overlap].std(0) + 1e-3
    mr, sr = r[overlap].mean(0), r[overlap].std(0) + 1e-3
    gain = np.clip(sr / ss, 0.7, 1.4)
    out = (s - ms) * gain + mr
    return cv2.cvtColor(out[None].astype(np.float32), cv2.COLOR_Lab2RGB)[0] * 255.0


def build_texture(images: list[np.ndarray], Rs, ts, Ks, verts: np.ndarray, size: int | None = None,
                  front_index: int = 0, debug_prefix=None, segs: list | None = None,
                  nose_pref: list | None = None, no_ear: list | None = None,
                  names: list | None = None, ear_ok: list | None = None,
                  view_gain: list | None = None) -> np.ndarray:
    """images: RGB uint8, kameralar FLAME→OpenCV (X_cam = R X + t). segs: ops. sınıf maskeleri
    (arka plan / kıyafet piksellerinden renk alınmaz). view_gain: ops. görüntü başına ağırlık çarpanı
    (video kareleri < 1: yalnız fotoğrafların zayıf gördüğü yerleri kazanır). Döner: (size,size,3) uint8."""
    size = size or config.TEXTURE_SIZE
    f = get_flame().faces
    ty, tx, face, bary = uv_raster(size)
    tri = f[face]
    P = (verts[tri] * bary[:, :, None]).sum(1)
    vn = vertex_normals(verts, f)
    Nrm = (vn[tri] * bary[:, :, None]).sum(1)
    Nrm /= np.linalg.norm(Nrm, axis=1, keepdims=True) + 1e-12

    n_tex = len(ty)
    # burun bölgesi (yumuşak geçişli): burun deliği gölgeleri her görüntüde mesh'in farklı yerine düşüyor
    # ve görüntüler karışınca "üst üste binmiş burunlar" oluşuyordu → burunda ön görüntü baskın.
    from scipy.spatial import cKDTree
    nose = get_masks()["nose"]
    dn, _ = cKDTree(verts[nose]).query(verts)
    nose_v = np.clip(1.0 - dn / NOSE_FALLOFF, 0.0, 1.0)
    nose_w = (nose_v[tri] * bary).sum(1)
    # burun alt yüzü (burun delikleri, kolumella): normal aşağı bakıyor (FLAME +y yukarı)
    under_v = np.clip((-vn[:, 1] - 0.3) / 0.3, 0.0, 1.0)
    under_w = (under_v[tri] * bary).sum(1)
    bottom_index = names.index("bottom") if names and "bottom" in names else None
    nose_single = config.NOSE_SOURCE == "single"
    # kulak: tam profil fotoğrafındaki kulak FLAME kulağına oturmuyor (kişinin kulak yeri/şekli farklı) →
    # kaymış ikinci bir kulak izi bırakıyordu. Profil görüntüleri kulağa renk vermez; kulak 45°'lerden gelir.
    m = get_masks()
    ear = np.concatenate([m["left_ear"], m["right_ear"]])
    de, _ = cKDTree(verts[ear]).query(verts)
    ear_v = np.clip(1.0 - de / EAR_FALLOFF, 0.0, 1.0)
    ear_w = (ear_v[tri] * bary).sum(1)
    # tek kaynak: kulak + çevresi tek fotoğraftan; iki fotoğraf karışınca kayık ikinci kulak izi kalıyordu
    earb_v = np.clip((EAR_BAND - de) / (EAR_BAND - EAR_CORE), 0.0, 1.0)
    earb_w = (earb_v[tri] * bary).sum(1)
    # göz (göz kapağı, göz küresi): yan / alttan çekimde kişi kameraya baktığı için göz bebeği göz küresinde
    # kayar; bu görüntüler karışınca şaşı, bulanık göz oluşuyordu → göz bölgesi yalnız ön fotoğraftan.
    eye = np.concatenate([m["left_eye_region"], m["right_eye_region"], m["left_eyeball"], m["right_eyeball"]])
    dy, _ = cKDTree(verts[eye]).query(verts)
    eye_v = np.clip(1.0 - dy / EYE_FALLOFF, 0.0, 1.0)
    eye_w = (eye_v[tri] * bary).sum(1)
    cols, wts = [], []
    segs = segs or [None] * len(images)
    for vi_, (img, R, t, K, seg) in enumerate(zip(images, Rs, ts, Ks, segs)):
        h, w = img.shape[:2]
        Pc = P @ R.T + t
        nc = Nrm @ R.T
        z = Pc[:, 2]
        u = K[0, 0] * Pc[:, 0] / z + K[0, 2]
        v = K[1, 1] * Pc[:, 1] / z + K[1, 2]
        dirn = Pc / np.linalg.norm(Pc, axis=1, keepdims=True)
        cosv = -(nc * dirn).sum(1)
        # görünürlük: düşük çözünürlüklü derinlik haritası
        sc = min(1.0, 640 / max(h, w))
        depth, _, _ = raycast(verts @ R.T + t, f, K, h, w, scale=sc)
        dh, dw = depth.shape
        ui = np.clip(((u + 0.5) * sc - 0.5).round().astype(int), 0, dw - 1)
        vi = np.clip(((v + 0.5) * sc - 0.5).round().astype(int), 0, dh - 1)
        dmin = depth[vi, ui]
        # komşu piksellerin en küçüğü yerine tolerans: kenar texel'leri için 3 mm
        visible = (z <= dmin + 0.003) & np.isfinite(dmin)
        inside = (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        edge = np.minimum.reduce([u, v, w - 1 - u, h - 1 - v]) / (0.03 * max(h, w))
        wgt = np.clip(cosv, 0, 1) ** 3 * visible * inside * np.clip(edge, 0, 1)
        if view_gain is not None:
            wgt = wgt * float(view_gain[vi_])
        if nose_single:
            if vi_ == front_index:
                if bottom_index is not None:
                    wgt = wgt * (1.0 - nose_w * under_w)
            elif vi_ == bottom_index:
                wgt = wgt * (1.0 - nose_w * (1.0 - under_w))
            else:
                wgt = wgt * (1.0 - nose_w)
        elif not (nose_pref[vi_] if nose_pref is not None else vi_ == front_index):   # ön / alttan çekim tam ağırlık
            wgt = wgt * (1.0 - NOSE_SIDE_DAMP * nose_w)
        if ear_ok is not None:
            if not ear_ok[vi_]:
                wgt = wgt * (1.0 - earb_w)
        elif no_ear is not None and no_ear[vi_]:
            wgt = wgt * (1.0 - ear_w)
        if vi_ != front_index:
            wgt = wgt * (1.0 - eye_w)
        if seg is not None:
            # arka plan / kıyafet: maskeyi biraz büyütüp (kenar renk sızması) bu texel'leri at
            bad = np.isin(seg, (0, 4)).astype(np.uint8)
            bad = cv2.dilate(bad, np.ones((7, 7), np.uint8))
            ui2 = np.clip(u.round().astype(int), 0, w - 1); vi2 = np.clip(v.round().astype(int), 0, h - 1)
            wgt = wgt * (bad[vi2, ui2] == 0)
        mapx = u.astype(np.float32).reshape(1, -1)
        mapy = v.astype(np.float32).reshape(1, -1)
        c = np.zeros((n_tex, 3), np.float32)
        # cv2.remap en fazla 32767 genişlik kabul eder → parçalara böl
        CH = 32000
        for s in range(0, n_tex, CH):
            c[s:s + CH] = cv2.remap(img, mapx[:, s:s + CH], mapy[:, s:s + CH], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float32)
        cols.append(c); wts.append(wgt.astype(np.float32))

    # renk eşitleme: ön görüntüye göre
    ref = cols[front_index]
    for i in range(len(cols)):
        if i == front_index:
            continue
        overlap = (wts[i] > 0.15) & (wts[front_index] > 0.15)
        cols[i] = _match_color(cols[i], ref, overlap)

    # burun altı teni: fotoğraftaki gerçek delikler mesh'teki deliklerle birebir örtüşmüyor; deliğin dışına (tene)
    # düşen koyu delik pikselleri "çift delik" izi bırakıyordu → oyuk dışındaki burun altında tenden belirgin koyu
    # renkler alınmaz (yerleri çevre tenle dolar), delik rengi yalnız oyuğun kendisine verilir (_darken_nostrils)
    try:
        _suppress_dark_underside(cols, wts, tri, bary, nose_w, under_w, front_index)
    except Exception:  # noqa: BLE001 — isteğe bağlı iyileştirme
        log.exception("burun altı koyu leke bastırma atlandı")

    # her görüntü için tam boy doku katmanı + ağırlık; sonra çok bantlı karışım
    layers, lw = [], []
    for c, w in zip(cols, wts):
        L = np.zeros((size, size, 3), np.float32); W = np.zeros((size, size), np.float32)
        L[ty, tx] = c; W[ty, tx] = w
        layers.append(_pull_push(L, W > 0)); lw.append(W)
    # burun altı: en iyi görüntü bile çok yatık görüyorsa (fotoğraftaki delik lekesi bulaşır) fotoğraftan alma
    under_full = np.zeros((size, size), bool)
    under_full[ty, tx] = (nose_w > 0.3) & (under_w > 0.3)
    kill = under_full & (np.max(lw, axis=0) < UNDER_MIN_WEIGHT)
    if kill.any():
        for W in lw:
            W[kill] = 0
        log.info("burun altı: %d texel çevre tenle doldurulacak", int(kill.sum()))
    # her texel tek görüntüden (en yüksek ağırlık). Görüntüler arası küçük hizalama farkı (özellikle kulak,
    # saç: landmark'la sabitlenmeyen bölgeler) ağırlıklı karışımda hayalet kopya ("çift kulak") üretiyordu.
    # Geçişleri çok bantlı karışım yumuşatır: alçak frekanslar bulanık maskeyle karışır, ayrıntı tek kaynaktan.
    wstack = np.stack(lw)
    best = wstack.argmax(0)
    wsharp = [((best == i) & (wstack[i] > 0)).astype(np.float32) for i in range(len(lw))]
    total = wstack.sum(0)
    tex = _multiband(layers, wsharp, levels=5)

    covered = total > 1e-3
    filled = _pull_push(tex, covered)
    tex = np.where(covered[..., None], tex, filled)
    if config.NOSTRIL_DARK > 0:
        try:   # isteğe bağlı görsel iyileştirme: hata dokuyu engellemesin
            _darken_nostrils(tex, ty, tx, tri, bary, (nose_w > 0.5) & (total[ty, tx] > 0.3))
        except Exception:  # noqa: BLE001
            log.exception("burun deliği koyulaştırma atlandı")
    # UV adaları arasında kenar taşması (bilinear örnekleme dikiş yapmasın)
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    _log_sources(best, total, ty, tx, (eye_w, ear_w, earb_w * (1 - ear_w), nose_w), names or [str(i) for i in range(len(lw))],
                 debug_prefix)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_texture_coverage.png", (np.clip(total, 0, 1) * 255).astype(np.uint8))
    return tex


SOURCE_COLORS = [(255, 255, 255), (230, 60, 60), (60, 120, 240), (240, 200, 40), (60, 200, 90), (200, 80, 220),
                 (40, 210, 210), (255, 140, 0), (255, 105, 180), (140, 90, 40), (150, 150, 150),
                 (120, 255, 120)]   # RGB; görüntü sırası: fotoğraflar, profil siluet görünümleri, video kareleri


def ear_sources(names: list[str], mode: str) -> list[bool] | None:
    """Kulak bölgesine renk verebilecek görüntüler. Her taraf kendi fotoğrafından; tercih edilen açı o tarafta
    yoksa aynı taraftaki diğer açı, o tarafta hiç yan fotoğraf yoksa ön fotoğraf."""
    if mode not in ("45", "90"):
        return None
    ok = [False] * len(names)
    for side in ("right", "left"):
        own = [i for i, n in enumerate(names) if n.startswith(side)]
        pref = [i for i in own if names[i] == f"{side}{mode}"]
        for i in (pref or own or [i for i, n in enumerate(names) if n == "front"]):
            ok[i] = True
    return ok


def _log_sources(best, total, ty, tx, region_ws, names, debug_prefix):
    """Doğrulama: göz / kulak / burun texel'lerinin rengi hangi fotoğraftan geldi (log + renkli UV haritası)."""
    src = best[ty, tx]
    cov = total[ty, tx] > 1e-3
    out = {}
    for reg, rw in zip(("göz", "kulak", "kulak çevresi", "burun"), region_ws):
        sel = (rw > 0.5) & cov
        if sel.sum() == 0:
            continue
        cnt = np.bincount(src[sel], minlength=len(names))
        out[reg] = {names[i]: f"%{100 * c / sel.sum():.0f}" for i, c in enumerate(cnt) if c}
    log.info("doku kaynağı: %s", out)
    if debug_prefix is not None:
        size = total.shape[0]
        img = np.zeros((size, size, 3), np.uint8)
        for i in range(len(names)):
            sel = (best == i) & (total > 1e-3)
            img[sel] = SOURCE_COLORS[i % len(SOURCE_COLORS)]
        y = 40
        for i, n in enumerate(names):
            cv2.putText(img, n, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, SOURCE_COLORS[i % len(SOURCE_COLORS)], 3)
            y += 45
        cv2.imwrite(f"{debug_prefix}_texture_source.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
