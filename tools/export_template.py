"""Frontend için FLAME template GLB'si ve statik topoloji dosyasını üretir.

Kullanım:  python3 tools/export_template.py
Çıktılar:
  frontend/public/template/head.glb   - ortalama FLAME kafa (dokusuz, demo için)
  frontend/public/flame/topology.json - topolojiye bağlı (kişiden bağımsız) veriler:
      glb_to_flame, anchors, nose_ids, nose_falloff, mirror_map
  <debug_dir>/anchors_*.png           - anchor kontrol görselleri

topology.json kişiden bağımsızdır: backend her kişi için flame_glb.write_glb ile
aynı topolojide GLB ürettiği sürece frontend bu dosyayı kullanmaya devam eder.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from flame_glb import load_flame_template, split_seams, write_glb  # noqa: E402

FLAME_DIR = os.path.join(ROOT, "assets", "flame")
OUT_GLB = os.path.join(ROOT, "frontend", "public", "template", "head.glb")
OUT_TOPO = os.path.join(ROOT, "frontend", "public", "flame", "topology.json")
DEBUG_DIR = os.environ.get("DEBUG_DIR", os.path.join(ROOT, "debug"))

# FLAME 2023 Open template üzerinde elle doğrulanmış burun anchor'ları (vertex id).
# _l = kişinin solu (+x), _r = kişinin sağı (-x).
ANCHORS = {
    "glabella": 3540,      # alın, kaşlar arası (alın–burun açısı için)
    "labrale_sup": 3543,   # üst dudağın en önü (burun–dudak açısı için)
    "nasion": 3555,        # burun kökü, gözler arası
    "rhinion": 3521,       # sırtın orta noktası (kemer tepesi civarı)
    "pronasale": 3564,     # burun ucu (en önde)
    "columella": 3573,     # delikler arası köprü
    "subnasale": 3507,     # burun-dudak birleşimi
    "alar_l": 1609,        # kanadın en geniş noktası (sol)
    "alar_r": 2745,        # kanadın en geniş noktası (sağ)
    "alar_crease_l": 1611, # kanadın yüze birleştiği yer (sol)
    "alar_crease_r": 2747, # kanadın yüze birleştiği yer (sağ)
}
FALLOFF_RINGS = 3  # burun maskesinin dışında yumuşak geçiş halka sayısı


def mirror_map(v: np.ndarray) -> np.ndarray:
    mv = v * np.array([-1.0, 1.0, 1.0])
    out = np.empty(len(v), dtype=np.int64)
    for s in range(0, len(v), 512):
        d = ((mv[s:s + 512, None, :] - v[None, :, :]) ** 2).sum(-1)
        out[s:s + 512] = d.argmin(1)
    return out


def ring_falloff(f: np.ndarray, core: np.ndarray, n_vert: int, rings: int):
    """Maske içi 1, dışarıdaki her halkada smoothstep ile 0'a iner."""
    adj = [set() for _ in range(n_vert)]
    for a, b, c in f:
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
    dist = {int(i): 0 for i in core}
    frontier = list(dist)
    for r in range(1, rings + 1):
        nxt = []
        for i in frontier:
            for j in adj[i]:
                if j not in dist:
                    dist[j] = r
                    nxt.append(j)
        frontier = nxt
    ids = np.array(sorted(dist), dtype=np.int64)
    t = np.array([dist[i] for i in ids], dtype=np.float64) / (rings + 1)
    w = 1.0 - (3 * t**2 - 2 * t**3)
    return ids, w


def demo_texture(v, f, vt, ft, masks, size=1024, seed=0) -> bytes:
    """Şablon kafa için SAHTE ten dokusu (yalnız geliştirme/demo).

    Vertex renkleri (ten, dudak, kaş, göz, saç) FLAME UV'sine barisentrik
    enterpolasyonla çizilir. Gerçek dokular backend'de fotoğraflardan üretilir.
    Çıktı OBJ konvansiyonunda (satır 0 = v=1), write_glb ile uyumlu.
    """
    import io
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(seed)
    skin = np.array([214, 168, 142], dtype=np.float64)
    col = np.tile(skin, (len(v), 1))

    def blend(ids_or_mask, color, w=1.0):
        w = np.broadcast_to(np.asarray(w, dtype=np.float64), (len(v),)) if np.ndim(w) else w
        if isinstance(ids_or_mask, np.ndarray) and ids_or_mask.dtype == bool:
            m = ids_or_mask.astype(np.float64) * w
        else:
            m = np.zeros(len(v)); m[np.asarray(ids_or_mask)] = 1.0; m = m * w
        col[:] = col * (1 - m[:, None]) + np.asarray(color, dtype=np.float64) * m[:, None]

    # Saç (kafa üstü) ve hafif yanak kızarıklığı
    blend(masks["scalp"], [74, 56, 44], 0.92)
    for s in (1, -1):
        cheek = np.exp(-(((v[:, 0] - s * 0.045) ** 2 + (v[:, 1] + 0.01) ** 2) / (2 * 0.015 ** 2))) * (v[:, 2] > 0)
        blend(np.ones(len(v), bool), [205, 135, 125], 0.35 * cheek)
    # Dudaklar
    blend(masks["lips"], [176, 98, 96], 0.9)
    # Gözler: sklera, iris, göz bebeği
    for key in ("left_eyeball", "right_eyeball"):
        ids = np.asarray(masks[key])
        c = v[ids].mean(0)
        d = v[ids] - c
        cosz = d[:, 2] / (np.linalg.norm(d, axis=1) + 1e-9)
        ec = np.tile([236, 232, 226], (len(ids), 1)).astype(np.float64)
        ec[cosz > 0.90] = [92, 62, 40]
        ec[cosz > 0.975] = [18, 14, 12]
        col[ids] = ec
        # Kaş: göz merkezinin üstünde kavisli bant
        dx = v[:, 0] - c[0]
        browy = c[1] + 0.013 - 18 * dx ** 2
        dist = np.abs(v[:, 1] - browy)
        w = np.clip(1 - dist / 0.0035, 0, 1) * np.clip(1 - np.abs(dx) / 0.022, 0, 1) * (v[:, 2] > 0.02)
        blend(np.ones(len(v), bool), [62, 44, 34], np.clip(w * 1.6, 0, 1))

    # UV'ye barisentrik rasterleştirme
    S = size
    img = np.tile(skin, (S, S, 1)).astype(np.float64)
    uv = np.stack([vt[:, 0] * (S - 1), (1 - vt[:, 1]) * (S - 1)], axis=1)
    for tri_v, tri_t in zip(f, ft):
        p = uv[tri_t]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        P = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
        a, b, c3 = p
        den = (b[1] - c3[1]) * (a[0] - c3[0]) + (c3[0] - b[0]) * (a[1] - c3[1])
        if abs(den) < 1e-12:
            continue
        l1 = ((b[1] - c3[1]) * (P[:, 0] - c3[0]) + (c3[0] - b[0]) * (P[:, 1] - c3[1])) / den
        l2 = ((c3[1] - a[1]) * (P[:, 0] - c3[0]) + (a[0] - c3[0]) * (P[:, 1] - c3[1])) / den
        l3 = 1 - l1 - l2
        inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
        if not inside.any():
            continue
        L = np.stack([l1, l2, l3], 1)[inside]
        rgb = L @ col[tri_v]
        px = np.clip(xs.ravel()[inside], 0, S - 1)
        py = np.clip(ys.ravel()[inside], 0, S - 1)
        img[py, px] = rgb

    img += rng.normal(0, 3.0, img.shape)  # hafif ten dokusu gürültüsü
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def debug_images(v, f, nose_ids, out_dir):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    os.makedirs(out_dir, exist_ok=True)
    nose = set(nose_ids.tolist())
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    views = {
        "front": ((0, 1), np.array([0, 0, -1.0]), (0, -0.005)),
        "right": ((2, 1), np.array([-1.0, 0, 0]), (0.05, -0.005)),
        "bottom": ((0, 2), np.array([0, 1.0, 0]), (0, 0.055)),
    }
    S, scale = 800, 9000
    for name, ((a, b), vd, c) in views.items():
        im = Image.new("RGB", (S, S), "white")
        dr = ImageDraw.Draw(im)
        sgn = -1 if name == "right" else 1  # sağ profilde yüz sağa baksın
        P = lambda p: (sgn * (p[a] - c[0]) * scale + S / 2, S / 2 - (p[b] - c[1]) * scale)
        for t in np.argsort(v[f].mean(1) @ vd):
            sh = fn[t] @ (-vd)
            if sh <= 0:
                continue
            g = int(70 + 170 * sh)
            col = (g, int(g * .8), int(g * .8)) if all(i in nose for i in f[t]) else (g, g, g)
            dr.polygon([P(v[i]) for i in f[t]], fill=col)
        for k, i in ANCHORS.items():
            x, y = P(v[i])
            dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(0, 90, 255))
            dr.text((x + 6, y - 6), k, fill=(0, 0, 160))
        im.save(os.path.join(out_dir, f"anchors_{name}.png"))


def main():
    model, masks, vt, ft = load_flame_template(FLAME_DIR)
    v = np.asarray(model["v_template"], dtype=np.float64)
    f = np.asarray(model["f"], dtype=np.int64)
    nose_ids = np.asarray(masks["nose"], dtype=np.int64)

    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TOPO), exist_ok=True)

    tex = demo_texture(v, f, vt, ft, masks)
    if DEBUG_DIR:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        with open(os.path.join(DEBUG_DIR, "demo_texture.png"), "wb") as fh:
            fh.write(tex)
    info = write_glb(OUT_GLB, v, f, vt, ft, texture_png=tex)
    g2f, _, _ = split_seams(f, ft)
    assert info["glb_to_flame"] == g2f.tolist()

    fall_ids, fall_w = ring_falloff(f, nose_ids, len(v), FALLOFF_RINGS)
    topo = {
        "version": 1,
        "units": "m",
        "flame_vertex_count": int(len(v)),
        "glb_vertex_count": int(len(g2f)),
        "glb_to_flame": g2f.tolist(),
        "anchors": ANCHORS,
        "nose_ids": nose_ids.tolist(),
        "nose_falloff": {"ids": fall_ids.tolist(), "w": np.round(fall_w, 4).tolist()},
        "mirror_map": mirror_map(v).tolist(),
    }
    with open(OUT_TOPO, "w") as fh:
        json.dump(topo, fh, separators=(",", ":"))

    debug_images(v, f, nose_ids, DEBUG_DIR)
    alar_w = np.linalg.norm(v[ANCHORS["alar_l"]] - v[ANCHORS["alar_r"]]) * 1000
    print(f"GLB: {OUT_GLB}  ({len(g2f)} vertex, {len(f)} üçgen)")
    print(f"topology: {OUT_TOPO}")
    print(f"debug: {DEBUG_DIR}/anchors_*.png   | template kanat genişliği: {alar_w:.1f} mm")


if __name__ == "__main__":
    main()
