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

    info = write_glb(OUT_GLB, v, f, vt, ft, texture_png=None)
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
