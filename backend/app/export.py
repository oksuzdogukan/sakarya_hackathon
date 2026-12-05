"""Dokulu GLB çıktısı. İlk 5023 vertex FLAME sırasıyla birebir aynıdır; UV dikişleri için gereken
kopyalar (95 adet, hiçbiri burun/yüzde değil) sona eklenir ve meta.seam_duplicates ile bildirilir."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh
from PIL import Image

from .flame import get_flame, get_uv
from .texture import vertex_normals


@lru_cache(maxsize=1)
def glb_layout():
    """Döner: glb_to_flame (M,), uv (M,2) [OBJ kuralı, v yukarı], faces (F,3) GLB indeksleri."""
    f = get_flame().faces
    vt, ft = get_uv()
    n = int(f.max()) + 1
    first_vt = np.full(n, -1, np.int64)
    extra: dict[tuple[int, int], int] = {}
    glb_to_flame = list(range(n))
    uv_idx = [0] * n
    faces = np.zeros_like(f)
    for i in range(f.shape[0]):
        for k in range(3):
            v, t = int(f[i, k]), int(ft[i, k])
            if first_vt[v] < 0:
                first_vt[v] = t; uv_idx[v] = t
            if first_vt[v] == t:
                faces[i, k] = v
            else:
                key = (v, t)
                if key not in extra:
                    extra[key] = len(glb_to_flame)
                    glb_to_flame.append(v); uv_idx.append(t)
                faces[i, k] = extra[key]
    return np.array(glb_to_flame), vt[np.array(uv_idx)], faces


def write_glb(path, verts: np.ndarray, texture_rgb: np.ndarray):
    g2f, uv, faces = glb_layout()
    f = get_flame().faces
    vn = vertex_normals(verts, f)[g2f]
    V = verts[g2f]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture_rgb), metallicFactor=0.0, roughnessFactor=0.85,
        doubleSided=False,
    )
    mesh = trimesh.Trimesh(vertices=V, faces=faces, vertex_normals=vn, process=False, validate=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    mesh.export(path, file_type="glb")


def seam_duplicates() -> list[list[int]]:
    g2f, _, _ = glb_layout()
    n = int(get_flame().faces.max()) + 1
    return [[i, int(g2f[i])] for i in range(n, len(g2f))]
