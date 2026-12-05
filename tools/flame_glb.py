"""FLAME mesh -> GLB yazıcı (yalnız numpy).

Backend ve template script'i AYNI fonksiyonu kullanmalı: GLB vertex sırası yalnız
(f, ft) topolojisine bağlıdır, böylece frontend'deki statik `glb_to_flame` eşlemesi
her kişinin modelinde geçerli kalır.

Koordinatlar: FLAME = glTF (+y yukarı, +z ileri), birim metre.
UV: OBJ/FLAME konvansiyonu (v yukarı, sol-alt orijin) girdi olarak alınır; glTF için
v -> 1 - v çevrilir. Doku PNG'si de OBJ konvansiyonunda (satır 0 = resmin üstü = v=1)
üretilmelidir; yani sıradan bir resim gibi yazılır, ekstra çevirme gerekmez.
"""
from __future__ import annotations

import json
import struct

import numpy as np


def split_seams(f: np.ndarray, ft: np.ndarray):
    """(flame_vid, uv_id) çiftlerine göre vertex'leri böler.

    Dönüş: glb_to_flame (N,), glb_to_uv (N,), faces (F,3) — GLB indeksleriyle.
    Deterministik: sadece f ve ft'ye bağlı.
    """
    f = np.asarray(f, dtype=np.int64)
    ft = np.asarray(ft, dtype=np.int64)
    pairs = np.stack([f.reshape(-1), ft.reshape(-1)], axis=1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.uint32)
    return uniq[:, 0].astype(np.int64), uniq[:, 1].astype(np.int64), faces


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """FLAME topolojisinde (dikişsiz) alan ağırlıklı vertex normalleri."""
    f = np.asarray(f, dtype=np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def _pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def write_glb(
    path: str,
    v: np.ndarray,
    f: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    texture_png: bytes | None = None,
    extras: dict | None = None,
) -> dict:
    """GLB yazar. v: (5023,3) metre, f: (F,3), vt: (U,2), ft: (F,3).

    Dönüş: {"glb_to_flame": [...]} (bilgi amaçlı; frontend statik kopyasını kullanır).
    """
    v = np.asarray(v, dtype=np.float64)
    vt = np.asarray(vt, dtype=np.float64)
    g2f, g2u, faces = split_seams(f, ft)

    pos = v[g2f].astype(np.float32)
    nrm = vertex_normals(v, f)[g2f].astype(np.float32)
    uv = vt[g2u].astype(np.float32).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    idx = faces.reshape(-1).astype(np.uint32)

    chunks = []
    views = []
    offset = 0

    def add_view(data: bytes, target: int | None):
        nonlocal offset
        data = _pad4(data)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        chunks.append(data)
        offset += len(data)
        return len(views) - 1

    vp = add_view(pos.tobytes(), 34962)
    vn = add_view(nrm.tobytes(), 34962)
    vu = add_view(uv.tobytes(), 34962)
    vi = add_view(idx.tobytes(), 34963)

    accessors = [
        {"bufferView": vp, "componentType": 5126, "count": len(pos), "type": "VEC3",
         "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
        {"bufferView": vn, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
        {"bufferView": vu, "componentType": 5126, "count": len(uv), "type": "VEC2"},
        {"bufferView": vi, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
    ]

    material = {
        "name": "skin",
        "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.75},
        "doubleSided": False,
    }
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "hackathon flame_glb.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "head"}],
        "meshes": [{
            "name": "head",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "materials": [material],
        "accessors": accessors,
        "bufferViews": views,
    }
    if texture_png is not None:
        vimg = add_view(texture_png, None)
        gltf["images"] = [{"bufferView": vimg, "mimeType": "image/png"}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        gltf["textures"] = [{"source": 0, "sampler": 0}]
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    else:
        material["pbrMetallicRoughness"]["baseColorFactor"] = [0.86, 0.7, 0.62, 1.0]
    if extras:
        gltf["asset"]["extras"] = extras

    binary = b"".join(chunks)
    gltf["buffers"] = [{"byteLength": len(binary)}]
    js = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(binary), 0x004E4942))
        fh.write(binary)
    return {"glb_to_flame": g2f.tolist()}


def load_flame_template(flame_dir: str):
    """flame2023_Open.pkl + flame_uv.npz + FLAME_masks.pkl yükler (chumpy gerekmez)."""
    import os
    import pickle

    with open(os.path.join(flame_dir, "flame2023_Open.pkl"), "rb") as fh:
        model = pickle.load(fh, encoding="latin1")
    with open(os.path.join(flame_dir, "FLAME_masks.pkl"), "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    uv = np.load(os.path.join(flame_dir, "flame_uv.npz"))
    return model, masks, uv["vt"], uv["ft"]
