"""Rasterizer'sız render: Open3D raycast ile derinlik / üçgen id / barycentric."""
from __future__ import annotations

import numpy as np
import open3d as o3d

# FLAME (y yukarı, z ileri) → OpenCV kamera (y aşağı, z ileri, kamera −z'ye bakar) için eksen çevirme
FLIP = np.diag([1.0, -1.0, -1.0])


def make_scene(verts_cam: np.ndarray, faces: np.ndarray) -> o3d.t.geometry.RaycastingScene:
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(verts_cam, dtype=np.float32))
    mesh.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    return scene


def raycast(verts_cam, faces, K, h, w, scale=1.0):
    """Kamera koordinatındaki mesh'i (OpenCV) render eder. scale<1 → düşük çözünürlük.
    Döner: depth (h',w') [inf = boş], prim (h',w') [-1 = boş], uv (h',w',2)."""
    hs, ws = max(1, round(h * scale)), max(1, round(w * scale))
    scene = make_scene(verts_cam, faces)
    ys, xs = np.mgrid[0:hs, 0:ws].astype(np.float32)
    u = (xs + 0.5) / scale - 0.5
    v = (ys + 0.5) / scale - 0.5
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    rays = np.concatenate([np.zeros_like(d), d], -1).reshape(-1, 6)
    r = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = r["t_hit"].numpy().reshape(hs, ws)
    depth = t * d[..., 2]
    prim = r["primitive_ids"].numpy().astype(np.int64).reshape(hs, ws)
    prim[~np.isfinite(t)] = -1
    uv = r["primitive_uvs"].numpy().reshape(hs, ws, 2)
    return depth, prim, uv


def shade(verts_cam, faces, K, h, w, vcolor=None, scale=1.0, bg=255):
    """Basit Lambert gölgeli render (debug ve sentetik test)."""
    depth, prim, uv = raycast(verts_cam, faces, K, h, w, scale)
    tri = verts_cam[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    hit = prim >= 0
    out = np.full(depth.shape + (3,), bg, np.float32)
    nn = n[prim[hit]]
    lam = np.clip(np.abs(nn[:, 2]) * 0.8 + 0.2, 0, 1)
    if vcolor is None:
        col = np.array([200, 160, 140], np.float32)[None].repeat(hit.sum(), 0)
    else:
        b = uv[hit]
        bary = np.stack([1 - b[:, 0] - b[:, 1], b[:, 0], b[:, 1]], 1)
        col = (vcolor[faces[prim[hit]]] * bary[:, :, None]).sum(1)
    out[hit] = col * lam[:, None]
    return out.clip(0, 255).astype(np.uint8), depth, prim, uv


def look_at_cam(yaw_deg: float, dist: float = 0.55, pitch_deg: float = 0.0):
    """Sentetik test için: FLAME kafasını yaw kadar döndürüp kameranın önüne koyan R,t (OpenCV)."""
    a, p = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    R = FLIP @ Rx @ Ry
    t = np.array([0.0, 0.0, dist])
    return R, t
