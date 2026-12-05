"""Ortam doğrulama: `python scripts/verify_env.py` -> her satır OK olmalı.

Cihaz önceliği: cuda > mps > cpu. CUDA yoksa uyarı verir ama çıkış kodu
yalnızca bir import gerçekten başarısızsa 1 olur.
"""
from __future__ import annotations

import importlib
import platform
import sys
import time

ok = True


def report(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'OK ' if passed else 'ERR'}] {name:<14} {detail}")


def check_import(mod: str, attr: str = "__version__"):
    try:
        m = importlib.import_module(mod)
        report(mod, True, str(getattr(m, attr, "?")))
        return m
    except Exception as e:  # noqa: BLE001
        report(mod, False, f"{type(e).__name__}: {e}")
        return None


print(f"Python {sys.version.split()[0]} | {platform.platform()}")

torch = check_import("torch")
if torch is not None:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        report("cuda", True, f"{props.name} | {props.total_memory / 2**30:.1f} GB | "
                             f"torch.version.cuda={torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = torch.device("mps")
        report("cuda", True, "CUDA yok, MPS kullanılacak")
    else:
        dev = torch.device("cpu")
        print("[WARN] cuda           CUDA yok, CPU kullanılacak (yavaş)")
    a = torch.randn(2048, 2048, device=dev)
    b = torch.randn(2048, 2048, device=dev)
    (a @ b).sum().item()  # ısınma
    t = time.perf_counter()
    for _ in range(10):
        c = a @ b
    c.sum().item()
    report("matmul", True, f"{dev}: 10x 2048² matmul {1000 * (time.perf_counter() - t):.1f} ms")

check_import("torchvision")
check_import("numpy")
check_import("scipy")
check_import("cv2")
check_import("PIL")
check_import("mediapipe")
check_import("trimesh")
check_import("fastapi")
check_import("uvicorn")
check_import("multipart")

o3d = check_import("open3d")
if o3d is not None:
    try:
        import numpy as np

        mesh = o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh.create_sphere(1.0))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
        rays = o3d.core.Tensor(np.array([[0, 0, 5, 0, 0, -1]], dtype=np.float32))
        hit = scene.cast_rays(rays)["t_hit"].numpy()[0]
        report("o3d raycast", abs(hit - 4.0) < 1e-2, f"t_hit={hit:.3f} (beklenen 4.0)")
    except Exception as e:  # noqa: BLE001
        report("o3d raycast", False, f"{type(e).__name__}: {e}")

try:
    import nvdiffrast.torch as dr  # opsiyonel, NC lisans

    dr.RasterizeCudaContext()
    print("[OK ] nvdiffrast     (opsiyonel) CUDA rasterizer hazır")
except Exception as e:  # noqa: BLE001
    print(f"[--] nvdiffrast     opsiyonel, yok ({type(e).__name__})")

print("\nSONUÇ:", "HEPSİ OK" if ok else "HATA VAR")
sys.exit(0 if ok else 1)
