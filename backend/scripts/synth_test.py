"""Sentetik FLAME görüntüleri üretir (gerçek yüz yok) — pipeline'ı fotoğrafsız test etmek için."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.flame import get_flame, get_masks  # noqa: E402
from app.render import look_at_cam, shade  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else config.BACKEND_DIR / "data" / "synth")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(seed)
fl = get_flame()
shape = torch.zeros(1, config.N_SHAPE, device=fl.device); shape[0, :20] = torch.randn(20, device=fl.device) * 1.2
v = fl(shape=shape)[0].cpu().numpy()
np.save(out / "gt_verts.npy", v)
m = get_masks()
col = np.tile(np.array([[215, 170, 145]], np.float32), (len(v), 1))
for k in ("left_eyeball", "right_eyeball"):
    col[m[k]] = (60, 50, 45)
col[m["lips"]] = (170, 90, 90)
col[m["scalp"]] = (70, 50, 40)
H, W = 1600, 1200
f = 26 * np.hypot(W, H) / np.hypot(36, 24)
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
for name, yaw in {"front": 0, "right45": 45, "left45": -45, "right90": 90, "left90": -90}.items():
    R, t = look_at_cam(yaw, dist=0.45)
    img, *_ = shade(v @ R.T + t, fl.faces, K, H, W, col, bg=235)
    cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("yazıldı:", out)
