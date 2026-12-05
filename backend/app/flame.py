"""FLAME 2023 Open — saf PyTorch LBS. Topoloji: 5023 vertex, 9976 üçgen."""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

from . import config


def _load_pickle(path):
    class _Stub:  # chumpy gerekirse diye (2023 Open'da yok ama güvenlik için)
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, s):
            self.__dict__.update(s if isinstance(s, dict) else {"_s": s})

    class _U(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("chumpy"):
                return _Stub
            return super().find_class(module, name)

    with open(path, "rb") as f:
        return _U(f, encoding="latin1").load()


def batch_rodrigues(rot: torch.Tensor) -> torch.Tensor:
    """(N,3) axis-angle → (N,3,3)."""
    angle = torch.linalg.norm(rot + 1e-8, dim=1, keepdim=True)
    axis = rot / angle
    c, s = torch.cos(angle)[:, :, None], torch.sin(angle)[:, :, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=1).view(-1, 3, 3)
    eye = torch.eye(3, device=rot.device, dtype=rot.dtype)[None]
    return eye + s * K + (1 - c) * torch.bmm(K, K)


class FLAME(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        d = _load_pickle(config.FLAME_PKL)
        dt = torch.float32
        self.register_buffer("v_template", torch.tensor(np.asarray(d["v_template"]), dtype=dt))
        sd = np.asarray(d["shapedirs"])
        self.register_buffer("shapedirs", torch.tensor(sd[:, :, : config.N_SHAPE], dtype=dt))
        self.register_buffer("exprdirs", torch.tensor(sd[:, :, 300 : 300 + config.N_EXPR], dtype=dt))
        pd = np.asarray(d["posedirs"])  # (5023,3,36)
        self.register_buffer("posedirs", torch.tensor(pd.reshape(-1, pd.shape[-1]).T, dtype=dt))
        self.register_buffer("J_regressor", torch.tensor(np.asarray(d["J_regressor"].todense()), dtype=dt))
        self.register_buffer("lbs_weights", torch.tensor(np.asarray(d["weights"]), dtype=dt))
        parents = np.asarray(d["kintree_table"])[0].astype(np.int64)
        parents[0] = -1
        self.parents = parents.tolist()
        self.faces = np.asarray(d["f"]).astype(np.int64)
        self.register_buffer("faces_t", torch.tensor(self.faces))
        if device is not None:
            self.to(device)

    @property
    def device(self):
        return self.v_template.device

    def forward(self, shape=None, expr=None, pose=None):
        """shape (B,N_SHAPE), expr (B,N_EXPR), pose (B,5,3) [global, neck, jaw, eye_l, eye_r].
        Döner: (B,5023,3) metre, FLAME koordinatı (y yukarı, +z yüzün baktığı yön)."""
        B = 1
        for t in (shape, expr, pose):
            if t is not None:
                B = t.shape[0]
        dev = self.device
        if shape is None:
            shape = torch.zeros(B, config.N_SHAPE, device=dev)
        if expr is None:
            expr = torch.zeros(B, config.N_EXPR, device=dev)
        if pose is None:
            pose = torch.zeros(B, 5, 3, device=dev)

        v = self.v_template[None] + torch.einsum("vcs,bs->bvc", self.shapedirs, shape) \
            + torch.einsum("vcs,bs->bvc", self.exprdirs, expr)
        J = torch.einsum("jv,bvc->bjc", self.J_regressor, v)
        R = batch_rodrigues(pose.reshape(-1, 3)).view(B, -1, 3, 3)
        eye = torch.eye(3, device=dev)
        pose_feat = (R[:, 1:] - eye).reshape(B, -1)
        v = v + (pose_feat @ self.posedirs).view(B, -1, 3)

        # kinematik zincir
        nj = len(self.parents)
        rel_J = J.clone()
        rel_J[:, 1:] = J[:, 1:] - J[:, self.parents[1:]]
        T_local = torch.zeros(B, nj, 4, 4, device=dev)
        T_local[:, :, :3, :3] = R
        T_local[:, :, :3, 3] = rel_J
        T_local[:, :, 3, 3] = 1
        chain = [T_local[:, 0]]
        for i in range(1, nj):
            chain.append(chain[self.parents[i]] @ T_local[:, i])
        T = torch.stack(chain, 1)
        Jh = torch.cat([J, torch.zeros(B, nj, 1, device=dev)], -1)
        tJ = torch.einsum("bjik,bjk->bji", T, Jh)                 # (B,nj,4)
        corr = torch.zeros_like(T)
        corr[:, :, :, 3] = tJ
        T = T - corr
        Tv = torch.einsum("vj,bjik->bvik", self.lbs_weights, T)
        vh = torch.cat([v, torch.ones(B, v.shape[1], 1, device=dev)], -1)
        return torch.einsum("bvik,bvk->bvi", Tv, vh)[..., :3]


@lru_cache(maxsize=1)
def get_flame() -> FLAME:
    return FLAME(device=config.DEVICE)


@lru_cache(maxsize=1)
def get_masks() -> dict[str, np.ndarray]:
    with open(config.FLAME_MASKS, "rb") as f:
        m = pickle.load(f, encoding="latin1")
    return {k: np.asarray(v, dtype=np.int64) for k, v in m.items()}


@lru_cache(maxsize=1)
def get_uv():
    d = np.load(config.FLAME_UV)
    return d["vt"].astype(np.float32), d["ft"].astype(np.int64)
