"""FastAPI uygulaması. Çalıştırma (backend/ içinden): uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, library, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")
POSES = {"front", "right45", "left45", "right90", "left90", "bottom"}


@asynccontextmanager
async def lifespan(_app):
    try:
        pipeline.warmup()
    except Exception:  # noqa: BLE001 — ısınma hatası sunucuyu düşürmesin
        log.exception("ısınma başarısız")
    yield


app = FastAPI(title="3D Burun Simülasyonu", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory=config.OUTPUTS_DIR), name="outputs")


@app.get("/health")
def health():
    return {"ok": True, "device": str(config.DEVICE)}


@app.post("/check")
def check(photo: UploadFile = File(...), pose: str = Form(...)):
    if pose not in POSES:
        raise HTTPException(400, f"pose şunlardan biri olmalı: {sorted(POSES)}")
    try:
        return pipeline.check_photo(photo.file.read(), pose)
    except Exception:  # noqa: BLE001
        log.exception("check")
        return {"ok": False, "warnings": ["Fotoğraf okunamadı. Lütfen başka bir fotoğraf deneyin."], "yaw_deg": None}


@app.post("/reconstruct")
def reconstruct(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    bottom: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
    hair: str | None = Form(None),   # "1" / "0": saç hacmi; yoksa config.HAIR
):
    images = {"front": front.file.read(), "right45": right45.file.read(), "left45": left45.file.read()}
    for name, f in (("right90", right90), ("left90", left90), ("bottom", bottom)):
        if f is not None:
            images[name] = f.file.read()
    vid = None
    if video is not None:
        try:
            vid = (video.file.read(), video.filename)
        except Exception:  # noqa: BLE001 — video isteğe bağlı; okunamazsa fotoğraflarla devam
            log.exception("video yüklemesi okunamadı")
    hair_on = None if hair is None else hair.strip().lower() in ("1", "true", "on", "evet")
    try:
        res = pipeline.reconstruct(images, video=vid, hair=hair_on)
    except pipeline.UserError as e:   # yalnız bilinçli, Türkçe kullanıcı mesajları; iç hatalar (numpy ValueError vb.) 500
        raise HTTPException(422, str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("reconstruct")
        raise HTTPException(500, "Model oluşturulamadı. Lütfen fotoğrafları kontrol edip tekrar deneyin.") from e
    return res


class ModelUpdate(BaseModel):
    name: str | None = None
    edits: dict[str, float] | None = None


_NOT_FOUND = "Model bulunamadı. Silinmiş olabilir."


@app.get("/models")
def models_list():
    return library.list_models()


@app.get("/models/{model_id}")
def models_get(model_id: str):
    m = library.get_model(model_id)
    if m is None:
        raise HTTPException(404, _NOT_FOUND)
    return m


@app.patch("/models/{model_id}")
def models_update(model_id: str, body: ModelUpdate):
    m = library.update_model(model_id, body.name, body.edits)
    if m is None:
        raise HTTPException(404, _NOT_FOUND)
    return m


@app.delete("/models/{model_id}")
def models_delete(model_id: str):
    if not library.delete_model(model_id):
        raise HTTPException(404, _NOT_FOUND)
    return {"ok": True}


_dist = config.REPO_DIR / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
