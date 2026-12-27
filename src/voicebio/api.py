"""API REST (FastAPI) de enrolamento e verificação por voz.

Servida por HTTPS (TLS). O áudio recebido é processado num ficheiro temporário
que é apagado de imediato: o áudio bruto nunca fica guardado, só o template cifrado.
"""
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from . import store
from .cli import default_threshold
from .embedder import Embedder, cosine

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB por ficheiro
MAX_ENROLL_FILES = 10
_lock = threading.Lock()  # o modelo é partilhado entre pedidos


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = Embedder()
    app.state.threshold = default_threshold()
    yield


app = FastAPI(title="voicebio", lifespan=lifespan)


def _embed(upload: UploadFile) -> np.ndarray:
    raw = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "ficheiro demasiado grande (máx. 5 MB)")
    fd, path = tempfile.mkstemp(suffix=".audio")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        try:
            with _lock:
                return app.state.embedder.embed_file(path)
        except Exception:
            raise HTTPException(400, "áudio inválido ou formato não suportado")
    finally:
        os.unlink(path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enroll")
def enroll(user_id: str = Form(...), files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= MAX_ENROLL_FILES:
        raise HTTPException(422, f"enviar entre 1 e {MAX_ENROLL_FILES} ficheiros")
    embs = [_embed(f) for f in files]
    template = np.mean(embs, axis=0)
    template /= np.linalg.norm(template) + 1e-12
    try:
        store.save_template(user_id, template)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"user_id": user_id, "samples": len(embs)}


@app.post("/verify")
def verify(user_id: str = Form(...), file: UploadFile = File(...)):
    t0 = time.perf_counter()
    try:
        template = store.load_template(user_id)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except FileNotFoundError:
        raise HTTPException(404, "utilizador não registado")
    except InvalidTag:
        raise HTTPException(500, "template corrompido ou adulterado")
    score = cosine(template, _embed(file))
    return {
        "user_id": user_id,
        "accepted": bool(score >= app.state.threshold),
        "score": round(score, 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
