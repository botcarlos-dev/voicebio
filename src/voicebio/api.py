"""API REST (FastAPI) de enrolamento e verificação por voz, servida por HTTPS.

- O áudio é processado num ficheiro temporário apagado de imediato (nunca fica guardado).
- Verificação = verificador de voz E detetor de spoofing (AASIST). A resposta só diz
  aceite/rejeitado: sem score nem motivo, para não dar feedback a quem tenta enganar o sistema.
"""
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from . import antispoof, store
from .cli import default_threshold
from .embedder import Embedder, cosine

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ENROLL_FILES = 10
_lock = threading.Lock()  # os modelos são partilhados entre pedidos


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = Embedder()
    app.state.detector = antispoof.SpoofDetector()
    app.state.threshold = default_threshold()
    app.state.spoof_threshold = antispoof.default_threshold()
    yield


app = FastAPI(title="voicebio", lifespan=lifespan)


def _process(upload: UploadFile, spoof_check: bool):
    raw = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "ficheiro demasiado grande (máx. 5 MB)")
    fd, path = tempfile.mkstemp(suffix=".audio")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        try:
            with _lock:
                emb = app.state.embedder.embed_file(path)
                spoof = app.state.detector.score_file(path) if spoof_check else None
        except Exception:
            raise HTTPException(400, "áudio inválido ou formato não suportado")
        return emb, spoof
    finally:
        os.unlink(path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enroll")
def enroll(user_id: str = Form(...), files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= MAX_ENROLL_FILES:
        raise HTTPException(422, f"enviar entre 1 e {MAX_ENROLL_FILES} ficheiros")
    embs = [_process(f, spoof_check=False)[0] for f in files]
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
    emb, spoof = _process(file, spoof_check=True)
    accepted = bool(cosine(template, emb) >= app.state.threshold
                    and spoof >= app.state.spoof_threshold)
    return {"user_id": user_id, "accepted": accepted,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
