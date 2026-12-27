"""Armazenamento de templates cifrados em repouso (AES-256-GCM).

Formato do ficheiro .enc: nonce (12 bytes) || ciphertext+tag.
O user_id é usado como AAD: trocar ficheiros entre utilizadores falha a decifra.
A chave (32 bytes) fica em VOICEBIO_KEY_FILE (por omissão data/keys/master.key, 0600).
"""
import os
import re
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

TEMPLATE_DIR = Path("data/templates")
KEY_PATH = Path(os.environ.get("VOICEBIO_KEY_FILE", "data/keys/master.key"))
NONCE_LEN = 12
_USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_user(user_id: str) -> str:
    if not _USER_RE.match(user_id):
        raise ValueError("user_id inválido (apenas letras, números, '_' e '-', máx. 64)")
    return user_id


def _get_key() -> bytes:
    if not KEY_PATH.exists():
        KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(KEY_PATH.parent, 0o700)
        fd = os.open(KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(AESGCM.generate_key(bit_length=256))
    key = KEY_PATH.read_bytes()
    if len(key) != 32:
        raise ValueError("chave inválida: esperados 32 bytes")
    return key


def save_template(user_id: str, emb: np.ndarray) -> Path:
    _check_user(user_id)
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    nonce = os.urandom(NONCE_LEN)
    data = np.asarray(emb, dtype=np.float32).tobytes()
    ct = AESGCM(_get_key()).encrypt(nonce, data, user_id.encode())
    p = TEMPLATE_DIR / f"{user_id}.enc"
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(nonce + ct)
    os.chmod(tmp, 0o600)
    tmp.replace(p)  # escrita atómica
    return p


def load_template(user_id: str) -> np.ndarray:
    _check_user(user_id)
    blob = (TEMPLATE_DIR / f"{user_id}.enc").read_bytes()
    nonce, ct = blob[:NONCE_LEN], blob[NONCE_LEN:]
    data = AESGCM(_get_key()).decrypt(nonce, ct, user_id.encode())  # InvalidTag se adulterado
    return np.frombuffer(data, dtype=np.float32)


def list_users() -> list[str]:
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.enc"))
