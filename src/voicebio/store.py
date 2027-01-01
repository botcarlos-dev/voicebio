"""Armazenamento de templates cifrados (AES-256-GCM) e pseudonimizados.

- O ficheiro de cada utilizador chama-se HMAC-SHA256(chave_pseudo, user_id): o disco não
  contém identificadores reais. O user_id é normalizado para minúsculas.
- Duas chaves separadas, ambas com permissões 0600:
  VOICEBIO_KEY_FILE (cifra) e VOICEBIO_PSEUDO_KEY_FILE (pseudónimos).
- O pseudónimo serve de AAD na cifra: trocar ficheiros entre utilizadores falha a decifra.
Formato do .enc: nonce (12 bytes) || ciphertext+tag.
"""
import hashlib
import hmac
import os
import re
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

TEMPLATE_DIR = Path("data/templates")
KEY_PATH = Path(os.environ.get("VOICEBIO_KEY_FILE", "data/keys/master.key"))
PSEUDO_KEY_PATH = Path(os.environ.get("VOICEBIO_PSEUDO_KEY_FILE", "data/keys/pseudo.key"))
NONCE_LEN = 12
_USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_user(user_id: str) -> str:
    if not _USER_RE.match(user_id):
        raise ValueError("user_id inválido (apenas letras, números, '_' e '-', máx. 64)")
    return user_id


def _load_key(path: Path) -> bytes:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(AESGCM.generate_key(bit_length=256))
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError(f"chave inválida em {path}: esperados 32 bytes")
    return key


def pseudonym(user_id: str) -> str:
    _check_user(user_id)
    return hmac.new(_load_key(PSEUDO_KEY_PATH), user_id.lower().encode(), hashlib.sha256).hexdigest()


def _path(pid: str) -> Path:
    return TEMPLATE_DIR / f"{pid}.enc"


def save_template(user_id: str, emb: np.ndarray) -> Path:
    pid = pseudonym(user_id)
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    nonce = os.urandom(NONCE_LEN)
    data = np.asarray(emb, dtype=np.float32).tobytes()
    ct = AESGCM(_load_key(KEY_PATH)).encrypt(nonce, data, pid.encode())
    p = _path(pid)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(nonce + ct)
    os.chmod(tmp, 0o600)
    tmp.replace(p)  # escrita atómica
    return p


def load_template(user_id: str) -> np.ndarray:
    pid = pseudonym(user_id)
    blob = _path(pid).read_bytes()
    nonce, ct = blob[:NONCE_LEN], blob[NONCE_LEN:]
    data = AESGCM(_load_key(KEY_PATH)).decrypt(nonce, ct, pid.encode())  # InvalidTag se adulterado
    return np.frombuffer(data, dtype=np.float32)


def delete_template(user_id: str) -> bool:
    """Apaga o template (direito ao apagamento). Devolve False se não existia."""
    p = _path(pseudonym(user_id))
    if p.exists():
        p.unlink()
        return True
    return False


def list_users() -> list[str]:
    """Devolve pseudónimos (não é possível recuperar os identificadores reais)."""
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.enc"))
