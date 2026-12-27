"""Armazenamento de templates (embeddings).

NOTA: versão inicial em claro. Segurança: AES-256-GCM. Privacidade: IDs pseudonimizados.
"""
from pathlib import Path

import numpy as np

TEMPLATE_DIR = Path("data/templates")


def save_template(user_id: str, emb: np.ndarray) -> Path:
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    p = TEMPLATE_DIR / f"{user_id}.npy"
    np.save(p, emb)
    return p


def load_template(user_id: str) -> np.ndarray:
    return np.load(TEMPLATE_DIR / f"{user_id}.npy")


def list_users() -> list[str]:
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.npy"))
