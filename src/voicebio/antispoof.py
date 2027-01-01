"""Deteção de spoofing com AASIST (clovaai/aasist, MIT), pré-treinado em ASVspoof 2019 LA.

O repositório do AASIST é clonado fora do projeto (variável AASIST_DIR,
por omissão ../third_party/aasist). Score mais alto = áudio genuíno (bonafide).
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

from .audio import load_audio

AASIST_DIR = Path(os.environ.get("AASIST_DIR", "../third_party/aasist")).resolve()
NB_SAMP = 64600  # ~4 s a 16 kHz, tamanho de entrada do modelo


def _fix_length(x: np.ndarray) -> np.ndarray:
    if len(x) >= NB_SAMP:
        return x[:NB_SAMP]
    return np.tile(x, NB_SAMP // len(x) + 1)[:NB_SAMP]


class SpoofDetector:
    def __init__(self):
        conf = json.loads((AASIST_DIR / "config/AASIST.conf").read_text())
        spec = importlib.util.spec_from_file_location("aasist_model", AASIST_DIR / "models/AASIST.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.model = mod.Model(conf["model_config"])
        state = torch.load(AASIST_DIR / "models/weights/AASIST.pth", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def score_file(self, path: str) -> float:
        x = _fix_length(load_audio(path).squeeze(0).numpy())
        _, out = self.model(torch.from_numpy(x).unsqueeze(0))
        return float(out[0, 1])


def default_threshold(percentile: float = 5.0) -> float:
    """Threshold do detetor: percentil dos scores genuínos do dev-clean (fixado antes dos ataques held-out)."""
    scores = np.load("results/antispoof_scores.npz")["bonafide_calib_dev"]
    return float(np.percentile(scores, percentile))
