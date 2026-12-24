"""Extração de embeddings de voz com ECAPA-TDNN (SpeechBrain, pré-treinado)."""
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from .audio import load_audio

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


class Embedder:
    def __init__(self):
        self.model = EncoderClassifier.from_hparams(
            source=MODEL_SOURCE,
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )

    @torch.no_grad()
    def embed_file(self, path: str) -> np.ndarray:
        wav = load_audio(path)
        emb = self.model.encode_batch(wav).squeeze().cpu().numpy().astype(np.float32)
        return emb / (np.linalg.norm(emb) + 1e-12)  # normalizado (norma 1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
