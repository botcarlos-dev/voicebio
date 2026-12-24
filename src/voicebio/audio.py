"""Carregamento e normalização de áudio (mono, 16 kHz)."""
import soundfile as sf
import torch
import torchaudio

TARGET_SR = 16000


def load_audio(path: str) -> torch.Tensor:
    """Devolve um tensor (1, T) mono a 16 kHz."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, canais)
    wav = torch.from_numpy(data.mean(axis=1)).unsqueeze(0)      # mono -> (1, T)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    return wav
