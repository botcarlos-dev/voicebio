"""Clones novos (held-out): frases e gravação de referência diferentes do conjunto de desenvolvimento.
Correr no venv .venv-tts. Uso: python eval/gen_tts_heldout.py [pt|en]
"""
import sys
from pathlib import Path

import torch
from TTS.api import TTS

REF = "data/own/enroll/e2.wav"
LANG = sys.argv[1] if len(sys.argv) > 1 else "en"

SENTENCES = [
    "The final report must be submitted by the end of the month.",
    "I just arrived at the station and the train has already left.",
    "I ordered a coffee and toast for breakfast.",
    "Biometric technology raises important questions about privacy.",
    "Tonight it is going to rain across most of the country.",
    "I need to confirm my identity to access the service.",
    "The professor explained the concept with a very clear example.",
    "Let's meet at the entrance of the cinema at half past seven.",
    "The company announced a new product during the conference.",
    "I can't open the file because it is password-protected.",
    "The city was quiet during Sunday morning.",
    "I apologize for the delay; there was heavy traffic on the highway.",
    "The results show a significant improvement compared to the previous year.",
    "I put the keys in the kitchen drawer before leaving.",
    "I want to cancel my subscription starting next month.",
    "The team worked the entire weekend to meet the deadline.",
    "It has been many years since I last visited this beach.",
    "The system must reject any unauthorized access attempt.",
    "I would like to know what time the library opens tomorrow.",
    "I sent the document by email this morning.",
]

torch.manual_seed(123)
out = Path("data/own/tts_heldout")
out.mkdir(parents=True, exist_ok=True)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
for i, s in enumerate(SENTENCES, 1):
    p = out / f"h{i:02d}.wav"
    if p.exists():
        continue
    tts.tts_to_file(text=s, speaker_wav=REF, language=LANG, file_path=str(p))
    print(f"{i}/{len(SENTENCES)}", flush=True)
