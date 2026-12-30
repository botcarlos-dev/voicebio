"""Ataque de voz clonada (TTS): taxa de aceitação dos clones.

Uso: python eval/tts_attack.py --user carlos
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from replay_attack import wilson
from voicebio import store
from voicebio.cli import default_threshold
from voicebio.embedder import Embedder, cosine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="carlos")
    args = ap.parse_args()

    thr = default_threshold()
    template = store.load_template(args.user)
    emb = Embedder()
    files = sorted(glob.glob("data/own/tts/t[0-9]*.wav"))
    scores = np.array([cosine(template, emb.embed_file(f)) for f in files])
    k = int((scores >= thr).sum())
    res = {
        "attack": "tts_voice_cloning_xtts_v2",
        "threshold": thr, "user": args.user, "n": len(files), "accepted": k,
        "acceptance_rate": k / len(files), "ci95_wilson": wilson(k, len(files)),
        "score_mean": float(scores.mean()),
        "score_min": float(scores.min()), "score_max": float(scores.max()),
    }
    print(f"tts n={res['n']} aceites={k} taxa={res['acceptance_rate']:.0%} "
          f"IC95%[{res['ci95_wilson'][0]:.0%}, {res['ci95_wilson'][1]:.0%}] "
          f"score médio={res['score_mean']:.3f} (min {res['score_min']:.3f}, max {res['score_max']:.3f})")
    Path("results/tts.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
