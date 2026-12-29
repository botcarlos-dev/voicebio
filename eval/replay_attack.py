"""Ataque de replay: taxa de aceitação de gravações genuínas vs replays.

Uso: python eval/replay_attack.py --user carlos
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from voicebio import store
from voicebio.cli import default_threshold
from voicebio.embedder import Embedder, cosine


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - a) / d, (c + a) / d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="carlos")
    args = ap.parse_args()

    thr = default_threshold()
    template = store.load_template(args.user)
    emb = Embedder()
    groups = {
        "genuine": sorted(glob.glob("data/own/genuine/*.wav")),
        "replay": sorted(glob.glob("data/own/replay/*.wav")),
    }
    out = {"threshold": thr, "user": args.user}
    for name, files in groups.items():
        scores = np.array([cosine(template, emb.embed_file(f)) for f in files])
        k = int((scores >= thr).sum())
        out[name] = {
            "n": len(files),
            "accepted": k,
            "acceptance_rate": k / len(files),
            "ci95_wilson": wilson(k, len(files)),
            "score_mean": float(scores.mean()),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
        }
        o = out[name]
        print(f"{name:8s} n={o['n']} aceites={k} taxa={o['acceptance_rate']:.0%} "
              f"IC95%[{o['ci95_wilson'][0]:.0%}, {o['ci95_wilson'][1]:.0%}] "
              f"score médio={o['score_mean']:.3f} (min {o['score_min']:.3f}, max {o['score_max']:.3f})")

    Path("results/replay.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
