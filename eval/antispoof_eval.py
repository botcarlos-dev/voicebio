"""Avalia o detetor AASIST contra os ataques (replay e TTS).

Threshold: percentil 1 dos scores de áudio genuíno do dev-clean (sem usar ataques).
"""
import glob
import json
import random
import time
from pathlib import Path

import numpy as np

from voicebio.antispoof import SpoofDetector


def sample_librispeech(name: str, n: int, seed: int):
    d = np.load(f"data/cache/{name}_embeddings.npz", allow_pickle=False)
    paths = sorted(d["paths"].tolist())
    return [f"data/raw/LibriSpeech/{p}" for p in random.Random(seed).sample(paths, n)]


def main():
    det = SpoofDetector()
    groups = {
        "bonafide_calib_dev": sample_librispeech("dev", 300, 1),
        "bonafide_test": sample_librispeech("test", 300, 2),
        "own_genuine": sorted(glob.glob("data/own/genuine/*.wav")),
        "attack_replay": sorted(glob.glob("data/own/replay/*.wav")),
        "attack_tts": sorted(glob.glob("data/own/tts/t[0-9]*.wav")),
    }
    scores, secs = {}, []
    for name, files in groups.items():
        t0 = time.perf_counter()
        scores[name] = np.array([det.score_file(f) for f in files])
        secs.append((time.perf_counter() - t0) / len(files))
        print(f"{name}: {len(files)} ficheiros", flush=True)

    np.savez("results/antispoof_scores.npz", **scores)
    thr = float(np.percentile(scores["bonafide_calib_dev"], 1))
    out = {"threshold": thr, "rule": "percentil 1 dos scores genuinos do dev-clean",
           "seconds_per_file_mean": float(np.mean(secs)), "groups": {}}
    print(f"\nthreshold AASIST = {thr:.3f}  (aceita se score >= threshold)")
    for name, s in scores.items():
        passed = int((s >= thr).sum())
        out["groups"][name] = {"n": len(s), "passed_detector": passed,
                               "pass_rate": passed / len(s),
                               "score_mean": float(s.mean()),
                               "score_min": float(s.min()), "score_max": float(s.max())}
        print(f"{name:20s} n={len(s):3d} passam={passed:3d} ({passed/len(s):.0%}) "
              f"score médio={s.mean():.2f} [min {s.min():.2f}, max {s.max():.2f}]")
    Path("results/antispoof.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
