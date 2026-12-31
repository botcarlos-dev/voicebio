"""Validação held-out: sistema combinado (verificador + AASIST) contra clones novos.

O threshold do detetor é o percentil 5 dos scores genuínos do dev-clean,
fixado ANTES de ver estes resultados (ver docs/diary.md).
"""
import glob
import json
from pathlib import Path

import numpy as np

from replay_attack import wilson
from voicebio import store
from voicebio.antispoof import SpoofDetector
from voicebio.cli import default_threshold
from voicebio.embedder import Embedder, cosine

PCT = 5

saved = np.load("results/antispoof_scores.npz")
det_thr = float(np.percentile(saved["bonafide_calib_dev"], PCT))
ver_thr = default_threshold()
template = store.load_template("carlos")

files = sorted(glob.glob("data/own/tts_heldout/h[0-9]*.wav"))
emb, det = Embedder(), SpoofDetector()
ver = np.array([cosine(template, emb.embed_file(f)) for f in files])
spoof = np.array([det.score_file(f) for f in files])

ver_ok = ver >= ver_thr
det_ok = spoof >= det_thr
both = ver_ok & det_ok
n = len(files)

def rate(k):
    return {"count": int(k), "rate": k / n, "ci95_wilson": wilson(int(k), n)}

res = {
    "n": n, "verifier_threshold": ver_thr, "detector_threshold": det_thr,
    "detector_percentile_from_dev_bonafide": PCT,
    "verifier_accepts": rate(ver_ok.sum()),
    "detector_passes": rate(det_ok.sum()),
    "attack_success_combined": rate(both.sum()),
    "verifier_score": [float(ver.min()), float(ver.mean()), float(ver.max())],
    "detector_score": [float(spoof.min()), float(spoof.mean()), float(spoof.max())],
    "reference_dev_clones_detector_pass_same_threshold": rate_dev if (rate_dev := float((saved["attack_tts"] >= det_thr).mean())) is not None else None,
}
Path("results/heldout.json").write_text(json.dumps(res, indent=2))

print(f"threshold verificador={ver_thr:.3f}  detetor={det_thr:.3f} (percentil {PCT} do dev)")
print(f"n={n}")
for k in ("verifier_accepts", "detector_passes", "attack_success_combined"):
    r = res[k]
    print(f"{k:25s} {r['count']:2d}/{n} ({r['rate']:.0%}) IC95%[{r['ci95_wilson'][0]:.0%}, {r['ci95_wilson'][1]:.0%}]")
print(f"scores verificador min/média/max: {ver.min():.3f} / {ver.mean():.3f} / {ver.max():.3f}")
print(f"scores detetor     min/média/max: {spoof.min():.2f} / {spoof.mean():.2f} / {spoof.max():.2f}")
print(f"(referência) clones de desenvolvimento que passam o detetor a este threshold: {res['reference_dev_clones_detector_pass_same_threshold']:.0%}")
