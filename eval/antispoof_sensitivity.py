"""Sensibilidade do threshold do AASIST: custo (rejeição de genuínos) vs. travagem de ataques.

Os thresholds vêm de percentis do áudio genuíno do dev-clean (nunca dos ataques).
"""
import json
from pathlib import Path

import numpy as np

s = np.load("results/antispoof_scores.npz")
rows = []
print(f"{'perc.':>6} {'thr':>7} | {'rej. genuíno test':>17} {'rej. as minhas':>14} | "
      f"{'replay passa':>12} {'TTS passa':>10}")
for pct in (1, 2, 5, 10, 20):
    thr = float(np.percentile(s["bonafide_calib_dev"], pct))
    rej_test = float((s["bonafide_test"] < thr).mean())
    rej_own = float((s["own_genuine"] < thr).mean())
    rep = float((s["attack_replay"] >= thr).mean())
    tts = float((s["attack_tts"] >= thr).mean())
    rows.append({"percentile": pct, "threshold": thr, "genuine_test_rejected": rej_test,
                 "own_genuine_rejected": rej_own, "replay_pass": rep, "tts_pass": tts})
    print(f"{pct:>5}% {thr:>7.2f} | {rej_test:>17.1%} {rej_own:>14.1%} | {rep:>12.0%} {tts:>10.0%}")
Path("results/antispoof_sensitivity.json").write_text(json.dumps(rows, indent=2))
