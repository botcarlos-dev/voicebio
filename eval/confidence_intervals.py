"""Intervalos de confiança (bootstrap, 95%) para EER, FAR, FRR e accuracy.

Usa o threshold do dev (results/dev.json) no ponto de operação.
"""
import json
from pathlib import Path

import numpy as np

from voicebio.metrics import compute_eer, metrics_at

B = 1000
CFG = {"dev": "data/trials/dev_trials.txt", "test": "data/trials/test_trials.txt"}


def load_scores(name: str):
    d = np.load(f"data/cache/{name}_embeddings.npz", allow_pickle=False)
    cache = dict(zip(d["paths"].tolist(), d["embs"]))
    lines = [l.split() for l in Path(CFG[name]).read_text().splitlines() if l.strip()]
    s = np.array([float(np.dot(cache[a], cache[b])) for _, a, b in lines])  # embeddings normalizados
    y = np.array([int(l) for l, _, _ in lines])
    return s, y


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    thr = json.loads(Path("results/dev.json").read_text())["eer_threshold"]
    rng = np.random.default_rng(0)
    summary = {"threshold_from_dev": thr, "bootstrap_iterations": B}

    for name in ("dev", "test"):
        s, y = load_scores(name)
        gen, imp = s[y == 1], s[y == 0]
        eers, fars, frrs, accs = [], [], [], []
        for _ in range(B):
            g = rng.choice(gen, len(gen))
            i = rng.choice(imp, len(imp))
            ss = np.concatenate([g, i])
            yy = np.concatenate([np.ones(len(g), int), np.zeros(len(i), int)])
            eers.append(compute_eer(ss, yy)[0])
            m = metrics_at(ss, yy, thr)
            fars.append(m["FAR"]); frrs.append(m["FRR"]); accs.append(m["accuracy"])
        point = metrics_at(s, y, thr)
        summary[name] = {
            "EER": {"value": compute_eer(s, y)[0], "ci95": ci(eers)},
            "FAR": {"value": point["FAR"], "ci95": ci(fars)},
            "FRR": {"value": point["FRR"], "ci95": ci(frrs)},
            "accuracy": {"value": point["accuracy"], "ci95": ci(accs)},
        }
        print(f"\n[{name}] threshold={thr:.4f}")
        for k, v in summary[name].items():
            print(f"  {k:9s} {v['value']:.2%}  IC95% [{v['ci95'][0]:.2%}, {v['ci95'][1]:.2%}]")

    Path("results/effectiveness_ci.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
