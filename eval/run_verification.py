"""Avaliação de eficácia em verificação 1:1 (FAR, FRR, accuracy, EER, ROC)."""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voicebio.embedder import Embedder, cosine
from voicebio.metrics import compute_eer, far_frr_curve, metrics_at


def load_cache(p: Path) -> dict:
    if p.exists():
        d = np.load(p, allow_pickle=False)
        return dict(zip(d["paths"].tolist(), d["embs"]))
    return {}


def save_cache(p: Path, cache: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted(cache)
    np.savez(p, paths=np.array(paths), embs=np.stack([cache[k] for k in paths]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True)
    ap.add_argument("--root", default="data/raw/LibriSpeech")
    ap.add_argument("--name", required=True, help="nome da avaliação (dev, test, ...)")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--threshold-from", default=None,
                    help="JSON de uma avaliação anterior; usa o seu threshold do EER")
    args = ap.parse_args()

    lines = [l.split() for l in Path(args.trials).read_text().splitlines() if l.strip()]
    if args.max_trials:
        lines = lines[: args.max_trials]  # o ficheiro já está baralhado

    cache_path = Path("data/cache") / f"{args.name}_embeddings.npz"
    cache = load_cache(cache_path)
    needed = sorted({f for _, a, b in lines for f in (a, b)})
    todo = [f for f in needed if f not in cache]
    print(f"{len(lines)} trials, {len(needed)} ficheiros, {len(todo)} por calcular")

    emb = Embedder()
    sec_per_file = None
    if todo:
        t0 = time.perf_counter()
        for i, f in enumerate(todo, 1):
            cache[f] = emb.embed_file(str(Path(args.root) / f))
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}")
                save_cache(cache_path, cache)
        sec_per_file = (time.perf_counter() - t0) / len(todo)
        save_cache(cache_path, cache)
        print(f"extração: {sec_per_file:.3f} s/ficheiro (inclui leitura do HDD)")

    scores = np.array([cosine(cache[a], cache[b]) for _, a, b in lines])
    labels = np.array([int(l) for l, _, _ in lines])

    eer, eer_thr = compute_eer(scores, labels)
    res = {"name": args.name, "n_trials": len(labels),
           "n_genuine": int(labels.sum()), "n_impostor": int((1 - labels).sum()),
           "EER": eer, "eer_threshold": eer_thr}
    if sec_per_file is not None:
        res["embed_seconds_per_file"] = sec_per_file

    if args.threshold_from:
        thr = json.loads(Path(args.threshold_from).read_text())["eer_threshold"]
        res["threshold_source"] = args.threshold_from
    else:
        thr = eer_thr
        res["threshold_source"] = "own EER"
    res["operating_point"] = metrics_at(scores, labels, thr)

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    _, far, frr = far_frr_curve(scores, labels)
    plt.figure()
    plt.plot(far, 1 - frr)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FAR"); plt.ylabel("TAR (1 - FRR)")
    plt.title(f"ROC ({args.name}) EER={eer:.2%}"); plt.grid(True)
    plt.savefig(out / f"{args.name}_roc.png", dpi=150)

    plt.figure()
    plt.hist(scores[labels == 1], bins=50, alpha=0.6, label="genuínos")
    plt.hist(scores[labels == 0], bins=50, alpha=0.6, label="impostores")
    plt.axvline(thr, color="k", linestyle="--", label=f"threshold={thr:.3f}")
    plt.xlabel("score (cosseno)"); plt.ylabel("nº de trials"); plt.legend()
    plt.title(f"Distribuição de scores ({args.name})")
    plt.savefig(out / f"{args.name}_hist.png", dpi=150)


if __name__ == "__main__":
    main()
