"""Gera listas de trials (label path1 path2) a partir do LibriSpeech.

label 1 = mesmo orador, 0 = oradores diferentes (do mesmo género).
Os caminhos são relativos a --root.
"""
import argparse
import random
from pathlib import Path


def read_genders(root: Path) -> dict:
    genders = {}
    for line in (root / "SPEAKERS.TXT").read_text().splitlines():
        if not line.strip() or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        genders[parts[0]] = parts[1]
    return genders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/LibriSpeech")
    ap.add_argument("--subset", required=True)
    ap.add_argument("--n", type=int, default=2000, help="pares por classe")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    base = root / args.subset
    files = {
        spk.name: sorted(str(p.relative_to(root)) for p in spk.glob("*/*.flac"))
        for spk in sorted(base.iterdir()) if spk.is_dir()
    }
    genders = read_genders(root)
    spks = sorted(files)
    rng = random.Random(args.seed)

    trials = []
    for _ in range(args.n):  # genuínos
        s = rng.choice(spks)
        a, b = rng.sample(files[s], 2)
        trials.append((1, a, b))
    for _ in range(args.n):  # impostores, mesmo género
        s1 = rng.choice(spks)
        cand = [s for s in spks if s != s1 and genders[s] == genders[s1]]
        s2 = rng.choice(cand)
        trials.append((0, rng.choice(files[s1]), rng.choice(files[s2])))
    rng.shuffle(trials)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{l} {a} {b}\n" for l, a, b in trials))
    n_files = len({f for _, a, b in trials for f in (a, b)})
    print(f"{out}: {len(trials)} trials, {n_files} ficheiros distintos")


if __name__ == "__main__":
    main()
