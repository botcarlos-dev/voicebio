"""CLI de administração local: voicebio enroll|verify|delete|users.

Nota: o CLI mostra o score (é uma ferramenta local de desenvolvimento); a API não.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .embedder import Embedder, cosine
from .store import delete_template, list_users, load_template, save_template

FALLBACK_THRESHOLD = 0.35


def default_threshold() -> float:
    p = Path("results/dev.json")
    if p.exists():
        return json.loads(p.read_text())["eer_threshold"]
    return FALLBACK_THRESHOLD


def main():
    ap = argparse.ArgumentParser(prog="voicebio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enroll", help="registar um utilizador")
    e.add_argument("user")
    e.add_argument("audio", nargs="+")

    v = sub.add_parser("verify", help="verificar uma gravação")
    v.add_argument("user")
    v.add_argument("audio")
    v.add_argument("--threshold", type=float, default=None)

    d = sub.add_parser("delete", help="apagar o template de um utilizador")
    d.add_argument("user")

    sub.add_parser("users", help="listar pseudónimos dos utilizadores registados")

    args = ap.parse_args()

    if args.cmd == "users":
        print("\n".join(list_users()) or "(sem utilizadores)")
        return
    if args.cmd == "delete":
        print("apagado" if delete_template(args.user) else "utilizador não encontrado")
        return

    emb = Embedder()
    if args.cmd == "enroll":
        embs = [emb.embed_file(a) for a in args.audio]
        template = np.mean(embs, axis=0)
        template /= np.linalg.norm(template) + 1e-12
        save_template(args.user, template)
        print(f"Utilizador '{args.user}' registado com {len(embs)} amostra(s).")
    else:
        thr = args.threshold if args.threshold is not None else default_threshold()
        score = cosine(load_template(args.user), emb.embed_file(args.audio))
        print(f"score={score:.4f} threshold={thr:.4f} -> "
              f"{'ACEITE' if score >= thr else 'REJEITADO'}")


if __name__ == "__main__":
    main()
