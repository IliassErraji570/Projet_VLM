"""Fait noter les deux jeux de données par chaque VLM et chaque précision.

Lancer :  python src/run_judge.py                      (tout, reprend là où il s'est arrêté)
          python src/run_judge.py --models qwen --precisions nf4 --limit 32
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from net import ROOT
from vlm import PRECISIONS, VLM, load_image

CONFIG = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
DATASETS = CONFIG["datasets"]


def load_pairs(name):
    cfg = DATASETS[name]
    df = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    if cfg.get("pairs_per_image"):
        # Tirage aléatoire indépendant de la note : la distribution humaine est conservée.
        df = df.sample(frac=1, random_state=CONFIG["seed"]).groupby("image").head(cfg["pairs_per_image"])
    return df.sort_values("id").reset_index(drop=True)


def to_human_scale(name, scale):
    """Ramène la note 1..points du VLM sur l'échelle humaine (AGIQA est notée de 0 à 5)."""
    points = DATASETS[name]["points"]
    low, high = DATASETS[name].get("human_range", [1, points])
    return low + (scale - 1) / (points - 1) * (high - low)


COLUMNS = ["id", "scale", "scale_argmax", "scale_mass", "yesno", "yesno_mass"]


def judge(vlm, df, points, batch_size, blind=False, partial=None):
    """Note tous les couples ; `partial` est un fichier de reprise écrit régulièrement."""
    rows = []
    if partial is not None and partial.exists():
        saved = pd.read_csv(partial)
        n = len(saved) // batch_size * batch_size  # mêmes lots qu'une exécution sans interruption
        if (saved.id[:n].to_numpy() == df.id[:n].to_numpy()).all():
            rows = list(saved[:n].itertuples(index=False, name=None))
    for start in range(len(rows), len(df), batch_size):
        part = df.iloc[start : start + batch_size]
        images = [load_image(ROOT / p) for p in part.path]
        if blind:  # contrôle : image grise de même taille, le juge ne voit que le texte
            images = [Image.new("RGB", im.size, (128, 128, 128)) for im in images]
        texts = part.text.tolist()
        scale, argmax, mass = vlm.score_scale(images, texts, points)
        yes, yes_mass = vlm.score_yesno(images, texts)
        rows += zip(part.id, scale, argmax, mass, yes, yes_mass)
        if partial is not None and (start // batch_size) % 10 == 9:
            tmp = partial.with_suffix(".tmp")
            pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False)
            tmp.replace(partial)
    return pd.DataFrame(rows, columns=COLUMNS)


GPU = torch.cuda.is_available()


def _sync():
    if GPU:
        torch.cuda.synchronize()


def benchmark(vlm, df, points, n):
    """Latence image par image (lot de 1), après échauffement."""
    times = []
    for i, r in enumerate(df.head(n + 3).itertuples()):
        image = load_image(ROOT / r.path)
        _sync()
        t = time.perf_counter()
        vlm.score_scale([image], [r.text], points)
        _sync()
        if i >= 3:
            times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000), float(np.percentile(times, 95) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=CONFIG["models"])
    ap.add_argument("--precisions", nargs="+", default=list(PRECISIONS))
    ap.add_argument("--limit", type=int, help="essai rapide : écrit dans results/smoke/")
    args = ap.parse_args()
    out = ROOT / "results" / ("smoke" if args.limit else "scores")
    out.mkdir(parents=True, exist_ok=True)
    precisions = args.precisions
    if not GPU and set(precisions) - {"bf16"}:
        print("Pas de GPU NVIDIA : les versions 8 bits et 4 bits sont sautées, seule la précision normale est calculée.", flush=True)
        precisions = [p for p in precisions if p == "bf16"]
    n_bench = 5 if args.limit else CONFIG["benchmark_images"]  # essai rapide : latence sur 5 images seulement

    for key in args.models:
        for precision in precisions:
            variants = [False, True] if precision == "bf16" else [False]
            jobs = [(d, b) for d in DATASETS for b in variants]
            path = lambda d, b: out / f"{key}_{precision}{'_blind' if b else ''}_{d}.csv"
            perf_path = out / f"{key}_{precision}_perf.json"
            jobs = [(d, b) for d, b in jobs if args.limit or not path(d, b).exists()]
            if not jobs and perf_path.exists():
                print("déjà fait :", key, precision, flush=True)
                continue
            if GPU:
                torch.cuda.reset_peak_memory_stats()
            vlm = VLM(key, precision)
            weights = torch.cuda.memory_allocated() if GPU else vlm.model.get_memory_footprint()
            perf = {"weights_mb": weights / 1e6, "device": vlm.device}
            first = next(iter(DATASETS))
            med, p95 = benchmark(vlm, load_pairs(first), DATASETS[first]["points"], n_bench)
            peak = torch.cuda.max_memory_allocated() / 1e6 if GPU else None  # pic GPU : sans objet sur processeur
            perf.update(latency_ms_median=med, latency_ms_p95=p95, peak_mb=peak)
            perf_path.write_text(json.dumps(perf, indent=2))
            for d, blind in jobs:
                df = load_pairs(d)
                if args.limit:
                    df = df.head(args.limit)
                t = time.time()
                partial = None if args.limit else path(d, blind).with_suffix(".partial")
                res = judge(vlm, df, DATASETS[d]["points"], CONFIG["batch_size"], blind, partial)
                res.to_csv(path(d, blind), index=False)
                if partial is not None:
                    partial.unlink(missing_ok=True)
                print(f"{key} {precision} {d} {'aveugle ' if blind else ''}: {len(df)} couples en {time.time() - t:.0f} s", flush=True)
            print("  ", {k: round(v, 1) if isinstance(v, float) else v for k, v in perf.items()}, flush=True)
            vlm.close()


if __name__ == "__main__":
    main()
