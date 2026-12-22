"""Compare les notes des VLMs à celles des humains.  Lancer :  python src/evaluate.py"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

from net import ROOT
from run_judge import CONFIG, DATASETS, load_pairs, to_human_scale
from vlm import MODEL_NAMES, PRECISIONS

SCORES = ROOT / "results" / "scores"
TABLES = ROOT / "results" / "tables"


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else np.nan


def cluster_indices(images, n, seed):
    """Bootstrap par image : les couples d'une même image ne sont pas indépendants."""
    groups = [np.flatnonzero(images == i) for i in np.unique(images)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]) for _ in range(n)]


def boot_spearman(x, h, idx):
    return np.array([_corr(rankdata(x[i]), rankdata(h[i])) for i in idx])


def human_ceiling(df):
    """Accord d'un expert avec la moyenne des deux autres, moyenné sur les trois experts."""
    h = df[["h1", "h2", "h3"]].to_numpy(float)
    loo = [spearmanr(h[:, i], np.delete(h, i, 1).mean(1)).statistic for i in range(3)]
    pair = [spearmanr(h[:, i], h[:, j]).statistic for i, j in combinations(range(3), 2)]
    return {"leave_one_out": float(np.mean(loo)), "pairwise": float(np.mean(pair))}


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    rows, diffs, joined, extra = [], [], {}, {}
    for d, cfg in DATASETS.items():
        base = load_pairs(d)
        idx = cluster_indices(base.image.to_numpy(), CONFIG["bootstrap"], CONFIG["seed"])
        human = base.human.to_numpy()
        extra[d] = {"pairs": len(base), "images": int(base.image.nunique()), "human_mean": float(human.mean())}
        if d == "flickr8k_expert":
            extra[d]["human_agreement"] = human_ceiling(base)
        extra[d]["text_length_spearman"] = float(spearmanr(base.text.str.len(), human).statistic)
        boots = {}
        for key in CONFIG["models"]:
            for variant in [*PRECISIONS, "bf16_blind"]:
                s = base[["id"]].merge(pd.read_csv(SCORES / f"{key}_{variant}_{d}.csv"), on="id", validate="1:1")
                assert len(s) == len(base), f"notes manquantes : {key} {variant} {d}"
                joined[key, variant, d] = s
                for method in ("scale", "yesno"):
                    x = s[method].to_numpy()
                    error = to_human_scale(d, x) - human if method == "scale" else np.full(len(x), np.nan)
                    b = boots[key, variant, method] = boot_spearman(x, human, idx)
                    rows.append({
                        "dataset": d, "model": key, "variant": variant, "method": method,
                        "spearman": spearmanr(x, human).statistic,
                        "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5),
                        "kendall": kendalltau(x, human).statistic, "pearson": pearsonr(x, human).statistic,
                        "mae": np.abs(error).mean(),
                        "bias": error.mean(),
                        "valid_mass": s[f"{method}_mass"].mean(),
                    })
        # Différences appariées (mêmes tirages bootstrap) : quantifié - bf16, et bf16 - aveugle.
        for key in CONFIG["models"]:
            for method in ("scale", "yesno"):
                for a, b in [("int8", "bf16"), ("nf4", "bf16"), ("bf16", "bf16_blind")]:
                    delta = boots[key, a, method] - boots[key, b, method]
                    lo, hi = np.nanpercentile(delta, [2.5, 97.5])
                    xa, xb = joined[key, a, d][method], joined[key, b, d][method]
                    point = spearmanr(xa, human).statistic - spearmanr(xb, human).statistic
                    diffs.append({"dataset": d, "model": key, "method": method, "comparison": f"{a} - {b}",
                                  "delta": point, "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0),
                                  "self_agreement": spearmanr(xa, xb).statistic})
        if d == "agiqa":
            gen = []
            for key in CONFIG["models"]:
                s = joined[key, "bf16", d]
                for g, i in base.groupby("generator").groups.items():
                    gen.append({"model": key, "generator": g, "n": len(i), "human": base.human[i].mean(),
                                "scale": to_human_scale(d, s["scale"][i]).mean(), "yesno": s["yesno"][i].mean(),
                                "spearman_yesno": spearmanr(s["yesno"][i], base.human[i]).statistic})
            pd.DataFrame(gen).to_csv(TABLES / "agiqa_by_generator.csv", index=False)
    pd.DataFrame(rows).to_csv(TABLES / "correlations.csv", index=False)
    pd.DataFrame(diffs).to_csv(TABLES / "paired_differences.csv", index=False)
    perf = [{"model": k, "precision": p, **json.loads((SCORES / f"{k}_{p}_perf.json").read_text())}
            for k in CONFIG["models"] for p in PRECISIONS]
    pd.DataFrame(perf).to_csv(TABLES / "performance.csv", index=False)
    (TABLES / "summary.json").write_text(json.dumps(extra, indent=2))
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
    print(pd.DataFrame(perf).round(1).to_string(index=False))
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
