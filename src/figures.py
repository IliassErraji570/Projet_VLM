"""Figures du rapport, à partir des tableaux de results/.  Lancer :  python src/figures.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from net import ROOT
from run_judge import CONFIG, load_pairs, to_human_scale
from vlm import MODEL_NAMES, PRECISIONS

TABLES, SCORES, FIGS = (ROOT / "results" / d for d in ("tables", "scores", "figures"))
COLORS = {"qwen": "#257de0", "smolvlm": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
PREC_LABEL = {"bf16": "Normale (bf16)", "int8": "8 bits", "nf4": "4 bits", "bf16_blind": "Aveugle (image grise)"}
DATA_LABEL = {"flickr8k_expert": "Flickr8k-Expert (photos)", "agiqa": "AGIQA-3K (images générées)"}
METHOD_LABEL = {"scale": "Note sur l'échelle", "yesno": "P(oui)"}
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def correlations():
    c = pd.read_csv(TABLES / "correlations.csv")
    agreement = json.loads((TABLES / "summary.json").read_text())["flickr8k_expert"]["human_agreement"]["leave_one_out"]
    order = [*PRECISIONS, "bf16_blind"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6), sharex=True, sharey=True)
    for i, d in enumerate(DATA_LABEL):
        for j, m in enumerate(METHOD_LABEL):
            ax = axes[i, j]
            for k, key in enumerate(CONFIG["models"]):
                s = c[(c.dataset == d) & (c.method == m) & (c.model == key)].set_index("variant").loc[order]
                y = np.arange(len(order)) + (k - 0.5) * 0.3
                ax.hlines(y, s.ci_low, s.ci_high, color=COLORS[key], lw=2)
                ax.scatter(s.spearman, y, s=60, color=COLORS[key], edgecolor="white", lw=1.5, zorder=3, label=MODEL_NAMES[key])
            if d == "flickr8k_expert":
                ax.axvline(agreement, color=MUTED, lw=1.5, ls=(0, (4, 3)))
                ax.text(agreement - 0.01, 3.42, f"Entre experts : {agreement:.2f}".replace(".", ","), ha="right", va="bottom", color=MUTED, fontsize=8.5)
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{DATA_LABEL[d]} · {METHOD_LABEL[m]}", loc="left", fontsize=10)
    axes[0, 0].set_yticks(range(len(order)), [PREC_LABEL[o] for o in order])
    axes[0, 0].set_ylim(3.75, -0.5)
    for ax in axes[1]:
        ax.set_xlabel("Corrélation de Spearman avec les humains (IC 95 %)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncols=2, frameon=False, bbox_to_anchor=(0.1, 1.05))
    fig.tight_layout()
    save(fig, "correlations")


def performance():
    p = pd.read_csv(TABLES / "performance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (col, title, scale) in zip(axes, [("weights_mb", "Mémoire des poids (Mo)", 1), ("peak_mb", "Pic de mémoire GPU (Mo)", 1),
                                              ("latency_ms_median", "Latence médiane par image (ms)", 1)]):
        for k, key in enumerate(CONFIG["models"]):
            s = p[p.model == key].set_index("precision").loc[list(PRECISIONS)][col] * scale
            y = np.arange(3) + (k - 0.5) * 0.34
            ax.barh(y, s, height=0.3, color=COLORS[key], label=MODEL_NAMES[key])
            for yy, v in zip(y, s):
                ax.text(v, yy, f" {v:.0f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_yticks(range(3), [PREC_LABEL[x] for x in PRECISIONS] if ax is axes[0] else [""] * 3)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncols=2, frameon=False, bbox_to_anchor=(0.1, 1.12))
    fig.tight_layout()
    save(fig, "performance")


def distributions():
    """Note du VLM selon la note humaine arrondie : médiane et quartiles."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, d in zip(axes, DATA_LABEL):
        base = load_pairs(d)
        top = CONFIG["datasets"][d]["points"]
        low = CONFIG["datasets"][d].get("human_range", [1, top])[0]
        for k, key in enumerate(CONFIG["models"]):
            s = base.merge(pd.read_csv(SCORES / f"{key}_bf16_{d}.csv"), on="id")
            s["scale"] = to_human_scale(d, s["scale"])
            q = s.groupby(s.human.round())["scale"].quantile([0.25, 0.5, 0.75]).unstack()
            x = q.index + (k - 0.5) * 0.16
            ax.vlines(x, q[0.25], q[0.75], color=COLORS[key], lw=2)
            ax.scatter(x, q[0.5], s=60, color=COLORS[key], edgecolor="white", lw=1.5, zorder=3, label=MODEL_NAMES[key])
        ax.plot([low, top], [low, top], color=MUTED, lw=1.5, ls=(0, (4, 3)))
        ax.text(top, top, "accord parfait ", ha="right", va="bottom", color=MUTED, fontsize=8.5)
        ax.set_xticks(range(low, top + 1)); ax.set_yticks(range(low, top + 1)); ax.set_ylim(low - 0.2, top + 0.3)
        ax.set_xlabel("Note humaine (arrondie)"); ax.set_ylabel("Note du VLM (médiane, quartiles)")
        ax.set_title(DATA_LABEL[d], loc="left", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncols=2, frameon=False, bbox_to_anchor=(0.05, 1.1))
    fig.tight_layout()
    save(fig, "distributions")


def gallery(best_model):
    """Plus grands désaccords (deux sens) et accords, note humaine ramenée entre 0 et 1.

    La galerie Flickr8k reste locale : ces photos de personnes ne sont pas à redistribuer.
    """
    for d in DATA_LABEL:
        s = load_pairs(d).merge(pd.read_csv(SCORES / f"{best_model}_bf16_{d}.csv"), on="id")
        gap = s.yesno - (s.human - s.human.min()) / (s.human.max() - s.human.min())
        s["gap"] = gap
        ranked = s.sort_values("gap").drop_duplicates("image")
        agree = s[(s.human >= s.human.quantile(0.9)) & (gap.abs() < 0.05)].drop_duplicates("image").head(2)
        groups = [("Accord", agree), ("VLM trop indulgent", ranked.tail(2)), ("VLM trop sévère", ranked.head(2))]
        fig, axes = plt.subplots(1, 6, figsize=(13, 3.6))
        for ax in axes:
            ax.axis("off")
        for ax, (title, r) in zip(axes, [(t, r) for t, g in groups for r in g.itertuples()]):
            ax.imshow(Image.open(ROOT / r.path).convert("RGB"))
            words, lines = r.text.split(), [""]
            for w in words:
                if len(lines[-1]) + len(w) > 27:
                    lines.append("")
                lines[-1] += w + " "
            if len(lines) > 4:
                lines = lines[:4]; lines[-1] = lines[-1].rstrip() + "…"
            ax.set_title(f"{title}\nhumain {r.human:.2f} · P(oui) {r.yesno:.2f}", fontsize=9, loc="left")
            ax.text(0, -0.04, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=8, color=MUTED, parse_math=False)
        save(fig, f"gallery_{d}")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    correlations(); performance(); distributions()
    c = pd.read_csv(TABLES / "correlations.csv")
    best = c[(c.variant == "bf16") & (c.method == "yesno")].groupby("model").spearman.mean().idxmax()
    gallery(best)
    print("Figures écrites dans results/figures", "| exemples :", best)
