"""Démo : un petit VLM juge si une image correspond à un texte, avec choix du modèle et de la quantification.

Lancer :  python demo/app.py   puis ouvrir http://127.0.0.1:7860
Options : --ouvrir (ouvre le navigateur), --share (lien public Gradio, pour Colab).
"""
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import torch

from vlm import MODEL_NAMES, VLM, load_image

PRECISION_LABELS = {"Normale (16 bits)": "bf16", "8 bits (int8)": "int8", "4 bits (nf4)": "nf4"}
PRECISION_NAMES = {v: k for k, v in PRECISION_LABELS.items()}
MODEL_LABELS = {v: k for k, v in MODEL_NAMES.items()}
MAX_LOADED = 2  # deux modèles en mémoire au plus : Qwen normal + Qwen 4 bits tiennent dans 4 Go
_cache = OrderedDict()


def get_vlm(key, precision):
    """Garde les derniers modèles chargés : passer de 16 bits à 4 bits ne recharge rien."""
    if (key, precision) in _cache:
        _cache.move_to_end((key, precision))
        return _cache[key, precision]
    while len(_cache) >= MAX_LOADED:
        _, old = _cache.popitem(last=False)
        old.close()
    try:
        vlm = VLM(key, precision)
    except (RuntimeError, OSError) as e:
        raise gr.Error(str(e))
    vlm.weights_mb = vlm.model.get_memory_footprint() / 1e6
    _cache[key, precision] = vlm
    return vlm


def _check(image, text):
    if image is None:
        raise gr.Error("Ajoutez une image.")
    if not (text or "").strip():
        raise gr.Error("Écrivez un texte à comparer, en anglais.")
    return load_image(image), text.strip()


def _judge(vlm, img, text):
    t = time.perf_counter()
    yes, _ = vlm.score_yesno([img], [text])
    note, _, _ = vlm.score_scale([img], [text], 5)
    return yes[0], note[0], (time.perf_counter() - t) * 1000


def _verdict(p):
    if p >= 0.7:
        return "✅ L'image correspond au texte"
    if p <= 0.3:
        return "❌ L'image ne correspond pas au texte"
    return "⚠️ Correspondance incertaine"


def judge(image, text, model_label, precision_label):
    img, text = _check(image, text)
    vlm = get_vlm(MODEL_LABELS[model_label], PRECISION_LABELS[precision_label])
    p, note, ms = _judge(vlm, img, text)
    details = (
        f"## {_verdict(p)}\n"
        f"| P(oui) | Note de 1 à 5 | Mémoire des poids | Temps |\n|---|---|---|---|\n"
        f"| **{p:.1%}** | {note:.2f} | {vlm.weights_mb:.0f} Mo | {ms:.0f} ms |\n\n"
        f"<small>{model_label} · {precision_label}. P(oui) est la mesure la plus fiable : "
        f"la note chiffrée est souvent trop généreuse.</small>"
    )
    return {"Correspond": p, "Ne correspond pas": 1 - p}, details


def compare(image, text, model_label, with_int8, progress=gr.Progress()):
    img, text = _check(image, text)
    key = MODEL_LABELS[model_label]
    precisions = ["bf16", "int8", "nf4"] if with_int8 else ["bf16", "nf4"]
    rows = []
    for i, precision in enumerate(precisions):
        progress(i / len(precisions), desc=f"{PRECISION_NAMES[precision]}…")
        vlm = get_vlm(key, precision)
        p, note, ms = _judge(vlm, img, text)
        rows.append([PRECISION_NAMES[precision], round(p * 100, 1), round(note, 2), round(vlm.weights_mb), round(ms)])
    ref, q4 = rows[0], rows[-1]
    summary = (
        f"**4 bits par rapport à la précision normale :** mémoire {q4[3] / ref[3] - 1:+.0%}, "
        f"P(oui) {q4[1] - ref[1]:+.1f} point(s).\n\n"
        "<small>Sur les 2 000 couples du projet, Qwen en 4 bits garde le même accord avec les humains "
        "(Spearman 0,65 contre 0,64) avec deux fois moins de mémoire. SmolVLM, plus petit, résiste moins bien.</small>"
    )
    return rows, summary


def caption(image, model_label, precision_label):
    if image is None:
        raise gr.Error("Ajoutez une image.")
    vlm = get_vlm(MODEL_LABELS[model_label], PRECISION_LABELS[precision_label])
    t = time.perf_counter()
    text = vlm.caption(image)
    ms = (time.perf_counter() - t) * 1000
    return f"### {text}\n\n<small>{model_label} · {precision_label} · {ms:.0f} ms</small>"


def examples():
    folder = ROOT / "demo" / "exemples"
    items = json.loads((folder / "exemples.json").read_text(encoding="utf-8"))
    return [[str(folder / e["image"]), e["texte"]] for e in items]


ABOUT = """
### Méthode
1. Le modèle reçoit l'image et la question : *Does this image show "…"? Answer with only yes or no.*
2. On lit la probabilité du prochain mot : **P(oui)** est le score. Aucun texte n'est généré, le calcul est déterministe.
3. Sur 2 000 couples déjà notés par des humains (Flickr8k-Expert et AGIQA-3K), on compare les classements
   avec la **corrélation de Spearman** (1 = même ordre que les humains, 0 = aucun lien).

### Résultats (question oui/non)
| Modèle | Précision | Photos | Images générées | Mémoire |
|---|---|---|---|---|
| Qwen3.5-0.8B | normale | 0,64 | 0,65 | 1 706 Mo |
| Qwen3.5-0.8B | **4 bits** | **0,65** | **0,66** | **868 Mo** |
| SmolVLM-256M | normale | 0,56 | 0,60 | 522 Mo |
| SmolVLM-256M | 4 bits | 0,50 | 0,39 | 237 Mo |

Repère : accord entre experts humains = 0,82. Avec une image grise, la corrélation tombe à 0 : le modèle regarde vraiment l'image.

**Limite :** un premier filtre utile, pas un juge final. Textes en anglais uniquement.
"""

with gr.Blocks(title="Juge VLM léger") as app:
    gr.Markdown(
        "# Juge VLM léger\n"
        "Un petit modèle vision-langage dit si une image correspond à un texte, en local, avec moins de 1 Go de mémoire."
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            image = gr.Image(type="pil", label="Image", height=320)
            text = gr.Textbox(label="Texte à vérifier (en anglais)", placeholder="a red car parked on the beach")
            model = gr.Radio(list(MODEL_LABELS), value=list(MODEL_LABELS)[0], label="Modèle")
            gr.Examples(examples(), [image, text], label="Exemples AGIQA-3K : accord humain faible, moyen et fort")
        with gr.Column(scale=6):
            with gr.Tab("Juger"):
                precision = gr.Radio(list(PRECISION_LABELS), value=list(PRECISION_LABELS)[0], label="Quantification")
                judge_btn = gr.Button("Juger", variant="primary")
                label = gr.Label(num_top_classes=2, label="Le modèle répond")
                details = gr.Markdown()
            with gr.Tab("Comparer les précisions"):
                gr.Markdown("Le même couple image-texte est jugé en précision normale et en 4 bits.")
                with_int8 = gr.Checkbox(label="Inclure le 8 bits (3 à 4 fois plus lent)", value=False)
                compare_btn = gr.Button("Comparer", variant="primary")
                table = gr.Dataframe(
                    headers=["Précision", "P(oui) %", "Note /5", "Mémoire (Mo)", "Temps (ms)"],
                    datatype=["str", "number", "number", "number", "number"], interactive=False,
                )
                summary = gr.Markdown()
            with gr.Tab("Légender"):
                gr.Markdown("Le modèle décrit l'image en une phrase, avec la quantification choisie dans l'onglet *Juger*.")
                caption_btn = gr.Button("Légender", variant="primary")
                caption_out = gr.Markdown()
            with gr.Tab("À propos"):
                gr.Markdown(ABOUT)
    gr.Markdown("<small>Le premier calcul charge le modèle et prend plus de temps. Tout s'exécute en local : aucune image n'est envoyée en ligne.</small>")

    judge_btn.click(judge, [image, text, model, precision], [label, details], concurrency_id="gpu", concurrency_limit=1)
    text.submit(judge, [image, text, model, precision], [label, details], concurrency_id="gpu", concurrency_limit=1)
    compare_btn.click(compare, [image, text, model, with_int8], [table, summary], concurrency_id="gpu", concurrency_limit=1)
    caption_btn.click(caption, [image, model, precision], caption_out, concurrency_id="gpu", concurrency_limit=1)

if __name__ == "__main__":
    # --share : lien public Gradio, utile sur Colab où 127.0.0.1 n'est pas accessible.
    app.launch(
        server_name="127.0.0.1", server_port=7860, share="--share" in sys.argv, inbrowser="--ouvrir" in sys.argv,
        allowed_paths=[str(ROOT / "demo" / "exemples")], theme=gr.themes.Soft(),
    )
