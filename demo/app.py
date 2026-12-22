"""Démo locale : légende ou score d'une image, avec choix du modèle et de la quantification.

Lancer :  python demo/app.py   puis ouvrir http://127.0.0.1:7860
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import torch

from vlm import MODEL_NAMES, VLM, load_image

PRECISION_LABELS = {"Normale (bf16)": "bf16", "8 bits (int8)": "int8", "4 bits (nf4)": "nf4"}
MODEL_LABELS = {v: k for k, v in MODEL_NAMES.items()}
_current = None


def get_vlm(model_label, precision_label):
    """Un seul modèle en mémoire à la fois ; rechargé seulement si le choix change."""
    global _current
    key, precision = MODEL_LABELS[model_label], PRECISION_LABELS[precision_label]
    if _current is None or (_current.key, _current.precision) != (key, precision):
        if _current is not None:
            _current.close()
            _current = None
        try:
            _current = VLM(key, precision)
        except (RuntimeError, OSError) as e:
            raise gr.Error(str(e))
    return _current


def _footer(vlm, seconds):
    return (f"{MODEL_NAMES[vlm.key]} · {vlm.precision} · {seconds * 1000:.0f} ms · "
            f"mémoire GPU des poids : {torch.cuda.memory_allocated() / 1e9:.2f} Go")


def score(image, text, model_label, precision_label):
    if image is None or not (text or "").strip():
        raise gr.Error("Ajoutez une image et un texte à comparer.")
    vlm = get_vlm(model_label, precision_label)
    img = load_image(image)
    t = time.perf_counter()
    value, _, _ = vlm.score_scale([img], [text.strip()], 5)
    yes, _ = vlm.score_yesno([img], [text.strip()])
    dt = time.perf_counter() - t
    return f"## Note : {value[0]:.2f} / 5\n**P(oui) :** {yes[0]:.1%}\n\n{_footer(vlm, dt)}"


def caption(image, model_label, precision_label):
    if image is None:
        raise gr.Error("Ajoutez d'abord une image.")
    vlm = get_vlm(model_label, precision_label)
    t = time.perf_counter()
    text = vlm.caption(image)
    return f"## Légende\n{text}\n\n{_footer(vlm, time.perf_counter() - t)}"


def examples():
    folder = ROOT / "demo" / "exemples"
    items = json.loads((folder / "exemples.json").read_text(encoding="utf-8"))
    return [[str(folder / e["image"]), e["texte"]] for e in items]


with gr.Blocks(title="Juge VLM léger") as app:
    gr.Markdown("# Juge VLM léger\nCharge une image, puis demande une légende ou un score d'accord avec un texte (en anglais).")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Image")
            text = gr.Textbox(label="Texte ou prompt à comparer", placeholder="a red car parked on the beach")
            model = gr.Radio(list(MODEL_LABELS), value=list(MODEL_LABELS)[0], label="Modèle")
            precision = gr.Radio(list(PRECISION_LABELS), value=list(PRECISION_LABELS)[0], label="Quantification")
            with gr.Row():
                score_btn = gr.Button("Noter", variant="primary")
                caption_btn = gr.Button("Légender")
        output = gr.Markdown("Le résultat s'affichera ici. Le premier calcul charge le modèle.")
    score_btn.click(score, [image, text, model, precision], output, concurrency_id="gpu", concurrency_limit=1)
    caption_btn.click(caption, [image, model, precision], output, concurrency_id="gpu", concurrency_limit=1)
    ex = examples()
    if ex:
        gr.Examples(ex, [image, text], label="Images AGIQA-3K : faible, moyen et fort accord humain")

if __name__ == "__main__":
    # --share : lien public Gradio, utile sur Colab où 127.0.0.1 n'est pas accessible.
    app.launch(server_name="127.0.0.1", server_port=7860, share="--share" in sys.argv, inbrowser="--ouvrir" in sys.argv, allowed_paths=[str(ROOT / "demo" / "exemples")])
