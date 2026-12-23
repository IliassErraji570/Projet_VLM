"""Démo : un petit VLM vérifie si une image correspond à une description, avec choix du modèle et de la quantification.

Lancer :  python demo/app.py   puis ouvrir http://127.0.0.1:7860
Options : --ouvrir (ouvre le navigateur), --share (lien public Gradio, pour Colab).
"""
import html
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

PRECISION_LABELS = {"Normale (16 bits)": "bf16", "8 bits": "int8", "4 bits": "nf4"}
PRECISION_NAMES = {v: k for k, v in PRECISION_LABELS.items()}
MODEL_LABELS = {v: k for k, v in MODEL_NAMES.items()}
MAX_LOADED = 2  # deux modèles en mémoire au plus : Qwen normal + Qwen 4 bits tiennent dans 4 Go
_cache = OrderedDict()

GREEN, AMBER, RED = "#15803d", "#b45309", "#b91c1c"


# ---------- Modèles ----------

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
        raise gr.Error("Écrivez une description en anglais.")
    return load_image(image), text.strip()


def _judge(vlm, img, text):
    t = time.perf_counter()
    yes, _ = vlm.score_yesno([img], [text])
    note, _, _ = vlm.score_scale([img], [text], 5)
    return yes[0], note[0], time.perf_counter() - t


# ---------- Mise en forme ----------

def fr(x, digits=1):
    """Nombre au format français : virgule décimale, espace pour les milliers."""
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def _verdict(p):
    if p >= 0.7:
        return "L'image correspond à la description", GREEN
    if p <= 0.3:
        return "L'image ne correspond pas à la description", RED
    return "Correspondance incertaine", AMBER


def _seconds(s):
    return f"{fr(s * 1000, 0)} ms" if s < 1 else f"{fr(s, 1)} s"


EMPTY = (
    '<div class="card empty">Choisissez une image et écrivez une description en anglais, '
    "puis cliquez sur <b>Évaluer</b>.<br>Le premier calcul charge le modèle et prend plus de temps.</div>"
)
EMPTY_COMPARE = (
    '<div class="card empty">Le même couple image-description est évalué dans chaque précision, '
    "pour montrer ce que change la compression du modèle.</div>"
)


def judge(image, text, model_label, precision_label):
    img, text = _check(image, text)
    vlm = get_vlm(MODEL_LABELS[model_label], PRECISION_LABELS[precision_label])
    p, note, seconds = _judge(vlm, img, text)
    verdict, color = _verdict(p)
    return f"""
<div class="card">
  <div class="verdict" style="color:{color}">{verdict}</div>
  <div class="score">{fr(p * 100)} %</div>
  <div class="caption">Probabilité que le modèle réponde « oui »</div>
  <div class="bar"><div style="width:{p * 100:.1f}%;background:{color}"></div></div>
  <div class="metrics">
    <div><span>Note de 1 à 5</span><b>{fr(note, 2)}</b></div>
    <div><span>Mémoire du modèle</span><b>{fr(vlm.weights_mb, 0)} Mo</b></div>
    <div><span>Temps de calcul</span><b>{_seconds(seconds)}</b></div>
  </div>
  <div class="foot">{html.escape(model_label)}, précision {html.escape(precision_label.lower())}.
  La probabilité de « oui » est la mesure la plus fiable : la note de 1 à 5 est souvent trop généreuse.</div>
</div>"""


def compare(image, text, model_label, with_int8, progress=gr.Progress()):
    img, text = _check(image, text)
    if not torch.cuda.is_available():
        raise gr.Error("La comparaison des précisions demande une carte NVIDIA : sans elle, seule la précision normale fonctionne.")
    key = MODEL_LABELS[model_label]
    precisions = ["bf16", "int8", "nf4"] if with_int8 else ["bf16", "nf4"]
    rows = []
    for i, precision in enumerate(precisions):
        progress(i / len(precisions), desc=f"Précision {PRECISION_NAMES[precision].lower()}")
        vlm = get_vlm(key, precision)
        p, note, seconds = _judge(vlm, img, text)
        rows.append((precision, p, note, vlm.weights_mb, seconds))

    body = ""
    for precision, p, note, mb, seconds in rows:
        _, color = _verdict(p)
        body += f"""
    <tr>
      <td>{PRECISION_NAMES[precision]}</td>
      <td><div class="cell-bar"><div style="width:{p * 100:.1f}%;background:{color}"></div></div>{fr(p * 100)} %</td>
      <td>{fr(note, 2)}</td><td>{fr(mb, 0)} Mo</td><td>{_seconds(seconds)}</td>
    </tr>"""
    ref, q4 = rows[0], rows[-1]
    gain = 1 - q4[3] / ref[3]
    delta = (q4[1] - ref[1]) * 100
    return f"""
<div class="card">
  <table class="compare">
    <thead><tr><th>Précision</th><th>Probabilité de « oui »</th><th>Note /5</th><th>Mémoire</th><th>Temps</th></tr></thead>
    <tbody>{body}</tbody>
  </table>
  <div class="summary">En 4 bits, le modèle occupe <b>{fr(gain * 100, 0)} % de mémoire en moins</b>,
  et la probabilité de « oui » varie de <b>{fr(delta)} point{"s" if abs(delta) >= 2 else ""}</b>.</div>
  <div class="foot">Sur les 2 000 couples du projet, Qwen en 4 bits garde le même accord avec les humains
  (corrélation de Spearman de 0,65 contre 0,64). SmolVLM, plus petit, résiste moins bien à la compression.</div>
</div>"""


EMPTY_CAPTION = (
    '<div class="card empty">Le modèle décrit l’image en une phrase, sans description fournie, '
    "avec le modèle et la précision choisis à gauche.</div>"
)


def describe(image, model_label, precision_label):
    if image is None:
        raise gr.Error("Ajoutez une image.")
    vlm = get_vlm(MODEL_LABELS[model_label], PRECISION_LABELS[precision_label])
    t = time.perf_counter()
    text = vlm.caption(image)
    seconds = time.perf_counter() - t
    return f"""
<div class="card">
  <div class="caption">Ce que le modèle voit</div>
  <div class="described">{html.escape(text)}</div>
  <div class="foot">{html.escape(model_label)}, précision {html.escape(precision_label.lower())},
  {fr(vlm.weights_mb, 0)} Mo, {_seconds(seconds)}. Astuce : copiez cette phrase dans la description pour l'évaluer.</div>
</div>"""


def examples():
    folder = ROOT / "demo" / "exemples"
    items = json.loads((folder / "exemples.json").read_text(encoding="utf-8"))
    rows = [[str(folder / e["image"]), e["texte"]] for e in items]
    level = lambda h: "Accord faible" if h < 1.5 else "Accord moyen" if h < 3.5 else "Accord fort"
    labels = [f"{level(e['humain'])} · note humaine {fr(e['humain'])} / 5" for e in items]
    return rows, labels


ABOUT = """
**Principe.** Le modèle reçoit l'image et la question *Does this image show "…"? Answer with only yes or no.*
Le score est la probabilité qu'il réponde « yes ». Aucun texte n'est généré : le résultat est le même à chaque essai.

**Évaluation.** Sur 2 000 couples image-texte déjà notés par des humains (Flickr8k-Expert et AGIQA-3K), les classements
du modèle et des humains sont comparés avec la corrélation de Spearman : 1 signifie le même ordre, 0 aucun lien.

| Modèle | Précision | Photos | Images générées | Mémoire |
|---|---|---|---|---|
| Qwen3.5-0.8B | normale | 0,64 | 0,65 | 1 706 Mo |
| Qwen3.5-0.8B | 4 bits | 0,65 | 0,66 | 868 Mo |
| SmolVLM-256M | normale | 0,56 | 0,60 | 522 Mo |
| SmolVLM-256M | 4 bits | 0,50 | 0,39 | 237 Mo |

Pour comparaison, deux experts humains s'accordent à 0,82. Avec une image grise, la corrélation tombe à 0 :
le modèle regarde réellement l'image.

**Limites.** C'est un premier filtre, pas un juge final. Les descriptions doivent être écrites en anglais.
"""

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
.hero h1 { font-size: 1.9rem; font-weight: 700; margin: 0.2rem 0 0.3rem; }
.hero p { font-size: 1.02rem; color: var(--body-text-color-subdued); margin: 0; }
.card { border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 22px 24px;
        background: var(--background-fill-primary); line-height: 1.5; }
.card.empty { color: var(--body-text-color-subdued); text-align: center; padding: 48px 24px; }
.verdict { font-size: 1.15rem; font-weight: 600; }
.score { font-size: 3rem; font-weight: 700; line-height: 1.1; margin-top: 10px; }
.caption { color: var(--body-text-color-subdued); font-size: 0.92rem; }
.bar, .cell-bar { background: var(--background-fill-secondary); border-radius: 999px; overflow: hidden; }
.bar { height: 10px; margin: 14px 0 20px; }
.bar > div, .cell-bar > div { height: 100%; border-radius: 999px; }
.metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.metrics > div { background: var(--background-fill-secondary); border-radius: 8px; padding: 10px 12px; }
.metrics span { display: block; font-size: 0.8rem; color: var(--body-text-color-subdued); }
.metrics b { font-size: 1.1rem; }
.foot { margin-top: 16px; font-size: 0.85rem; color: var(--body-text-color-subdued); }
.summary { margin-top: 16px; }
.described { font-size: 1.25rem; font-weight: 600; margin-top: 8px; line-height: 1.4; }
table.compare { width: 100%; border-collapse: collapse; font-size: 0.95rem; }
table.compare th { text-align: left; font-weight: 600; font-size: 0.82rem; color: var(--body-text-color-subdued);
                   border-bottom: 1px solid var(--border-color-primary); padding: 8px 6px; }
table.compare td { padding: 10px 6px; border-bottom: 1px solid var(--border-color-primary); }
.cell-bar { display: inline-block; width: 70px; height: 8px; margin-right: 8px; vertical-align: middle; }
@media (max-width: 640px) { .metrics { grid-template-columns: 1fr; } .score { font-size: 2.4rem; } }
"""

THEME = gr.themes.Soft(
    primary_hue="indigo", neutral_hue="slate",
    font=["Segoe UI", "system-ui", "-apple-system", "Roboto", "sans-serif"],
)

with gr.Blocks(title="Juge VLM léger") as app:
    gr.HTML(
        '<div class="hero"><h1>Juge VLM léger</h1>'
        "<p>Vérifiez si une image correspond à une description, avec un petit modèle vision-langage "
        "exécuté en local.</p></div>"
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            image = gr.Image(type="pil", label="Image", height=300)
            text = gr.Textbox(label="Description (en anglais)", placeholder="a red car parked on the beach", lines=2)
            with gr.Row():
                model = gr.Dropdown(list(MODEL_LABELS), value=list(MODEL_LABELS)[0], label="Modèle")
                precision = gr.Dropdown(list(PRECISION_LABELS), value=list(PRECISION_LABELS)[0], label="Précision")
            rows, labels = examples()
            gr.Examples(rows, [image, text], label="Exemples d'images générées par IA, avec leur note humaine",
                        example_labels=labels)
        with gr.Column(scale=6):
            with gr.Tab("Évaluer"):
                judge_btn = gr.Button("Évaluer", variant="primary", size="lg")
                result = gr.HTML(EMPTY)
            with gr.Tab("Comparer les précisions"):
                with_int8 = gr.Checkbox(label="Inclure la version 8 bits (3 à 4 fois plus lente)", value=False)
                compare_btn = gr.Button("Comparer", variant="primary", size="lg")
                comparison = gr.HTML(EMPTY_COMPARE)
            with gr.Tab("Décrire l'image"):
                describe_btn = gr.Button("Décrire l'image", variant="primary", size="lg")
                description = gr.HTML(EMPTY_CAPTION)
            with gr.Accordion("Méthode et résultats du projet", open=False):
                gr.Markdown(ABOUT)
    gr.HTML('<div class="foot" style="text-align:center">Projet 7 · Imad Bernoussi et Iliass Erraji · '
            "Tout s'exécute en local : aucune image n'est envoyée en ligne.</div>")

    judge_btn.click(judge, [image, text, model, precision], result, concurrency_id="gpu", concurrency_limit=1)
    text.submit(judge, [image, text, model, precision], result, concurrency_id="gpu", concurrency_limit=1)
    describe_btn.click(describe, [image, model, precision], description, concurrency_id="gpu", concurrency_limit=1)
    compare_btn.click(compare, [image, text, model, with_int8], comparison, concurrency_id="gpu", concurrency_limit=1)

if __name__ == "__main__":
    # --share : lien public Gradio, utile sur Colab où 127.0.0.1 n'est pas accessible.
    try:
        app.launch(
            server_name="127.0.0.1", server_port=7860, share="--share" in sys.argv, inbrowser="--ouvrir" in sys.argv,
            allowed_paths=[str(ROOT / "demo" / "exemples")], theme=THEME, css=CSS, footer_links=[],
        )
    except KeyboardInterrupt:
        # Arrêt volontaire (Ctrl+C, ou bouton stop de Colab) : pas de trace d'erreur.
        print("Démo arrêtée.")
