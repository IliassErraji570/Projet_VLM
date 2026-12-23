"""Construit report/rapport.pdf (HTML imprimé par Microsoft Edge) à partir des tableaux et figures de results/.

Lancer :  python report/build_report.py
Tous les chiffres sont lus dans results/tables/ : le rapport suit les résultats s'ils sont recalculés.
La table des matières est calculée en deux passes (rendu, lecture des numéros de page, nouveau rendu) ;
cette lecture demande PyMuPDF (pip install pymupdf). Sans lui, la table des matières est produite sans numéros de page.
"""
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "results" / "tables", ROOT / "results" / "figures"
OUT = Path(os.environ.get("RAPPORT_PDF", ROOT / "report" / "rapport.pdf"))  # RAPPORT_PDF : autre destination
EDGE = next(p for p in (Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")) if p.exists())
REPO = "github.com/IliassErraji570/Projet_VLM"
AUTHORS = ["Imad Bernoussi", "Iliass Erraji"]
SUPERVISOR = ""  # nom de l'encadrant, affiché sur la page de garde s'il est renseigné

corr = pd.read_csv(T / "correlations.csv")
diffs = pd.read_csv(T / "paired_differences.csv")
perf = pd.read_csv(T / "performance.csv").set_index(["model", "precision"])
gen = pd.read_csv(T / "agiqa_by_generator.csv")
summary = json.loads((T / "summary.json").read_text())

MODELS = {"qwen": "Qwen3.5-0.8B", "smolvlm": "SmolVLM-256M"}
PREC = {"bf16": "Normale (16 bits)", "int8": "8 bits", "nf4": "4 bits", "bf16_blind": "Image grise (contrôle)"}
GEN = {"AttnGAN": "AttnGAN", "glide": "GLIDE", "sd1.5": "Stable Diffusion 1.5", "DALLE2": "DALL·E 2",
       "midjourney": "Midjourney", "xl2.2": "Stable Diffusion XL 2.2"}


# ---------- Aides ----------

def fr(x, d=2, sign=False):
    if round(x, d) == 0:
        x = 0.0  # évite « −0,00 »
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace(",", " ").replace(".", ",").replace("-", "−")


def rho(dataset, model, variant, method):
    r = corr.query("dataset == @dataset and model == @model and variant == @variant and method == @method").iloc[0]
    return r.spearman, r.ci_low, r.ci_high


def rho_ci(*key):
    v, lo, hi = rho(*key)
    return f"{fr(v)} <span class=ci>[{fr(lo)} ; {fr(hi)}]</span>"


def delta(dataset, model, method, comparison):
    r = diffs.query("dataset == @dataset and model == @model and method == @method and comparison == @comparison").iloc[0]
    return f"{fr(r.delta, 3, sign=True)}{' *' if r.significant else ''}"


def img(name, width_cm):
    data = base64.b64encode((F / name).read_bytes()).decode()
    return f"<img src='data:image/png;base64,{data}' style='width:{width_cm}cm'>"


_counters = {"tab": {}, "fig": {}, "lst": {}}
_chapter = [0]


def caption(kind, text):
    n = _counters[kind].get(_chapter[0], 0) + 1
    _counters[kind][_chapter[0]] = n
    label = {"tab": "Tableau", "fig": "Figure", "lst": "Listing"}[kind]
    return f"<div class='cap {kind}'>{label} {_chapter[0]}.{n} – {text}</div>"


def table(head, rows, cap, widths=None, right=()):
    cols = "".join(f"<col style='width:{w}'>" for w in widths) if widths else ""
    th = "".join(f"<th class='{'r' if i in right else ''}'>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td class='{'r' if i in right else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f"<div class=tbl><table><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>{caption('tab', cap)}</div>"


def figure(content, cap):
    return f"<figure>{content}{caption('fig', cap)}</figure>"


def listing(code, cap):
    return f"<div class=lst>{caption('lst', cap)}<pre>{code}</pre></div>"


def box(title, text):
    return f"<div class=box><div class=box-h>Cahier des charges — {title}</div><div class=box-b>{text}</div></div>"


def chapter(n, title):
    _chapter[0] = n
    return f"<h1 id='c{n}'><span class=num>{n}.</span> {title}</h1>"


OK = "<span class=ok>✓</span>"

# ---------- Chiffres clés ----------

q_ph, *_ = rho("flickr8k_expert", "qwen", "bf16", "yesno")
q_gen, *_ = rho("agiqa", "qwen", "bf16", "yesno")
q4_ph, *_ = rho("flickr8k_expert", "qwen", "nf4", "yesno")
q4_gen, *_ = rho("agiqa", "qwen", "nf4", "yesno")
s_ph, *_ = rho("flickr8k_expert", "smolvlm", "bf16", "yesno")
s_gen, *_ = rho("agiqa", "smolvlm", "bf16", "yesno")
s4_gen, *_ = rho("agiqa", "smolvlm", "nf4", "yesno")
q4_scale_gen, *_ = rho("agiqa", "qwen", "nf4", "scale")
human = summary["flickr8k_expert"]["human_agreement"]["leave_one_out"]
mem_q = 1 - perf.loc[("qwen", "nf4"), "weights_mb"] / perf.loc[("qwen", "bf16"), "weights_mb"]
mem_s = 1 - perf.loc[("smolvlm", "nf4"), "weights_mb"] / perf.loc[("smolvlm", "bf16"), "weights_mb"]
lat4 = perf.loc[("qwen", "nf4"), "latency_ms_median"] / perf.loc[("qwen", "bf16"), "latency_ms_median"] - 1
lat8 = (perf.loc[("qwen", "int8"), "latency_ms_median"] / perf.loc[("qwen", "bf16"), "latency_ms_median"],
        perf.loc[("smolvlm", "int8"), "latency_ms_median"] / perf.loc[("smolvlm", "bf16"), "latency_ms_median"])
gq = gen[gen.model == "qwen"]
n_ph, n_gen = summary["flickr8k_expert"]["pairs"], summary["agiqa"]["pairs"]

# ---------- Contenu ----------

H = []
H.append(f"""
<section class=cover>
  <div class=school>École Marocaine des Sciences de l'Ingénieur (EMSI)</div>
  <div class=year>5<sup>e</sup> année — Intelligence Artificielle et Data Science</div>
  <hr>
  <div class=title>IA générative visuelle</div>
  <div class=subtitle>De petits modèles vision-langage peuvent-ils<br>juger des images comme des humains ?</div>
  <hr>
  <div class=tags>Qwen3.5-0.8B · SmolVLM-256M · Quantification 8 et 4 bits · Corrélation de Spearman · Gradio</div>
  <table class=people>
    <tr><td>Réalisé par :</td><td><i>{'<br>'.join(AUTHORS)}</i></td></tr>
    {f"<tr><td>Encadré par :</td><td>{SUPERVISOR}</td></tr>" if SUPERVISOR else ""}
  </table>
  <div class=bottom>Projet 7, option B : juger des images<br>Code : <a href='https://{REPO}'>{REPO}</a><br><br>Année universitaire 2026–2027</div>
</section>
""")

H.append("<h2 class=toc-h>Table des matières</h2><div class=toc>@@TOC@@</div>")

_chapter[0] = 0
H.append(f"""
<h1 id=intro class=unnum>Introduction</h1>
<p>Pour savoir si une image générée par IA correspond à son prompt, ou si une légende décrit bien une photo, on demande
normalement à des annotateurs humains. C'est fiable, mais lent et coûteux. Un <b>modèle vision-langage</b> (VLM), qui lit à
la fois une image et un texte, pourrait donner une première note automatiquement. Encore faut-il vérifier que cette note
ressemble à celle des humains, et que le modèle tient sur une machine ordinaire.</p>
<p>Ce projet répond à l'option B du projet 7 : <b>comparer le jugement de deux petits VLMs à celui d'humains</b>, en précision
normale, en 8 bits et en 4 bits. Il ne demande aucun entraînement : les modèles publiés sont utilisés tels quels, en local.
Le rapport suit l'ordre du travail. Chaque chapitre rappelle l'exigence du cahier des charges qu'il traite.</p>
""")

H.append(chapter(1, "Cahier des charges"))
H.append("<h2>1.1 Objectif fixé par l'énoncé</h2>")
H.append("""<blockquote>« Vous utilisez un petit modèle qui comprend à la fois l'image et le texte, soit pour créer des légendes,
soit pour évaluer des images générées. » Mission : tester deux petits VLMs sur le même jeu d'images, comparer leurs versions
en précision normale, 8 bits et 4 bits, puis, pour l'option B, comparer le jugement du VLM avec celui d'humains.</blockquote>""")
H.append("<h2>1.2 Travail attendu et réponse apportée</h2>")
H.append(table(
    ["Exigence", "Ce que nous avons réalisé", "Fichier(s)", ""],
    [["Deux petits VLMs, mêmes images", "Qwen3.5-0.8B et SmolVLM-256M, images réduites à 512 px, identiques partout", "<code>src/vlm.py</code>", OK],
     ["Normale, 8 bits, 4 bits", "bf16, LLM.int8 et NF4 (bitsandbytes) : 6 configurations", "<code>src/vlm.py</code>", OK],
     ["Option B : jugement humain", f"{n_ph + n_gen:,} couples notés par des humains, Spearman et bootstrap".replace(",", " "), "<code>src/evaluate.py</code>", OK],
     ["Flickr8k, 500 à 2 000 images", "500 photos Flickr8k-Expert et 1 000 images AGIQA-3K", "<code>src/data.py</code>", OK],
     ["Pas d'affinage complet", "Inférence seule, aucun poids modifié", "—", OK],
     ["Démo avec choix de quantification", "Application Gradio : score, comparaison des précisions, légende", "<code>demo/app.py</code>", OK]],
    "Correspondance entre le cahier des charges et le projet", ["26%", "47%", "21%", "6%"]))
H.append("<h2>1.3 Livrables demandés</h2>")
H.append(table(
    ["Livrable", "Emplacement", ""],
    [["Dépôt GitHub organisé", f"<code>{REPO}</code> (README, src, configs, data, results, demo, report, docs)", OK],
     ["Notebooks numérotés", "<code>notebooks/01_donnees</code> à <code>05_demo</code>, exécutés avec leurs résultats", OK],
     ["Exécution sur Colab, 12 Go de VRAM au plus", "<code>notebooks/colab.ipynb</code> : GPU T4, moins de 2 Go utilisés", OK],
     ["Évaluation chiffrée et exemples visuels", "<code>results/tables/</code>, <code>results/figures/</code>, chapitre 4", OK],
     ["Démonstration interactive", "<code>demo/app.py</code>, chapitre 5", OK],
     ["Licences, fiche du modèle, éthique", "<code>docs/licences.md</code>, <code>docs/fiche_modele.md</code>, <code>docs/ethique.md</code>", OK],
     ["Rapport et soutenance", "le présent document, <code>presentation/soutenance.pdf</code>", OK]],
    "Livrables", ["34%", "60%", "6%"]))

H.append(chapter(2, "Données et problématique"))
H.append(box("Données", "Flickr8k recommandé ; pour l'évaluation seule, un sous-ensemble de 500 à 2 000 images suffit. "
             "Réutiliser les mêmes images pour comparer précision normale, 8 bits et 4 bits."))
H.append("<h2>2.1 Présentation des jeux de données</h2>")
H.append(table(
    ["Jeu", "Contenu utilisé", "Couples", "Note humaine"],
    [["Flickr8k-Expert", "500 photos tirées au hasard (graine 42), 2 légendes au plus par photo", f"{n_ph}", "3 experts, de 1 à 4"],
     ["AGIQA-3K", "1 000 images générées par 6 générateurs, d'AttnGAN à Midjourney", f"{n_gen:,}".replace(",", " "), "moyenne d'alignement, 0 à 5"]],
    "Jeux de données utilisés", ["17%", "53%", "10%", "20%"], right=(2,)))
H.append(f"""<p>Les deux jeux contiennent déjà des notes humaines publiées : nous n'en avons collecté aucune. Dans Flickr8k-Expert,
les couples formés d'une photo et de sa propre légende sont retirés, comme dans la littérature ; la plupart des légendes
restantes décrivent mal l'image (moyenne {fr(summary['flickr8k_expert']['human_mean'])} sur 4). Pour AGIQA-3K, nous utilisons la note
d'accord avec le prompt (moyenne {fr(summary['agiqa']['human_mean'])} sur 5). Les photos Flickr8k ne sont pas redistribuées : <code>src/data.py</code>
ne télécharge que les fichiers utiles (0,1 Go), sous un plafond réseau de 5 Go pour tout le projet.</p>""")
H.append("<h2>2.2 Problématique</h2>")
H.append("""<div class=question><b>Question posée :</b> <i>un VLM de moins d'un milliard de paramètres, exécuté en local, classe-t-il
des couples image-texte dans le même ordre que des humains, et que perd-il quand on le compresse en 8 ou 4 bits ?</i></div>
<p>Elle se décompose en trois sous-questions : l'<b>accord</b> avec les humains, l'effet de la <b>quantification</b>, et la meilleure
<b>méthode</b> pour interroger le modèle (note chiffrée ou question oui/non).</p>""")

H.append(chapter(3, "Architecture et méthode"))
H.append(box("Méthode", "Ne pas affiner complètement un VLM. Faire principalement de l'inférence. "
             "Notions à connaître : VLM, quantification, corrélation."))
H.append("<h2>3.1 Vue d'ensemble</h2>")
steps = [("Données", "Flickr8k-Expert<br>AGIQA-3K", "data.py"), ("VLM", "2 modèles<br>× 3 précisions", "vlm.py"),
         ("Notation", "P(oui) et note<br>sur l'échelle", "run_judge.py"), ("Évaluation", "Spearman<br>bootstrap", "evaluate.py"),
         ("Restitution", "figures, rapport<br>démo Gradio", "figures.py · app.py")]
flow = "<span class=arrow>→</span>".join(f"<div class=step><b>{a}</b><span>{b}</span><code>{c}</code></div>" for a, b, c in steps)
H.append(figure(f"<div class=flow>{flow}</div>", "Chaîne de traitement, du couple image-texte à l'accord avec les humains"))
H.append(f"""<h2>3.2 Modèles et précisions</h2>
<p><b>Qwen3.5-0.8B</b> (0,87 milliard de paramètres) et <b>SmolVLM-256M-Instruct</b> (environ 256 millions), sous licence Apache 2.0,
à des révisions figées (<code>configs/model_revisions.json</code>). Chaque modèle est chargé en <b>bf16</b> (précision normale),
en <b>8 bits</b> (LLM.int8) et en <b>4 bits</b> (NF4, calcul en 16 bits) avec bitsandbytes. Sur les cartes sans bf16 natif
(GTX 16xx, T4 de Colab), Qwen calcule en float16 : scores identiques, calcul environ 7 fois plus rapide qu'en bf16 émulé.</p>
<h2>3.3 Deux protocoles pour obtenir un score continu</h2>
<p>Le modèle ne génère pas de texte : nous lisons les probabilités du <b>prochain token</b>. Le résultat est continu et déterministe.</p>
<ul><li><b>Note chiffrée.</b> Le prompt décrit une échelle de 1 à 4 (Flickr8k) ou de 1 à 5 (AGIQA) ; le score est la moyenne
des chiffres pondérée par leurs probabilités.</li>
<li><b>Oui/non</b>, dans l'esprit de VQAScore. Le score est P(oui) = P(yes) / (P(yes) + P(no)).</li></ul>""")
H.append(listing("""YESNO_PROMPT = 'Does this image show "{text}"? Answer with only yes or no.'

def score_yesno(self, images, texts):
    probs = self._next_probs(images, [YESNO_PROMPT.format(text=t) for t in texts])
    p, total = self._group(probs, [["Yes", "yes"], ["No", "no"]])   # masse de chaque réponse
    return p[:, 0].tolist(), total.tolist()                          # P(oui), masse valide""",
    "Score oui/non (extrait de <code>src/vlm.py</code>)"))
H.append(f"""<p>Une vérification a été nécessaire : SmolVLM commence sa réponse par « Answer: ». Sans amorcer ce début, on lisait
les probabilités au mauvais endroit. Après correction, les réponses valides concentrent au moins 97 % de la probabilité dans
toutes les configurations.</p>
<h2>3.4 Repères et mesures</h2>
<ul><li><b>Corrélation de Spearman (ρ)</b> entre les classements du modèle et des humains : 1 = même ordre, 0 = aucun lien.</li>
<li><b>Repère humain</b> : un expert comparé à la moyenne des deux autres, ρ = {fr(human)}. <b>Repère trivial</b> : longueur du texte,
ρ = {fr(summary['flickr8k_expert']['text_length_spearman'])}.</li>
<li><b>Test aveugle</b> : le même texte face à une image grise ; si ρ restait élevé, le modèle devinerait à partir du texte.</li>
<li><b>Incertitude</b> : intervalles à 95 % par bootstrap (1 000 tirages, groupés par image) ; les précisions sont comparées sur les mêmes tirages.</li>
<li><b>Coût</b> : mémoire des poids, pic GPU et latence médiane sur 40 images (RTX 3060 Ti, 8 Go).</li></ul>""")
H.append(table(
    ["Fichier", "Rôle"],
    [["<code>src/data.py</code>, <code>download_models.py</code>", "données et modèles (révisions figées, SHA-256 vérifié, plafond réseau 5 Go)"],
     ["<code>src/vlm.py</code>", "chargement 16/8/4 bits, <code>score_yesno</code>, <code>score_scale</code>, <code>caption</code>"],
     ["<code>src/run_judge.py</code>", "notation de tous les couples, mémoire et latence ; <code>--limit</code> pour un essai"],
     ["<code>src/evaluate.py</code>, <code>figures.py</code>", "corrélations, bootstrap, tableaux et figures"],
     ["<code>demo/app.py</code>, <code>notebooks/</code>", "application Gradio ; notebooks 01 données à 05 démo, et Colab"]],
    "Organisation du code", ["36%", "64%"]))

H.append(chapter(4, "Résultats"))
H.append(box("Évaluation", "Une évaluation avec des mesures chiffrées et des exemples visuels ; corrélation : niveau d'accord entre deux systèmes de notation."))
H.append("<h2>4.1 Accord avec les humains</h2>")
rows = [[MODELS[m], PREC[v], rho_ci("flickr8k_expert", m, v, "yesno"), rho_ci("agiqa", m, v, "yesno")]
        for m in MODELS for v in ("bf16", "int8", "nf4", "bf16_blind")]
H.append(table(["Modèle", "Précision", "Photos (Flickr8k)", "Images générées (AGIQA)"], rows,
               "Spearman avec les humains pour P(oui), avec intervalle à 95 %", ["24%", "26%", "25%", "25%"], right=(2, 3)))
H.append(f"""<p>Avec P(oui), les deux modèles suivent réellement le jugement humain : Qwen obtient {fr(q_ph)} sur les photos et {fr(q_gen)}
sur les images générées, SmolVLM, trois fois plus petit, {fr(s_ph)} et {fr(s_gen)}. Aucun n'atteint l'accord entre experts ({fr(human)}).
Le <b>test aveugle</b> est rassurant : face à une image grise, la corrélation tombe à environ zéro. Les modèles exploitent donc l'image.</p>""")
H.append(figure(img("correlations.png", 14), "Accord avec les humains selon le modèle, la précision et la méthode ; traits : intervalles à 95 %"))
H.append("<h2>4.2 Le protocole oui/non surpasse la note chiffrée</h2>")
H.append(f"""<p>La figure 4.1 compare les deux protocoles. En précision normale, l'échelle convient à Qwen, mais SmolVLM échoue presque sur les photos
({fr(rho('flickr8k_expert', 'smolvlm', 'bf16', 'scale')[0])}) alors qu'il atteint {fr(s_ph)} en oui/non : il comprend l'image, mais
ne sait pas l'exprimer sur une échelle. Après compression, l'écart se creuse : Qwen 4 bits sur les images générées,
{fr(q4_gen)} en oui/non contre {fr(q4_scale_gen)} en note. Les notes brutes sont aussi <b>trop généreuses</b> : sur Flickr8k, Qwen
dépasse les experts de 1,8 point sur 4 en moyenne, et même une légende sans rapport reçoit plus de 3. L'ordre est bon, la valeur ne l'est pas.</p>""")
H.append("<h2>4.3 Effet de la quantification et coût</h2>")
rows = []
for m in MODELS:
    for p in ("bf16", "int8", "nf4"):
        r = perf.loc[(m, p)]
        d = "—" if p == "bf16" else f"{delta('flickr8k_expert', m, 'yesno', p + ' - bf16')} / {delta('agiqa', m, 'yesno', p + ' - bf16')}"
        rows.append([MODELS[m], PREC[p], f"{r.weights_mb:,.0f}".replace(",", " "), f"{r.peak_mb:,.0f}".replace(",", " "),
                     f"{r.latency_ms_median:.0f}", d])
H.append(table(["Modèle", "Précision", "Poids (Mo)", "Pic GPU (Mo)", "Latence (ms)", "Δρ P(oui) photos / générées"], rows,
               "Mémoire, latence (RTX 3060 Ti) et changement d'accord par rapport à la précision normale ; * : intervalle à 95 % hors de zéro",
               ["19%", "20%", "12%", "13%", "13%", "23%"], right=(2, 3, 4, 5)))
H.append(f"""<p>Pour <b>Qwen en 4 bits</b>, la mémoire des poids baisse de {fr(mem_q * 100, 0)} % sans perte d'accord détectable : l'écart reste
dans le bruit statistique. SmolVLM est plus fragile : en 4 bits, il perd {fr(s_gen - s4_gen)} sur les images générées. La quantification
<b>réduit la mémoire, pas la latence</b> : le 4 bits est environ {fr(lat4 * 100, 0)} % plus lent et le 8 bits {fr(lat8[0], 1)} à {fr(lat8[1], 1)} fois plus lent,
car les poids sont décompressés pendant le calcul. Le 8 bits est donc le compromis le moins favorable.</p>""")
H.append("<h2>4.4 Générateurs et exemples d'erreurs</h2>")
old, new = gq.sort_values("human").iloc[0], gq.sort_values("human").iloc[-1]
H.append(f"""<p>Qwen sépare bien les générateurs anciens des récents : P(oui) moyen de {old.yesno * 100:.0f} % pour {GEN[old.generator]}
(note humaine {fr(old.human)} sur 5) contre {new.yesno * 100:.0f} % pour {GEN[new.generator]} ({fr(new.human)} sur 5), détail dans
<code>results/tables/agiqa_by_generator.csv</code>. À l'intérieur d'un même générateur, la corrélation
est plus faible ({fr(gq.spearman_yesno.min())} à {fr(gq.spearman_yesno.max())}) : une partie du bon score global vient des grands écarts
entre générateurs. La figure 4.2 montre des erreurs dans les deux sens : trop indulgent sur des ogres mal reconnus, trop sévère sur
des donuts au style anime demandé. Ces exemples illustrent les erreurs, sans en mesurer la fréquence.</p>""")
H.append(figure(img("gallery_agiqa.png", 16), "Exemples d'accord et de désaccord entre Qwen (précision normale) et les humains sur AGIQA-3K"))

H.append(chapter(5, "Application et démonstration"))
H.append(box("Démo finale", "Charger une image pour obtenir une légende ou un score, avec choix du niveau de quantification."))
H.append("""<p>L'application Gradio (<code>demo/app.py</code>) tourne en local, sans connexion une fois les modèles installés. On charge une
image, on écrit une description en anglais, puis on choisit le modèle et la précision. Trois onglets :</p>
<ul><li><b>Évaluer</b> : verdict en couleur, P(oui), note sur 5, mémoire du modèle et temps de calcul ;</li>
<li><b>Comparer les précisions</b> : le même couple en 16 bits et en 4 bits, côte à côte, avec le gain de mémoire ;</li>
<li><b>Décrire l'image</b> : une légende générée par le modèle.</li></ul>""")
H.append(figure(f"<div class=duo>{img('demo_interface.png', 8.2)}{img('demo_resultats.png', 6.0)}</div>",
                "Interface de démonstration (à gauche) et résultats pour le collier étoile de mer, en 4 bits puis comparé à la précision normale"))
H.append(f"""<p><b>Lancement.</b> Sous Windows : <code>installer.bat</code> puis <code>lancer_demo.bat</code> (http://127.0.0.1:7860). Sur Colab :
<code>notebooks/colab.ipynb</code> installe tout, refait les tableaux et figures, puis ouvre la démo avec un lien public
(<code>python demo/app.py --share</code>). <b>Scénario</b> : le bon texte donne P(oui) ≈ 99,7 %, « a red car parked on the beach » ≈ 0 %,
et la comparaison montre le même score en 4 bits avec environ deux fois moins de mémoire.</p>""")

H.append(chapter(6, "Limites et perspectives"))
H.append(table(
    ["Limite", "Perspective"],
    [["Deux modèles compacts seulement", "Étendre l'étude à des VLMs plus grands"],
     ["Un seul prompt par méthode, en anglais", "Tester d'autres formulations, dont le français"],
     ["Notes chiffrées mal calibrées", "Les calibrer sur un petit échantillon annoté par des humains"],
     ["Score gonflé par l'écart entre générateurs ; Flickr8k peut-être vu à l'entraînement", "Évaluer sur des images récentes et inédites, proches en qualité"],
     ["Repère humain imparfait ; nombreuses comparaisons sans correction", "Plusieurs tirages d'annotateurs ; correction des tests multiples"],
     ["Latences mesurées sur un seul PC (5 s par image sur GTX 1650)", "Refaire les mesures sur d'autres cartes et noyaux optimisés"]],
    "Limites de l'étude et pistes", ["52%", "48%"]))
H.append("""<p><b>Éthique.</b> Un score automatique ne doit pas décider seul : il reflète les habitudes de ses données et de ses annotateurs,
surtout anglophones et occidentaux. Un générateur optimisé pour plaire au juge apprendrait ses failles. Flickr8k contient des
personnes identifiables : les images restent en local, ne sont pas redistribuées, et les exemples montrés viennent uniquement
des images générées (<code>docs/ethique.md</code>).</p>""")

H.append(f"""<h1 id=conclusion class=unnum>Conclusion</h1>
<p>De petits VLMs peuvent servir de <b>premier filtre</b> pour classer des images, pas de remplaçant des humains. Les trois questions
de départ trouvent une réponse claire :</p>
<ul><li><b>Accord</b> : ρ ≈ {fr(q4_gen)} pour Qwen, contre {fr(human)} entre experts humains, et 0 avec une image grise ;</li>
<li><b>Quantification</b> : Qwen en 4 bits garde son accord avec {fr(mem_q * 100, 0)} % de mémoire en moins, mais n'est pas plus rapide ;</li>
<li><b>Méthode</b> : la question oui/non est plus fiable et plus robuste à la compression que la note chiffrée.</li></ul>
<p>Notre recommandation est <b>Qwen3.5-0.8B en 4 bits avec la question oui/non</b> : moins de 1 Go de mémoire et environ 0,1 s par
image sur une carte de 8 Go, à utiliser pour comparer des images entre elles plutôt que comme une note absolue. Tout le projet se
relance avec les commandes du README ou le notebook Colab ; l'expérience complète prend environ 30 minutes.</p>""")

H.append("""<h1 id=refs class=unnum>Références</h1><ol class=refs>
<li>Hodosh, Young, Hockenmaier (2013). <i>Framing Image Description as a Ranking Task.</i> JAIR. [Flickr8k-Expert]</li>
<li>Li et al. (2023). <i>AGIQA-3K: An Open Database for AI-Generated Image Quality Assessment.</i> IEEE TCSVT.</li>
<li>Lin et al. (2024). <i>Evaluating Text-to-Visual Generation with Image-to-Text Generation.</i> ECCV. [VQAScore]</li>
<li>Dettmers et al. (2022). <i>LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.</i> NeurIPS.</li>
<li>Dettmers et al. (2023). <i>QLoRA: Efficient Finetuning of Quantized LLMs.</i> NeurIPS. [NF4]</li>
<li>Marafioti et al. (2025). <i>SmolVLM: Redefining small and efficient multimodal models.</i></li>
<li>Qwen Team. <i>Qwen3.5-0.8B</i>, fiche du modèle, Hugging Face.</li></ol>""")

TOC_ITEMS = [("intro", "", "Introduction")] + [
    (f"c{n}", f"{n}", t) for n, t in [(1, "Cahier des charges"), (2, "Données et problématique"), (3, "Architecture et méthode"),
                                      (4, "Résultats"), (5, "Application et démonstration"), (6, "Limites et perspectives")]
] + [("conclusion", "", "Conclusion"), ("refs", "", "Références")]

CSS = """
@page { size: A4; margin: 1.8cm 2.0cm 1.7cm;
  @top-left { content: "Petits VLMs comme juges d'images"; font: italic 8.5pt Cambria; color: #6b7a70; border-bottom: .4pt solid #9db5a5; }
  @top-right { content: "Projet 7 · option B"; font: italic 8.5pt Cambria; color: #6b7a70; border-bottom: .4pt solid #9db5a5; }
  @bottom-center { content: counter(page); font: 9pt Cambria; color: #333; } }
@page :first { @top-left { content: none; border: 0 } @top-right { content: none; border: 0 } @bottom-center { content: none } }
:root { --g: #2f7a4f; --gl: #e9f3ec; --gm: #cfe3d5; }
body { font: 10.2pt/1.34 Cambria, Georgia, serif; color: #1b1b1b; margin: 0; text-align: justify; hyphens: auto; }
a { color: var(--g); text-decoration: none; }
p { margin: 0 0 6pt; } ul, ol { margin: 0 0 6pt; padding-left: 16pt; } li { margin-bottom: 2pt; }
code { font: 8.6pt Consolas, monospace; color: #234; }
h1 { color: var(--g); font-size: 17pt; font-weight: normal; margin: 16pt 0 7pt; break-after: avoid; text-align: left; }
h1 .num { margin-right: 4pt; }
h2 { color: var(--g); font-size: 12pt; font-weight: normal; margin: 10pt 0 4pt; break-after: avoid; text-align: left; }
.cover { height: 25.6cm; display: flex; flex-direction: column; align-items: center; text-align: center; break-after: page; }
.cover .school { font-variant: small-caps; font-size: 12pt; letter-spacing: .3pt; margin-top: .4cm; }
.cover .year { font-size: 9.5pt; margin-top: 6pt; }
.cover hr { width: 82%; border: 0; border-top: 1pt solid var(--g); margin: 1.6cm 0 .5cm; }
.cover hr + .tags { margin-top: .4cm; }
.cover .title { color: var(--g); font-size: 27pt; margin-bottom: 12pt; }
.cover .subtitle { font-size: 13.5pt; line-height: 1.4; color: #333; }
.cover .subtitle + hr { margin: .5cm 0 0; }
.cover .tags { font-size: 9.5pt; color: #333; }
.cover .people { margin-top: 2.4cm; font-size: 10.5pt; border-collapse: collapse; }
.cover .people td { padding: 2pt 8pt; vertical-align: top; text-align: left; border: 0; }
.cover .people td:first-child { font-weight: bold; text-align: right; }
.cover .bottom { margin-top: auto; font-size: 10pt; line-height: 1.5; }
.toc-h { font-size: 17pt; margin-top: 0; }
.toc { margin-bottom: 8pt; }
.toc div { display: flex; align-items: baseline; font-size: 10.4pt; margin: 3pt 0; }
.toc div.main { font-weight: bold; }
.toc .n { width: 18pt; } .toc .dots { flex: 1; border-bottom: .8pt dotted #999; margin: 0 5pt; transform: translateY(-3pt); }
blockquote { margin: 4pt 0 8pt; padding: 0 14pt; font-style: italic; color: #333; }
.box { border: .8pt solid var(--g); margin: 4pt 0 9pt; break-inside: avoid; }
.box-h { background: var(--g); color: #fff; font-weight: bold; font-size: 9.6pt; padding: 3pt 7pt; }
.box-b { background: var(--gl); padding: 5pt 8pt; font-size: 9.8pt; }
.question { border: .8pt solid var(--g); background: var(--gl); padding: 6pt 9pt; margin: 4pt 0 8pt; }
.tbl { margin: 6pt 0 10pt; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; table-layout: fixed; text-align: left; }
thead th { background: var(--gl); border-top: 1.1pt solid #222; border-bottom: .7pt solid #222; font-weight: bold; padding: 3pt 5pt; }
tbody td { padding: 2.4pt 5pt; border-bottom: .3pt solid #dde7e0; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.1pt solid #222; }
td.r, th.r { text-align: right; } .ci { color: #666; font-size: 8.2pt; }
.ok { color: var(--g); font-weight: bold; }
.cap { font-size: 8.8pt; text-align: center; margin-top: 4pt; font-variant: small-caps; letter-spacing: .2pt; color: #222; }
.cap.lst { text-align: left; margin: 0 0 3pt; font-variant: normal; font-size: 8.8pt; }
figure { margin: 6pt 0 10pt; text-align: center; break-inside: avoid; }
.duo { display: flex; gap: .5cm; justify-content: center; align-items: flex-start; }
.duo img { border: .5pt solid #ccd; }
.flow { display: flex; align-items: center; justify-content: center; gap: 3pt; }
.step { border: .8pt solid var(--g); background: var(--gl); padding: 5pt 4pt; width: 2.6cm; text-align: center; font-size: 8.8pt; line-height: 1.3; }
.step b { display: block; color: var(--g); font-size: 9.4pt; } .step span { display: block; } .step code { display: block; font-size: 7.6pt; margin-top: 3pt; color: #556; }
.arrow { color: var(--g); font-size: 13pt; }
.lst { margin: 6pt 0 9pt; break-inside: avoid; }
pre { background: var(--gl); border: .5pt solid var(--gm); padding: 5pt 7pt; margin: 0; font: 8.2pt/1.35 Consolas, monospace; white-space: pre-wrap; text-align: left; }
.refs { font-size: 9.2pt; } .refs li { margin-bottom: 1.5pt; text-align: left; }
"""


def render(toc_pages, path):
    toc = []
    for key, num, title in TOC_ITEMS:
        page = toc_pages.get(key, "")
        toc.append(f"<div class='main'><span class=n>{num}</span>{title}<span class=dots></span>{page}</div>")
    html_doc = "".join(H).replace("@@TOC@@", "".join(toc))
    page = f"<!doctype html><html lang=fr><meta charset=utf-8><title>Petits VLMs comme juges d'images</title><style>{CSS}</style><body>{html_doc}</body></html>"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        src = Path(d) / "rapport.html"
        src.write_text(page, encoding="utf-8")
        tmp = Path(d) / "rapport.pdf"
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", f"--user-data-dir={d}\\profil", "--no-pdf-header-footer",
                        f"--print-to-pdf={tmp}", src.as_uri()], check=True, timeout=90, capture_output=True)
        if not tmp.exists():
            raise RuntimeError("Edge n'a pas produit le PDF.")
        path.write_bytes(tmp.read_bytes())


def find_pages(pdf):
    """Numéro de page de chaque titre de la table des matières, lu dans un premier rendu."""
    try:
        import fitz  # PyMuPDF, seulement pour la seconde passe
    except ImportError:
        print("PyMuPDF absent : table des matières sans numéros de page.")
        return {}
    doc = fitz.open(pdf)
    found = {}
    for key, num, title in TOC_ITEMS:
        needle = f"{num}. {title}" if num else title
        for i, p in enumerate(doc):
            if i == 0 or (i == 1 and not num and key != "intro"):  # page de garde ; la table des matières est en page 2
                continue
            if any(line.strip() == needle for line in p.get_text().splitlines()):
                found[key] = i + 1
                break
    return found


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        first = Path(d) / "passe1.pdf"
        render({}, first)
        pages = find_pages(first)
    render(pages, OUT)
    print("OK", OUT, pages)


if __name__ == "__main__":
    main()
