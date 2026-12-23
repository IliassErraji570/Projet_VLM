"""Construit report/rapport.docx à partir des tableaux et figures de results/."""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "results" / "tables", ROOT / "results" / "figures"
corr, perf = pd.read_csv(T / "correlations.csv"), pd.read_csv(T / "performance.csv")
diff, gen = pd.read_csv(T / "paired_differences.csv"), pd.read_csv(T / "agiqa_by_generator.csv")
MODEL = {"qwen": "Qwen3.5-0.8B", "smolvlm": "SmolVLM-256M"}
PREC = {"bf16": "Normale (bf16)", "int8": "8 bits", "nf4": "4 bits", "bf16_blind": "Aveugle"}
fr = lambda x, n=2: f"{round(x, n) + 0.0:.{n}f}".replace(".", ",").replace("-", "−")

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.3)
s.top_margin = s.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(7), 1.12
for lvl, size in ((1, 15), (2, 12.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x17, 0x57, 0xAC)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "minorHAnsi")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(13), Pt(4)
cap = doc.styles["Caption"]
cap.font.size, cap.font.color.rgb, cap.font.bold, cap.font.italic = Pt(9.5), RGBColor(0x55, 0x55, 0x55), False, True

H = lambda t, l=1: doc.add_heading(t, l)
count = {"Figure": 0, "Tableau": 0}


def P(text, style=None):
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        p.add_run(part).bold = bool(i % 2)
    return p


def B(*items):
    for i in items:
        P(i, "List Bullet").paragraph_format.space_after = Pt(3)


def caption(kind, text, keep=False):
    count[kind] += 1
    p = doc.add_paragraph(f"{kind} {count[kind]}. {text}", style="Caption")
    p.paragraph_format.keep_with_next = keep


def fig(name, text, width=16.2):
    doc.add_picture(str(F / f"{name}.png"), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    doc.inline_shapes[-1]._inline.docPr.set("descr", text)
    caption("Figure", text)


def table(header, rows, text, widths=None):
    caption("Tableau", text, keep=True)
    t = doc.add_table(rows=1, cols=len(header), style="Light List Accent 1")
    for r, values in enumerate([header, *rows]):
        cells = t.rows[0].cells if r == 0 else t.add_row().cells
        for c, v in enumerate(values):
            p = cells[c].paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = r < len(rows)
            if c >= table.left:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(str(v)); run.font.size = Pt(9.5); run.bold = r == 0
            if widths:
                cells[c].width = Cm(widths[c])
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


table.left = 2


def rho(d, m, v, meth):
    r = corr[(corr.dataset == d) & (corr.model == m) & (corr.variant == v) & (corr.method == meth)].iloc[0]
    return f"{fr(r.spearman)} [{fr(r.ci_low)} ; {fr(r.ci_high)}]"


# ---------------------------------------------------------------- contenu
t = doc.add_paragraph(); r = t.add_run("De petits modèles vision-langage peuvent-ils juger des images comme des humains ?")
r.bold, r.font.size = True, Pt(20); t.paragraph_format.space_after = Pt(4)
P("Projet 7, option B · Évaluation de deux VLMs légers en précision normale, 8 bits et 4 bits")
P("Auteurs : Imad Bernoussi et Iliass Erraji · Décembre 2026 · Code : github.com/IliassErraji570/Projet_VLM")

H("Résumé")
P("Nous comparons les notes de deux petits modèles vision-langage (VLMs) à celles d'humains, sur 997 couples photo-légende "
  "(Flickr8k-Expert) et 1 000 images générées par IA (AGIQA-3K). Tout s'exécute sur un PC avec une carte de 8 Go. "
  "**Avec une question oui/non, Qwen3.5-0.8B atteint une corrélation de Spearman d'environ 0,65 avec les humains sur les deux jeux, "
  "et sa version 4 bits fait aussi bien avec deux fois moins de mémoire.** La façon de poser la question compte autant que le modèle : "
  "sur une échelle chiffrée, la quantification dégrade nettement les notes, et SmolVLM-256M devient presque inutilisable sur les photos. "
  "Ces juges classent correctement les images, mais leurs notes brutes sont trop généreuses.")

H("1. Problème et objectif")
P("Évaluer une image générée ou une légende demande normalement des annotateurs humains : c'est fiable, mais lent et coûteux. "
  "Un VLM, qui lit à la fois l'image et le texte, pourrait donner une première note automatiquement. Encore faut-il vérifier que cette note "
  "ressemble à celle des humains, et que le modèle tient sur une machine ordinaire. Nous posons trois questions :")
B("**Accord.** Un VLM de moins d'un milliard de paramètres classe-t-il les images comme des humains ?",
  "**Quantification.** Que perd-on en passant de la précision normale à 8 bits puis à 4 bits ?",
  "**Méthode.** Vaut-il mieux demander une note chiffrée ou une réponse oui/non ?")
H("Notions utiles", 2)
B("**VLM** : modèle qui reçoit une image et un texte, et produit du texte.",
  "**Quantification** : stockage des poids sur moins de bits (8 ou 4 au lieu de 16) pour réduire la mémoire.",
  "**Corrélation de Spearman (ρ)** : accord entre deux classements. 1 signifie le même ordre, 0 aucun lien.")

H("2. Données")
P("Les deux jeux contiennent déjà des notes humaines publiées. Nous n'avons donc collecté aucune note nous-mêmes.")
table(["Jeu", "Contenu", "Couples", "Note humaine"],
      [["Flickr8k-Expert", "500 photos, 2 légendes au plus par photo", "997", "3 experts, 1 à 4"],
       ["AGIQA-3K", "images de six familles de générateurs", "1 000", "moyenne, 0 à 5"]],
      "Jeux de données utilisés.", [3.4, 6.6, 2.2, 4.2])
P("Les images sont tirées au hasard avec une graine fixe, sans regarder les notes. Dans Flickr8k-Expert, nous retirons les couples formés d'une image "
  "et de sa propre légende, comme dans la littérature. La plupart des légendes restantes décrivent mal l'image : la note moyenne est de 1,61 sur 4. "
  "AGIQA-3K note séparément la qualité visuelle et l'accord avec le prompt ; nous utilisons l'accord avec le prompt, de moyenne 2,49 sur 5.")

H("3. Méthode")
H("Modèles et précisions", 2)
P("Nous testons **Qwen3.5-0.8B** (0,87 milliard de paramètres) et **SmolVLM-256M-Instruct** (environ 256 millions). Ce choix vient d'une contrainte : "
  "limiter tous les téléchargements du projet à 5 Go. Chaque modèle est chargé en bf16 (précision normale), en 8 bits (LLM.int8) et en 4 bits (NF4) "
  "avec la bibliothèque bitsandbytes. Sur les cartes sans bf16 natif (GTX 16xx, T4 de Colab), Qwen calcule en float16 : les scores sont identiques "
  "et le calcul est environ 7 fois plus rapide qu'en bf16 émulé. Aucun modèle n'est réentraîné. Les images sont réduites à 512 pixels au plus, et sont identiques pour toutes les configurations.")
H("Deux façons d'obtenir une note", 2)
B("**Échelle chiffrée.** Le prompt décrit chaque niveau (1 à 4 ou 1 à 5). Nous lisons la probabilité de chaque chiffre et calculons la note moyenne attendue.",
  "**Oui/non.** Nous demandons « Does this image show \"…\"? » et prenons la probabilité de « yes », notée P(oui). C'est l'idée de VQAScore.")
P("Lire les probabilités donne une note continue et évite le hasard de la génération de texte. Une vérification a été nécessaire : "
  "SmolVLM commence sa réponse par « Answer: » avant le chiffre. Sans amorcer ce début de réponse, on lisait les probabilités au mauvais endroit. "
  "Après correction, les réponses valides concentrent en moyenne au moins 97 % de la probabilité dans toutes les configurations.")
H("Repères et mesures", 2)
B("**Repère humain** : corrélation d'un expert avec la moyenne des deux autres (Flickr8k), soit ρ = 0,82.",
  "**Test aveugle** : le VLM reçoit une image grise. S'il garde une bonne corrélation, il devine à partir du texte seul.",
  "**Longueur du texte** : repère trivial, ρ = −0,15 sur Flickr8k et −0,12 sur AGIQA.",
  "**Incertitude** : intervalles de confiance à 95 % par bootstrap (1 000 tirages, par image). Les versions quantifiées sont comparées à la version normale sur les mêmes tirages.",
  "**Coût** : mémoire GPU et latence médiane sur 40 images traitées une par une, pour une note sur l'échelle.")

H("4. Résultats")
H("4.1 Accord avec les humains", 2)
rows = [[MODEL[m], PREC[v], rho("flickr8k_expert", m, v, "yesno"), rho("agiqa", m, v, "yesno")] for m in MODEL for v in PREC]
table(["Modèle", "Précision", "Flickr8k-Expert", "AGIQA-3K"], rows, "Spearman avec les humains pour P(oui), et intervalle à 95 %.", [3.6, 3.4, 4.7, 4.7])
P("Avec P(oui), les deux modèles suivent réellement le jugement humain. Qwen obtient 0,64 sur les photos et 0,65 sur les images générées ; SmolVLM, trois fois plus petit, "
  "obtient 0,56 et 0,60. Les intervalles des deux modèles se recouvrent légèrement : l'avantage de Qwen en précision normale est probable, mais modéré. "
  "Aucun n'atteint l'accord entre experts (0,82).")
P("Le test aveugle est rassurant : face à une image grise, la corrélation tombe à peu près à zéro (entre −0,03 et 0,06). Les modèles utilisent donc bien l'image.")
fig("correlations", "Accord avec les humains selon le modèle, la précision et la méthode. Les traits sont les intervalles à 95 %.")
H("4.2 La méthode de notation compte autant que le modèle", 2)
rows = [[MODEL[m], PREC[v], rho("flickr8k_expert", m, v, "scale"), rho("agiqa", m, v, "scale")] for m in MODEL for v in ("bf16", "int8", "nf4")]
table(["Modèle", "Précision", "Flickr8k-Expert", "AGIQA-3K"], rows, "Spearman avec les humains pour la note sur l'échelle, et intervalle à 95 %.", [3.6, 3.4, 4.7, 4.7])
P("En précision normale, l'échelle chiffrée convient à Qwen (0,65 et 0,62). Pour SmolVLM, elle échoue presque sur les photos (0,08), "
  "alors que le même modèle atteint 0,56 avec la question oui/non. Il comprend donc l'image, mais ne sait pas exprimer son avis sur une échelle.")
P("Les notes brutes sont aussi trop généreuses. Sur Flickr8k, Qwen dépasse en moyenne les experts de 1,8 point sur une échelle de 1 à 4 : même une légende sans rapport "
  "reçoit plus de 3. L'ordre est bon, la valeur ne l'est pas. L'erreur absolue seule serait trompeuse : elle est parfois plus faible avec une image grise, "
  "simplement parce que les notes sont alors plus basses.")
fig("distributions", "Note du VLM (bf16) selon la note humaine : les modèles utilisent surtout le haut de l'échelle.", 14.8)
H("4.3 Effet de la quantification", 2)
rows = []
for m in MODEL:
    for meth, ml in (("yesno", "P(oui)"), ("scale", "Échelle")):
        for v in ("int8", "nf4"):
            row = [MODEL[m], ml, PREC[v]]
            for d in ("flickr8k_expert", "agiqa"):
                x = diff[(diff.dataset == d) & (diff.model == m) & (diff.method == meth) & (diff.comparison == f"{v} - bf16")].iloc[0]
                row.append(f"{fr(x.delta, 3)}{' *' if x.significant else ''}")
            rows.append(row)
table.left = 3
table(["Modèle", "Méthode", "Précision", "Δρ Flickr8k", "Δρ AGIQA"], rows,
      "Changement de Spearman par rapport à la précision normale. * : l'intervalle à 95 % exclut zéro.", [3.8, 3, 2.8, 3.4, 3.4])
table.left = 2
P("**Pour Qwen avec P(oui), le passage à 4 bits ne montre aucune perte détectable** sur les deux jeux, et la version 8 bits perd au plus 0,02. "
  "Sur l'échelle chiffrée, le même modèle perd jusqu'à 0,21 en 4 bits. SmolVLM est plus fragile : en 4 bits, P(oui) baisse de 0,06 sur les photos et de 0,21 sur les images générées, "
  "et son échelle chiffrée perd tout lien utile avec les humains. Le petit modèle semble avoir moins de marge pour absorber l'erreur de quantification.")
H("4.4 Mémoire et vitesse", 2)
rows = [[MODEL[r.model], PREC[r.precision], fr(r.weights_mb, 0), fr(r.peak_mb, 0), fr(r.latency_ms_median, 0)] for r in perf.itertuples()]
table(["Modèle", "Précision", "Poids (Mo)", "Pic GPU (Mo)", "Latence (ms)"], rows, "Coût mesuré sur une RTX 3060 Ti (8 Go).", [3.8, 3.6, 3, 3, 3])
P("La version 4 bits réduit la mémoire des poids de 49 % pour Qwen et de 55 % pour SmolVLM. Elle n'est pas divisée par quatre, car une partie du modèle n'est pas quantifiée. "
  "**La quantification n'accélère rien ici** : en 4 bits, la latence augmente d'environ 23 % ; en 8 bits, elle est trois à quatre fois plus élevée. "
  "Le 8 bits est donc le moins intéressant des trois choix : plus lent que le 4 bits et plus gourmand en mémoire.")
H("4.5 Exemples et comparaison des générateurs", 2)
fig("gallery_agiqa", "Exemples d'accord et de désaccord entre Qwen (bf16) et les humains sur AGIQA-3K.")
P("Certains désaccords semblent venir de connaissances culturelles ou d'une lecture littérale du prompt ; ces quelques exemples illustrent les erreurs, sans en mesurer la fréquence.")
NAMES = {"AttnGAN": "AttnGAN", "glide": "GLIDE", "sd1.5": "Stable Diffusion 1.5", "DALLE2": "DALL·E 2", "midjourney": "Midjourney", "xl2.2": "Stable Diffusion XL 2.2"}
q = gen[gen.model == "qwen"].set_index("generator").sort_values("human")
table.left = 1
table(["Générateur", "Images", "Humains (0 à 5)", "P(oui) Qwen", "ρ interne"],
      [[NAMES[i], int(x.n), fr(x.human), fr(x.yesno), fr(x.spearman_yesno)] for i, x in q.iterrows()],
      "Notes moyennes par générateur (Qwen, bf16).", [5, 2.4, 3.4, 3, 2.6])
P("Qwen sépare bien les générateurs anciens (AttnGAN, GLIDE) des plus récents. À l'intérieur d'un même générateur, la corrélation est plus faible (0,32 à 0,59) : "
  "une partie du bon score global vient donc des grands écarts entre générateurs. Départager deux images d'un même générateur récent reste plus difficile.")

H("5. Démonstration")
P("L'application locale (Gradio) permet de charger une image, d'écrire une description en anglais et de choisir le modèle et la quantification. Elle propose trois onglets :")
B("**Évaluer** : verdict, P(oui), note sur 5, mémoire des poids et temps de calcul.",
  "**Comparer les précisions** : le même couple évalué en 16 bits et en 4 bits, côte à côte, ce qui montre directement le compromis étudié.",
  "**Décrire l'image** : une légende générée par le modèle.")
P("Trois images d'AGIQA-3K sont fournies comme exemples, avec leur note humaine. Une fois installée, l'application fonctionne sans internet.")

H("6. Limites")
B("**Deux petits modèles seulement**, choisis sous une limite de 5 Go de téléchargement. Les résultats ne se généralisent pas aux VLMs plus grands.",
  "**Un seul prompt par méthode**, en anglais. Une autre formulation ou une autre langue peut changer les notes.",
  "**Le repère humain n'est pas un plafond strict** : un expert est comparé à deux autres, alors que le VLM est comparé à la moyenne des trois.",
  "**Nombreuses comparaisons** sans correction statistique : les petites différences (autour de 0,02) sont à lire avec prudence.",
  "**Données peut-être déjà vues** : Flickr8k est public et ancien ; nous ne pouvons pas exclure sa présence dans l'entraînement des modèles.",
  "**Latences propres à notre machine** (RTX 3060 Ti), mesurées avec l'implémentation de référence de Qwen, plus lente que les noyaux optimisés. "
  "Sur une GTX 1650, une évaluation prend environ 5 secondes.")

H("7. Éthique")
P("Un score automatique ne doit pas décider seul : il reflète les habitudes de ses données et de ses annotateurs, surtout anglophones. Un générateur optimisé pour plaire au juge "
  "apprendrait aussi à exploiter ses failles. Enfin, Flickr8k contient des personnes identifiables. Les images restent donc en local, nous ne les redistribuons pas, "
  "et les exemples de ce rapport viennent uniquement des images générées.")

H("8. Conclusion")
P("De petits VLMs peuvent servir de **premier filtre** pour classer des images, pas de remplaçant des humains. Notre recommandation pratique est **Qwen3.5-0.8B en 4 bits avec la question oui/non** : "
  "ρ ≈ 0,65 sur les deux jeux, moins de 1 Go de mémoire GPU et environ 0,1 seconde par note. Il faut utiliser ces scores pour comparer des images entre elles, et non comme des notes absolues. "
  "La suite naturelle serait de tester plusieurs formulations, des prompts en français, et une calibration des notes sur un petit échantillon humain.")

H("Reproduire les résultats")
P("Les commandes sont dans README.md. Les versions des bibliothèques sont dans requirements.txt, et les révisions exactes des modèles dans configs/model_revisions.json. "
  "L'expérience complète prend environ 30 minutes sur notre machine. Le notebook notebooks/colab.ipynb relance le projet sur Google Colab (GPU T4), "
  "avec moins de 2 Go de mémoire GPU. Code : github.com/IliassErraji570/Projet_VLM.")
H("Références")
for x in ["Hodosh, Young, Hockenmaier (2013). Framing Image Description as a Ranking Task. JAIR. [Flickr8k]",
          "Li et al. (2023). AGIQA-3K: An Open Database for AI-Generated Image Quality Assessment. IEEE TCSVT.",
          "Lin et al. (2024). Evaluating Text-to-Visual Generation with Image-to-Text Generation. ECCV. [VQAScore]",
          "Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. EMNLP.",
          "Dettmers et al. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS.",
          "Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS. [NF4]",
          "Marafioti et al. (2025). SmolVLM: Redefining small and efficient multimodal models.",
          "Fiche du modèle Qwen/Qwen3.5-0.8B, Hugging Face."]:
    P(x, "List Number").paragraph_format.space_after = Pt(2)

# numéro de page
p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    run = p.add_run()
    el = OxmlElement("w:fldChar" if kind else "w:instrText")
    if kind: el.set(qn("w:fldCharType"), kind)
    else: el.text = txt
    run._r.append(el)
doc.core_properties.title, doc.core_properties.author, doc.core_properties.language = "Petits VLMs comme juges d'images", "Imad Bernoussi, Iliass Erraji", "fr-FR"
lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "fr-FR"); st.element.get_or_add_rPr().append(lang)
doc.save(ROOT / "report" / "rapport.docx")
print("OK", count)
