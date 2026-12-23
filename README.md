# De petits VLMs peuvent-ils juger des images comme des humains ?

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IliassErraji570/Projet_VLM/blob/main/notebooks/colab.ipynb)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Licence MIT](https://img.shields.io/badge/licence-MIT-green)
![GPU ≤ 2 Go](https://img.shields.io/badge/GPU-%E2%89%A4%202%20Go-orange)

**Projet 7: IA générative visuelle.** Imad Bernoussi et Iliass Erraji.

Deux petits modèles vision-langage, **Qwen3.5-0.8B** et **SmolVLM-256M**, notent près de 2 000 couples image-texte
déjà notés par des humains. On mesure leur accord avec les humains en précision normale, en 8 bits et en 4 bits.
Aucun modèle n'est réentraîné, et tout s'exécute en local.

> **En une phrase :** Qwen en 4 bits, interrogé par une question oui/non, suit le jugement humain
> (Spearman 0,65, contre 0,82 entre experts humains) avec **moins de 1 Go de mémoire** et environ **0,1 s par image**.
> C'est un premier filtre utile, pas un juge final.

---

## Sommaire
1. [Questions étudiées](#questions-étudiées)
2. [Méthode](#méthode)
3. [Résultats](#résultats)
4. [Démo](#démo)
5. [Lancer le projet](#lancer-le-projet)
6. [Problèmes fréquents](#problèmes-fréquents)
7. [Organisation du dépôt](#organisation-du-dépôt)
8. [Limites et éthique](#limites-et-éthique)
9. [Références](#références)

## Questions étudiées
1. **Accord.** Un petit VLM classe-t-il les images comme des humains ?
2. **Compression.** Que perd-on en passant à 8 bits, puis à 4 bits ?
3. **Formulation.** Vaut-il mieux demander une note de 1 à 5 ou une réponse oui/non ?

## Méthode

```mermaid
flowchart LR
    A[Image + texte] --> B[VLM<br/>16, 8 ou 4 bits]
    B --> C1["Note de 1 à 5<br/>moyenne pondérée des probabilités"]
    B --> C2["Oui/non<br/>P(yes), dans l'esprit de VQAScore"]
    C1 --> D[Corrélation de Spearman<br/>avec les notes humaines]
    C2 --> D
    D --> E[Intervalles de confiance<br/>bootstrap par image]
```

| Élément | Choix |
|---|---|
| Données | **Flickr8k-Expert** : 500 photos, 997 couples photo-légende notés par 3 experts (1 à 4). **AGIQA-3K** : 1 000 images générées par 6 générateurs (AttnGAN à Midjourney), note moyenne d'alignement au prompt |
| Modèles | Qwen3.5-0.8B et SmolVLM-256M-Instruct, révisions figées dans [`configs/model_revisions.json`](configs/model_revisions.json) |
| Quantification | bitsandbytes : int8 (LLM.int8) et nf4 (QLoRA) |
| Lecture du score | Probabilités du prochain token, sans génération : calcul déterministe |
| Mesure | Spearman (classement), avec Kendall, Pearson et intervalles à 95 % par bootstrap (1 000 tirages, groupés par image) |
| Contrôles | **Test aveugle** : même texte face à une image grise. **Repère haut** : accord entre experts humains. **Repère bas** : longueur du texte |

## Résultats

Corrélation de Spearman avec les humains (1 = même classement, 0 = aucun lien) :

| Modèle | Précision | Photos, oui/non | Photos, note | Images IA, oui/non | Images IA, note | Mémoire des poids | Latence médiane |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | normale | 0,64 | 0,65 | 0,65 | 0,62 | 1 706 Mo | 88 ms |
| | 8 bits | 0,62 | 0,59 | 0,64 | 0,53 | 1 140 Mo | 261 ms |
| | **4 bits** | **0,65** | 0,61 | **0,66** | 0,41 | **868 Mo** | **108 ms** |
| SmolVLM-256M | normale | 0,56 | 0,08 | 0,60 | 0,46 | 522 Mo | 75 ms |
| | 8 bits | 0,53 | 0,08 | 0,58 | 0,31 | 325 Mo | 289 ms |
| | 4 bits | 0,50 | −0,17 | 0,39 | −0,02 | 237 Mo | 92 ms |
| *Experts humains entre eux* | | *0,82* | | | | | |
| *Qwen, image grise* | | *0,00* | | | | | |

**À retenir**
- **Les deux modèles suivent le jugement humain, sans l'égaler.** Avec une image grise, la corrélation tombe à 0 : le modèle regarde vraiment l'image.
- **La question oui/non est plus robuste.** Elle résiste à la compression, alors que la note chiffrée s'effondre en 4 bits (Qwen : 0,41 contre 0,66 sur les images IA) et reste trop généreuse.
- **Qwen en 4 bits** utilise 49 % de mémoire en moins, sans perte d'accord détectable. Il n'est pas plus rapide pour autant, et le 8 bits est 3 à 4 fois plus lent.
- **SmolVLM supporte mal la compression** : de 0,60 à 0,39 sur les images IA en 4 bits.

<p align="center">
  <img src="results/figures/correlations.png" width="49%" alt="Corrélations avec les humains">
  <img src="results/figures/performance.png" width="49%" alt="Mémoire et latence">
</p>

Tableaux complets : [`results/tables/`](results/tables/). Analyse détaillée : [`report/rapport.pdf`](report/rapport.pdf).
Les latences ont été mesurées sur une carte de 8 Go qui gère le bf16 nativement.

## Démo
Interface Gradio : on charge une image, on écrit une description en anglais, puis on choisit le modèle et la précision.
- **Évaluer** : verdict, probabilité de « oui », note sur 5, mémoire et temps de calcul.
- **Comparer les précisions** : le même couple évalué en 16 bits et en 4 bits, côte à côte.
- **Décrire l'image** : le modèle dit en une phrase ce qu'il voit (légende).

Trois exemples d'images générées sont fournis avec leur note humaine. La méthode et les résultats sont résumés sous les onglets.

```powershell
.venv\Scripts\python.exe demo\app.py --ouvrir     # http://127.0.0.1:7860
python demo/app.py --share                        # lien public, par exemple sur Colab
```

## Lancer le projet

### Sur Google Colab (le plus simple)
Cliquer sur le bouton **Open in Colab** en haut de la page, choisir un **GPU T4**, puis exécuter les cellules dans l'ordre.
Le notebook installe les dépendances, télécharge les modèles et les données, lance un essai de notation, refait les
tableaux et les figures, puis ouvre la démo.

### En local (Windows)
Prérequis : Python 3.12 et une carte NVIDIA conseillée. Sans carte NVIDIA, seule la précision normale marche.

1. Double-cliquer sur `installer.bat` (environ 2 Go à télécharger, une seule fois).
2. Double-cliquer sur `lancer_demo.bat`.

Pour refaire toute l'expérience :

```powershell
.venv\Scripts\python.exe src\download_models.py   # modèles (2,3 Go), si models/ est absent
.venv\Scripts\python.exe src\data.py              # données (0,1 Go)
.venv\Scripts\python.exe src\run_judge.py         # notation : environ 30 min, reprise automatique
.venv\Scripts\python.exe src\evaluate.py          # tableaux
.venv\Scripts\python.exe src\figures.py           # figures
.venv\Scripts\python.exe reportuild_report.py   # rapport PDF (8 pages), à partir de results/
```

`run_judge.py --limit 16` fait un essai rapide dans `results/smoke/`.

**Reproductibilité.**
- Graine fixée à 42 et révisions des modèles figées.
- Versions exactes dans [`requirements.txt`](requirements.txt).
- Téléchargements plafonnés à 5 Go et enregistrés.
- Sur les cartes sans bf16 natif (GTX 16xx, T4), Qwen calcule en float16 : mêmes scores, 7 fois plus rapide (voir `src/vlm.py`).

## Problèmes fréquents
- **« An Application Control policy has blocked this file ».** C'est Smart App Control, une protection de Windows 11 qui bloque PyTorch, car il n'est pas signé numériquement.
  La désactiver affaiblit la protection de tout le PC, et selon la version de Windows, la réactiver peut demander une réinitialisation.
  Si vous préférez la garder, utilisez Google Colab.
- **Carte NVIDIA non détectée.** Mettez à jour le pilote NVIDIA, ou choisissez la précision normale (seule possible sur processeur).
- **Mémoire GPU insuffisante.** Fermez les autres programmes, ou choisissez SmolVLM ou la version 4 bits.
- **La démo affiche une ancienne version, ou ne démarre pas.** Une démo tourne déjà sur le port 7860 : fermez sa fenêtre, relancez `lancer_demo.bat`, puis rechargez la page.
- **Premier calcul lent.** Le premier calcul charge le modèle : évaluez une image quelques minutes avant une présentation.
- **Images des jeux de données absentes.** Elles ne sont pas dans le dépôt, car les photos Flickr8k ne doivent pas être redistribuées. Lancez `src/data.py` (environ 0,1 Go).

## Organisation du dépôt

```
├── configs/        paramètres de l'expérience et révisions des modèles
├── data/           fiche des données (images téléchargées par src/data.py, non versionnées)
├── demo/           application Gradio et exemples
├── docs/           fiche du modèle, licences, réflexion éthique
├── notebooks/      01 données · 02 baseline · 03 modèle · 04 évaluation · 05 démo · colab
├── presentation/   diapositives de soutenance (soutenance.pdf) et notes minutées (notes_soutenance.md)
├── report/         rapport (rapport.pdf) et script qui le génère (build_report.py)
├── results/        notes des modèles, tableaux, figures
└── src/            code : chargement des VLMs, données, notation, évaluation, figures
```

## Limites et éthique
- **Limites.**
  - Seulement deux petits modèles et une seule formulation par méthode.
  - Textes en anglais uniquement.
  - Sur AGIQA-3K, une partie du score vient des grands écarts entre générateurs anciens et récents.
- **Un score n'est pas une vérité.** Le juge sert à trier, il ne remplace pas un contrôle humain. Un générateur entraîné pour lui plaire apprendrait ses failles.
- **Données personnelles.** Les photos Flickr8k ne sont pas redistribuées ici.
- **Confidentialité.** Aucune image n'est envoyée à un service externe.

Détails : [`docs/fiche_modele.md`](docs/fiche_modele.md), [`docs/ethique.md`](docs/ethique.md), [`docs/licences.md`](docs/licences.md).

## Références
- Hodosh, Young, Hockenmaier (2013). *Framing Image Description as a Ranking Task.* JAIR. [Flickr8k]
- Li et al. (2023). *AGIQA-3K: An Open Database for AI-Generated Image Quality Assessment.* IEEE TCSVT.
- Lin et al. (2024). *Evaluating Text-to-Visual Generation with Image-to-Text Generation.* ECCV. [VQAScore]
- Dettmers et al. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS. [NF4]
- Marafioti et al. (2025). *SmolVLM: Redefining small and efficient multimodal models.*

Code sous licence MIT ([`LICENSE`](LICENSE)). Les modèles et les données gardent leur propre licence ([`docs/licences.md`](docs/licences.md)).
