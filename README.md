# De petits VLMs peuvent-ils juger des images comme des humains ?

Projet 7, option B, par Imad Bernoussi et Iliass Erraji. Deux petits modèles vision-langage (Qwen3.5-0.8B et SmolVLM-256M) notent des couples image-texte
en précision normale, 8 bits et 4 bits. Leurs notes sont comparées à celles d'humains. Tout s'exécute en local.

**Pour présenter le projet sur un autre PC : lire [GUIDE_PRESENTATION.md](GUIDE_PRESENTATION.md).**

## Résultats principaux
Corrélation de Spearman avec les humains, avec la question oui/non :

| Modèle | Précision | Photos (Flickr8k) | Images générées (AGIQA) | Poids en mémoire | Latence |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | normale | 0,64 | 0,65 | 1 706 Mo | 88 ms |
| | 8 bits | 0,62 | 0,64 | 1 140 Mo | 261 ms |
| | **4 bits** | **0,65** | **0,66** | **868 Mo** | **108 ms** |
| SmolVLM-256M | normale | 0,56 | 0,60 | 522 Mo | 75 ms |
| | 8 bits | 0,53 | 0,58 | 325 Mo | 289 ms |
| | 4 bits | 0,50 | 0,39 | 237 Mo | 92 ms |

Repère : l'accord entre experts humains est de 0,82 sur Flickr8k. Détails : [report/rapport.pdf](report/rapport.pdf).

## Exécution sur Google Colab
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IliassErraji570/Projet_VLM/blob/main/notebooks/colab.ipynb)

GPU T4 (15 Go). Le notebook installe les dépendances, télécharge les modèles et les données, lance un essai de notation,
refait les tableaux et les figures, puis ouvre la démo avec un lien public (`python demo/app.py --share`).

## Installation locale
Windows, Python 3.12, carte NVIDIA conseillée. Double-cliquer sur `installer.bat` (environ 2 Go à télécharger).

## Commandes
```powershell
.venv\Scripts\python.exe src\download_models.py   # seulement si models/ est absent (2,3 Go)
.venv\Scripts\python.exe src\data.py              # données (0,1 Go)
.venv\Scripts\python.exe src\run_judge.py         # notation, environ 30 min, reprise automatique
.venv\Scripts\python.exe src\evaluate.py          # tableaux
.venv\Scripts\python.exe src\figures.py           # figures
.venv\Scripts\python.exe report\make_report.py    # rapport Word
.venv\Scripts\python.exe report\make_pdf.py       # rapport PDF
.venv\Scripts\python.exe demo\app.py              # démo : http://127.0.0.1:7860
```
Dans VS Code : Terminal → Exécuter la tâche. `run_judge.py` ne refait pas ce qui existe déjà dans `results/scores/`.

## Organisation
`notebooks/` cinq notebooks exécutés · `src/` code · `configs/` paramètres · `data/` fiche des données ·
`results/` notes, tableaux, figures · `demo/` application · `report/` rapport · `presentation/` diapositives et notes · `docs/` licences et éthique
