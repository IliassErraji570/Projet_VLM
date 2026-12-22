# Guide pour présenter le projet

## Avant le jour J (au moins la veille)
1. Dézippez le dossier sur le disque du PC (pas sur la clé USB). Prévoyez environ 7 Go libres.
2. Installez **Python 3.12** depuis python.org s'il n'est pas déjà là.
3. Double-cliquez sur `installer.bat` (environ 2 Go à télécharger, une seule fois).
4. Double-cliquez sur `lancer_demo.bat` et faites un essai complet. Ensuite, la démo marche sans internet.

## Les diapositives (10 minutes)
- `presentation/presentation.pptx` : 9 diapositives, avec les notes et le temps conseillé dans le mode Présentateur.
- `presentation/presentation.pdf` : les mêmes diapositives, si PowerPoint n'est pas installé.
- `presentation/notes_orateur.md` : le texte à dire, à lire ou à imprimer.

## Le jour J
- Lancez `lancer_demo.bat` quelques minutes avant et notez une première image : le premier calcul charge le modèle.
- Écrivez les textes à comparer **en anglais** : les modèles sont évalués en anglais dans ce projet.
- Démonstration conseillée : une image, un bon texte, puis un mauvais texte, puis le même essai en 4 bits.

## Si la démo ne marche pas
Tout ceci s'ouvre sans rien installer : le rapport dans `report/`, les figures dans `results/figures/`.
Les notebooks de `notebooks/` s'ouvrent dans VS Code avec leurs résultats déjà affichés.

## Problèmes
- **« An Application Control policy has blocked this file »** : c'est Smart App Control, une protection de Windows 11.
  PyTorch n'est pas signé numériquement. La désactiver affaiblit la protection de tout le PC et, selon la version
  de Windows, la réactiver peut exiger une réinitialisation : lisez la page de réglage avant de choisir.
  Si vous préférez la garder, présentez avec le rapport, les figures et les notebooks.
- **Carte NVIDIA non détectée** : mettez à jour le pilote NVIDIA. Sinon, choisissez la précision normale.
- **Mémoire GPU insuffisante** : fermez les autres programmes, ou choisissez SmolVLM ou la version 4 bits.

## Images des jeux de données
Elles ne sont pas dans l'archive, car les photos de Flickr8k ne doivent pas être redistribuées. La démo marche avec
vos propres images. Pour relancer les expériences : `.venv\Scripts\python.exe src\data.py` (environ 0,1 Go).
