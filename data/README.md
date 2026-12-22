# Fiche des données

| Jeu | Contenu utilisé | Notes humaines | Source |
|---|---|---|---|
| Flickr8k-Expert | 500 photos tirées au hasard (graine 42), 2 légendes par photo | 3 experts, de 1 à 4 | `jbrownlee/Datasets` (GitHub) |
| AGIQA-3K | 1 000 images générées tirées au hasard (graine 42) | moyenne (MOS) d'alignement au prompt | `strawhat/agiqa-3k` (Hugging Face) |

- `python src/data.py` télécharge seulement les images utiles : le zip Flickr8k (1,1 Go) est lu par plages HTTP, sans être téléchargé en entier. Chaque image Flickr8k est vérifiée par CRC.
- Les couples (image, sa propre légende) sont exclus de Flickr8k-Expert, comme dans la littérature.
- `network_ledger.json` enregistre le réseau consommé. Le code refuse un téléchargement qui ferait dépasser 5 Go.
- Dossiers `raw/` et `processed/` : recréés par le script, à ne pas partager.
