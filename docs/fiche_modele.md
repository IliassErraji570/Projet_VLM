# Fiche du modèle : juge VLM léger

## En bref
| | |
|---|---|
| **Rôle** | Donner un score d'accord entre une image et un texte en anglais : P(oui) entre 0 et 1, et une note de 1 à 5 |
| **Modèle recommandé** | Qwen3.5-0.8B en 4 bits (nf4), avec la question oui/non |
| **Autre modèle testé** | SmolVLM-256M-Instruct |
| **Entraînement** | Aucun. Les poids publiés sont utilisés tels quels, en inférence seulement |
| **Matériel** | GPU NVIDIA avec 1 à 2 Go de mémoire libre ; CPU possible en précision normale seulement |
| **Auteurs** | Imad Bernoussi et Iliass Erraji, projet 7 option B |

## Modèles de base
| Modèle | Source | Révision | Licence |
|---|---|---|---|
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | Apache 2.0 |
| SmolVLM-256M-Instruct | `HuggingFaceTB/SmolVLM-256M-Instruct` | `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` | Apache 2.0 |

## Fonctionnement
1. L'image est réduite à 512 pixels au plus sur son grand côté.
2. Le modèle reçoit l'image et l'une des deux questions suivantes (voir `src/vlm.py`) :
   - **Oui/non** : `Does this image show "<texte>"? Answer with only yes or no.` Le score est P(yes) / (P(yes) + P(no)), lu sur le prochain token.
   - **Note** : une échelle de 1 à 4 (Flickr8k) ou de 1 à 5 (AGIQA) décrite dans le prompt. Le score est la moyenne des chiffres pondérée par leurs probabilités.
3. Aucun texte n'est généré pour noter : le résultat est déterministe.
4. Précisions disponibles :
   - **Normale** : bf16, ou float16 pour Qwen sur les GPU sans bf16 natif.
   - **8 bits** : int8, via bitsandbytes.
   - **4 bits** : nf4, avec calcul en 16 bits.

## Usage prévu
- Trier ou présélectionner des images générées selon leur fidélité au prompt.
- Repérer les légendes sans rapport avec leur image.
- Donner un premier score automatique, avant un contrôle humain.

## Usages à éviter
- Décider seul du sort d'une image, d'un contenu ou d'une personne.
- Servir de récompense pour entraîner un générateur : celui-ci apprendrait les failles du juge.
- Juger des textes dans une autre langue que l'anglais : ce n'est pas évalué.
- Identifier des personnes, ou déduire leur origine, leur santé ou leurs opinions.

## Évaluation
Les données sont **Flickr8k-Expert** (997 couples photo-légende, 3 experts) et **AGIQA-3K** (1 000 images générées).
La mesure est la corrélation de Spearman avec la note humaine moyenne, avec un intervalle à 95 % par bootstrap groupé par image.

| Configuration | Flickr8k | AGIQA-3K | Mémoire | Latence* |
|---|---|---|---|---|
| Qwen 4 bits, oui/non (**recommandé**) | 0,65 | 0,66 | 868 Mo | 108 ms |
| Qwen normal, oui/non | 0,64 | 0,65 | 1 706 Mo | 88 ms |
| SmolVLM normal, oui/non | 0,56 | 0,60 | 522 Mo | 75 ms |
| Experts humains entre eux | 0,82 | n/a | | |
| Qwen, image grise (contrôle) | 0,00 | −0,03 | | |

\* Médiane par image, mesurée sur un GPU de 8 Go avec bf16 natif. Sur une GTX 1650, compter environ 5 s par jugement,
car Qwen utilise là l'implémentation de référence de ses couches d'attention linéaire.

Plus de 97 % de la probabilité du prochain token tombe sur une réponse valide (un chiffre, « yes » ou « no ») dans toutes les configurations.

## Limites connues
- **Accord partiel.** 0,65 contre 0,82 entre humains : le juge se trompe dans les deux sens. Il est parfois trop indulgent sur des objets mal reconnus, parfois trop sévère sur un style demandé.
- **Note chiffrée peu fiable.** Elle est trop généreuse : une légende sans rapport reçoit souvent plus de 3 sur 4. Elle s'effondre en 4 bits. Préférer P(oui).
- **Petit modèle fragile.** SmolVLM en 4 bits tombe à 0,39 sur AGIQA-3K.
- **Effet générateur.** Sur AGIQA-3K, une partie de la corrélation vient des écarts entre générateurs anciens (AttnGAN) et récents (Midjourney). Au sein d'un même générateur, Spearman est compris entre 0,32 et 0,59 (`results/tables/agiqa_by_generator.csv`).
- **Une seule formulation par méthode**, en anglais.

## Biais et éthique
Les données d'entraînement des modèles et les annotateurs reflètent surtout l'anglais et des contextes occidentaux.
Voir [`ethique.md`](ethique.md) et [`licences.md`](licences.md).
