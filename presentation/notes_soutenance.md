# Notes de soutenance (10 minutes) : `soutenance.pdf`

14 diapositives et 2 annexes. Total : 8 min 30 de diapositives et 1 min 30 de démonstration.
Avant d'entrer : lancer `lancer_demo.bat`, évaluer une première image pour charger le modèle et laisser l'onglet ouvert.

## 1. Titre [0:20]
Bonjour. Nous sommes Imad Bernoussi et Iliass Erraji. Notre projet, le projet 7 option B, pose une question simple :
un petit modèle d'IA, qui tourne sur un PC ordinaire, peut-il juger des images comme un humain ?

## 2. Plan [0:10]
Nous allons présenter le problème, les données, la méthode, les résultats, l'application, nos limites, puis faire une démonstration.

## 3. Problématique [0:40]
Pour savoir si une image correspond à sa description, on demande normalement à des humains. C'est fiable, mais lent et coûteux.
Un VLM, un modèle vision-langage, lit à la fois une image et un texte : il pourrait donner une première note automatiquement.
Nous posons trois questions :
- l'accord : le modèle classe-t-il les images comme les humains ?
- la quantification : que perd-on en le compressant en 8 puis en 4 bits ?
- la méthode : vaut-il mieux lui demander une note ou un oui/non ?

## 4. Données [0:40]
Deux jeux déjà notés par des humains, soit 1 997 couples :
- 997 couples photo-légende de Flickr8k-Expert, notés de 1 à 4 par trois experts ;
- 1 000 images générées par IA du jeu AGIQA-3K, notées de 0 à 5.
Le graphique montre que les générateurs anciens, comme AttnGAN, suivent mal le texte, et les récents beaucoup mieux.
Nous n'entraînons aucun modèle : ils sont utilisés tels quels.

## 5. Protocole [0:45]
Chaque couple est noté par deux modèles, Qwen 0,8 milliard de paramètres et SmolVLM 256 millions, chacun en précision normale,
8 bits et 4 bits, avec deux protocoles. On compare ensuite avec les humains par la corrélation de Spearman :
1 veut dire le même ordre que les humains, 0 aucun lien.
Trois contrôles : une image grise pour vérifier que le modèle regarde l'image, l'accord entre experts humains comme repère,
et les mêmes couples pour toutes les configurations.

## 6. Calcul du score [0:40]
Pour la note, on lit la probabilité de chaque chiffre et on fait la moyenne pondérée. Pour le oui/non, on lit la probabilité
du « yes » : c'est P(oui). Aucun texte n'est généré, le résultat est donc continu et toujours le même.
Exemple réel : avec le bon texte, 99,7 % ; avec un texte faux, 0 %.

## 7. Accord [0:45]
Sur les photos, Qwen atteint 0,64 et SmolVLM 0,56. Les experts humains entre eux sont à 0,82 : les modèles sont utiles, mais en dessous.
À gauche, le contrôle : avec une image grise, l'accord tombe à zéro. Le modèle exploite donc vraiment l'image.
Sur les images générées, c'est comparable : 0,65 pour Qwen.

## 8. Protocole oui/non [0:40]
Le oui/non gagne dans les quatre cas sur les images générées. L'écart devient énorme en 4 bits : 0,66 contre 0,41 pour Qwen.
Pour SmolVLM en 4 bits, la note chiffrée ne vaut plus rien.
Nuance : en précision normale sur les photos, les deux méthodes se valent pour Qwen.

## 9. Calibration [0:35]
Les notes chiffrées sont trop généreuses : une légende sans rapport reçoit en moyenne 3,31 sur 4, alors que les experts lui donnent 1,10.
P(oui), lui, va de 2 % pour les pires légendes à 94 % pour les meilleures.
Ces scores servent donc à classer des images, pas à donner une note absolue.

## 10. Quantification [0:45]
En 4 bits, Qwen utilise 49 % de mémoire en moins, et nous ne détectons aucune perte d'accord :
l'intervalle de confiance de l'écart va de −0,01 à +0,02.
Attention : ce n'est pas plus rapide, environ 23 % plus lent, et le 8 bits est trois à quatre fois plus lent.
SmolVLM est plus fragile : il perd 0,21 en 4 bits. Le plus petit modèle a moins de marge.

## 11. Erreurs [0:35]
Trois exemples avec Qwen. À gauche, tout le monde est d'accord sur le panda cuisinier.
Au milieu, Qwen est trop indulgent : 89 % de oui pour des ogres que les humains ne reconnaissent pas.
À droite, trop sévère : 6 % pour des donuts acceptés par les humains, peut-être à cause du style anime demandé, mais c'est une hypothèse.
Ces exemples illustrent les erreurs, ils n'en mesurent pas la fréquence.

## 12. Application [0:30]
Nous avons développé un outil interactif. On donne une image et un texte, on choisit le modèle et la précision,
et on obtient les deux scores, une comparaison des précisions et une légende. Tout tourne en local, sans connexion.
Moins d'1 Go de mémoire, environ 0,1 seconde par note sur une carte de 8 Go ; sur ce PC portable, environ 5 secondes.

## 13. Limites [0:35]
Nous avons étudié deux modèles compacts, avec une seule formulation, en anglais. Les notes chiffrées sont mal calibrées,
et une partie du score vient des écarts entre générateurs anciens et récents. Les temps ont été mesurés sur un seul PC.
Pistes : de plus grands modèles, d'autres formulations dont le français, une calibration sur un petit échantillon humain.

## 14. Conclusion et démonstration [0:30 + 1:30]
Un petit VLM est un bon premier filtre, pas un juge final. Notre recommandation : Qwen en 4 bits, avec la question oui/non.
Merci. Place à la démonstration.

Démonstration :
1. Onglet Évaluer : cliquer sur l'exemple « Accord fort » (le collier étoile de mer), puis Évaluer. Verdict vert, environ 99,7 %.
2. Remplacer le texte par « a red car parked on the beach », puis Évaluer. Verdict rouge, environ 0 %.
3. Remettre le bon texte, onglet Comparer les précisions, puis Comparer. Même score en 4 bits, environ deux fois moins de mémoire.

Si la démo ne marche pas : rester sur la diapositive 14 et donner les résultats. 99,7 % avec le bon texte, 0,0 % avec le faux,
99,8 % et 0,0 % en 4 bits.

## Annexes, seulement si le jury pose la question
- **A1, mémoire et vitesse.** « Pourquoi le 4 bits n'est-il pas plus rapide ? » Les poids sont décompressés pendant le calcul : on gagne de la mémoire, pas du temps.
- **A2, générateurs.** « Le score n'est-il pas gonflé par les vieux générateurs ? » En partie : à l'intérieur d'un même générateur, l'accord n'est que de 0,32 à 0,59.
