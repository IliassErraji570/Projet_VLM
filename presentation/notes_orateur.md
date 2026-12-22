# Notes pour la présentation (10 minutes)

## 1. De petits modèles vision-langage peuvent-ils juger des images comme des humains ?

[0:30] Bonjour. Notre projet pose une question simple : est-ce qu'un petit modèle d'IA, qui tourne sur un PC ordinaire, peut noter des images comme le ferait un humain ?

Nous avons travaillé sur l'option B du projet 7 : comparer le jugement d'un VLM avec celui d'humains.

## 2. Noter des images à la main est fiable, mais lent et coûteux

[1:00] Pour savoir si une image générée correspond à sa description, on demande normalement à des humains de la noter. C'est fiable, mais lent et cher.

Un VLM, un modèle vision-langage, lit à la fois une image et un texte. Il pourrait donner une première note automatiquement.

Nous posons trois questions. Un : est-il d'accord avec les humains ? Deux : que perd-on si on le compresse ? Trois : comment faut-il lui poser la question ?

## 3. Deux petits modèles notent près de 2 000 couples image-texte

[1:15] Nous utilisons deux jeux de données déjà notés par des humains : 500 photos de Flickr8k, soit 997 couples photo-légende notés par trois experts, et 1 000 images générées par IA du jeu AGIQA-3K.

Deux modèles les notent : Qwen, 0,8 milliard de paramètres, et SmolVLM, environ 256 millions. Chacun est testé en précision normale, en 8 bits et en 4 bits.

On compare ensuite les classements avec la corrélation de Spearman : 1 veut dire le même ordre que les humains, 0 aucun lien.

Nous n'entraînons aucun modèle, et tout tourne sur une carte graphique de 8 Go.

## 4. Les deux modèles suivent le jugement humain, sans l'égaler

[1:30] Voici l'accord avec les humains sur les photos, avec la question oui/non.

Qwen atteint 0,64 et SmolVLM 0,56. Les experts humains entre eux sont à 0,82 : les modèles sont donc utiles, mais en dessous.

À gauche, un contrôle important, sans barre visible car il vaut zéro. On donne à Qwen une image toute grise : la corrélation tombe à zéro. Cela montre qu'il regarde vraiment l'image et ne devine pas à partir du texte.

Sur les images générées par IA, les résultats sont proches : 0,65 pour Qwen et 0,60 pour SmolVLM.

Si on demande : le repère des experts compare un expert à la moyenne des deux autres, ce n'est donc pas un plafond exact.

## 5. La question oui/non est plus fiable qu'une note chiffrée

[1:15] La façon de poser la question change tout. Nous avons testé deux méthodes : demander une note de 1 à 5, ou demander « est-ce que cette image montre ceci, oui ou non ? » et lire la probabilité du oui.

Sur les images générées, le oui/non gagne dans les quatre cas. L'écart devient énorme en 4 bits : pour Qwen, 0,41 contre 0,66. Pour SmolVLM, la note chiffrée ne vaut plus rien, alors que le oui/non garde un lien avec les humains.

En plus, les notes chiffrées sont trop généreuses. Sur les photos, même une légende sans rapport reçoit souvent plus de 3 sur 4.

Nuance : en précision normale sur les photos, les deux méthodes se valent pour Qwen.

## 6. Qwen en 4 bits : même accord, deux fois moins de mémoire

[1:15] La quantification stocke les poids du modèle sur moins de bits.

Pour Qwen en 4 bits, la mémoire baisse de 49 %, et nous ne détectons aucune perte d'accord avec les humains.

Attention : cela ne va pas plus vite. Le 4 bits est environ 23 % plus lent, et le 8 bits trois à quatre fois plus lent. Le 8 bits est donc le moins intéressant.

SmolVLM supporte moins bien la compression : sur les images générées, il passe de 0,60 à 0,39. Le plus petit modèle a moins de marge.

## 7. Le meilleur juge se trompe encore, dans les deux sens

[1:00] Trois exemples avec Qwen en précision normale.

À gauche, tout le monde est d'accord : c'est bien un panda cuisinier.

Au milieu, Qwen est trop indulgent : il dit oui à 89 % pour des ogres que les humains ne reconnaissent pas, avec une note de 0,85 sur 5.

À droite, il est trop sévère : les humains acceptent ces donuts, mais Qwen dit presque non. Le prompt demandait un style anime, ce qui peut l'expliquer, mais c'est une hypothèse.

Ces exemples ont été choisis pour illustrer les erreurs. Ils ne mesurent pas leur fréquence.

## 8. Démonstration

[1:30] Avant la présentation : lancer lancer_demo.bat et évaluer une première image, pour que le modèle soit déjà chargé.

1. Onglet Évaluer : cliquer sur l'exemple de l'étoile de mer (note humaine 4,0 / 5), puis sur Évaluer. Verdict vert, P(oui) proche de 100 %.

2. Remplacer le texte par « a red car parked on the beach », puis Évaluer : verdict rouge, P(oui) près de zéro.

3. Remettre le bon texte, onglet Comparer les précisions, puis Comparer : même P(oui) en 4 bits, avec environ deux fois moins de mémoire.

Sur une GTX 1650, compter environ 5 secondes par jugement avec Qwen, et 15 secondes pour la comparaison.

Écrire les textes en anglais.

SI LA DÉMO NE MARCHE PAS : montrer l'image de la diapositive et donner nos résultats. P(oui) vaut 99,7 % avec le bon texte et 0,0 % avec le texte faux. En 4 bits : 99,8 % et 0,0 %. Puis passer à la conclusion.

## 9. Un premier filtre utile, pas un juge final

[0:45] Pour conclure : un petit VLM peut aider à trier des images, mais ne remplace pas les humains.

Notre recommandation : Qwen en 4 bits, avec la question oui/non. Moins d'1 Go de mémoire et environ un dixième de seconde par note.

Nos limites : seulement deux petits modèles, une seule formulation par méthode, en anglais. Et une partie du score vient des grands écarts entre générateurs anciens et récents.

La suite : tester d'autres formulations, dont le français, et corriger les notes avec un petit échantillon humain.

Merci. Nous sommes prêts pour vos questions.
