# Réflexion éthique

- **Un score n'est pas une vérité.** Le juge automatique approche une moyenne humaine ; il ne doit pas décider seul du sort d'une image ou d'une personne.
- **Personnes.** Flickr8k contient des personnes identifiables. Le projet ne cherche ni à les identifier ni à déduire leur origine, leur santé ou leurs opinions, et les images restent sur la machine.
- **Biais.** Les annotateurs et les données d'entraînement reflètent surtout des textes en anglais et des contextes occidentaux. Les résultats ne se transposent pas directement au français, à l'arabe ou à d'autres cultures visuelles.
- **Optimiser contre le juge.** Un générateur entraîné pour plaire au VLM apprendrait ses failles. Garder un contrôle humain.
- **Confidentialité et coût.** Tout s'exécute en local : aucune image n'est envoyée à un service externe, et le réseau total est plafonné à 5 Go.
