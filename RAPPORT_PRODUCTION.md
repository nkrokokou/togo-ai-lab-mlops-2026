# Rapport de production

## Périmètre et méthode

Le lot d’octobre et novembre 2026 contient 1 500 avis sans annotation de sentiment. Le rejeu sert à vérifier la chaîne de prédiction et à repérer les changements dans les données reçues. Le modèle de référence utilise uniquement le texte. Sous Python 3.11, il a obtenu un F1 macro de 0,914 sur les 518 avis annotés de septembre. [Métriques de référence](baseline-311/metrics.json)

J’ai envoyé les 1 500 avis à `POST /predict` dans l’ordre de leur date d’origine, en conservant l’ordre du fichier en cas d’égalité. Toutes les requêtes ont reçu une réponse HTTP 200. Après arrêt du serveur, le journal SQLite contenait 1 500 identifiants distincts dans l’ordre attendu. Le rapprochement du CSAT différé se fait par `id_avis` et prend la première prédiction enregistrée s’il y en a plusieurs. La date d’origine du CSV reste la référence pour les fenêtres d’observation. [Résultats du rejeu](production/replay_metrics.json)

## Observations

| Mois de l’avis | Avis | Retours CSAT | Couverture | Prédictions négatives |
| --- | ---: | ---: | ---: | ---: |
| Octobre | 804 | 495 | 61,6 % | 302 (37,6 %) |
| Novembre | 696 | 318 | 45,7 % | 293 (42,1 %) |
| Total | 1 500 | 813 | 54,2 % | 595 (39,7 %) |

Les 813 retours ont tous retrouvé leur avis. Parmi les avis appariés, 302 des 319 prédictions négatives correspondent à une note de satisfaction de 1 ou 2. Parmi les 277 prédictions positives, 257 correspondent à une note de 4 ou 5. La couverture diminue de 15,9 points en novembre. Cette variation limite les comparaisons entre répondants des deux mois. Les scores mesurent la satisfaction déclarée. Il faudrait des annotations de sentiment en production pour mesurer la justesse des prédictions. [Jointure et scores détaillés](production/replay_metrics.json)

L’inscription scolaire en ligne était absente des 3 442 avis d’entraînement. Elle représente 27,2 % des avis d’octobre et 25,1 % de ceux de novembre. La part du canal `import_sms` passe de 8,4 % à l’entraînement à environ 23 % en production. Avec le tokenizer du modèle, la part des occurrences hors vocabulaire est de 10,6 % en octobre et de 10,0 % en novembre, contre 0 % sur le jeu de septembre. Environ 80 % de ces occurrences proviennent des avis scolaires chaque mois. La part des prédictions négatives augmente entre octobre et novembre. La cause de ce changement reste à vérifier. [Mesures de dérive](production/drift_metrics.json)

Une réparation d’encodage testée en mémoire sur les 340 SMS fait passer la part des occurrences hors vocabulaire de 19,5 % à 7,3 %. Sur les SMS scolaires, elle reste à 22,2 % après réparation. Vingt prédictions changent. Une annotation humaine à l’aveugle sur ces seuls avis donne 6 accords avant réparation, 13 après et 1 avec aucune des deux prédictions. Sur les 10 avis annotés mixtes, le résultat est de 5 accords avant et 4 après. Un échantillon de 30 SMS stables est prêt pour la relecture. La réparation reste expérimentale et le modèle servi est inchangé. [Expérience d’encodage](production/sms_encoding_metrics.json)

## Recommandations et travail restant

- Vérifier l’encodage à l’entrée du canal SMS. Suivre la part de mots inconnus par service et par canal, notamment pour l’inscription scolaire.
- Afficher la couverture CSAT avec les scores et compléter l’annotation sur un échantillon qui comprend des prédictions stables avant de décider d’une modification du service.
- Le journal, le rejeu et le contrôle de dérive à la demande fonctionnent. L’API expose dans `/metrics` le trafic, les erreurs HTTP et l’histogramme des durées pour un processus. La collecte Prometheus, le tableau de bord, les règles d’alerte et l’agrégation entre processus restent à mettre en place.
