# Décisions techniques

## Partir de ce qui est disponible à la prédiction

J’ai gardé TF-IDF et une régression logistique comme référence CPU. Le CSAT arrive après la soumission et sert au suivi différé. Passer à un modèle plus lourd aurait introduit une variable supplémentaire avant de comprendre la qualité de l’évaluation et le comportement du service. Un seul pipeline ajusté applique le même traitement à l’évaluation et à l’inférence.

J’ai réservé septembre au test et retiré du jeu d’entraînement les avis antérieurs dont le texte normalisé réapparaît dans ce mois. Le vocabulaire est appris sur les seules lignes d’entraînement. Les annotations ambiguës ont été signalées et les labels d’origine ont été conservés. [Anomalies du kit](ANOMALIES.md)

## Garder une trace exploitable

J’ai choisi SQLite pour obtenir un journal persistant et facile à inspecter sur une machine. L’API confirme une prédiction après sa validation en base. Le journal conserve notamment l’identifiant de l’avis et la version du modèle, sans stocker le texte brut. Pour le CSAT, prendre la première prédiction évite de compter deux fois un avis soumis plusieurs fois. Le benchmark révèle le coût d’une transaction par requête lorsque les écritures se disputent le journal.

## Tester l’encodage à part

La réparation en mémoire rend plus de mots accessibles au modèle. Elle laisse subsister du vocabulaire scolaire inconnu et peut changer le poids des différentes parties d’un avis mixte. J’ai gardé le modèle servi et les labels d’origine. La suite serait de vérifier la source du mauvais encodage et d’annoter aussi les avis dont la classe n’a pas changé. [Observations de production](RAPPORT_PRODUCTION.md)

## Mesurer avant d’optimiser

Le benchmark HTTP montre un écart entre les écritures durables et les réponses reçues par le client. Les chronomètres séparés confirment une forte attente dans l’étape SQLite sous concurrence, avec une inférence voisine de 3 ms au p95. Je referais la mesure avec un générateur séparé et je testerais un seul changement de persistance à la fois. Le rescoring intégral sous trafic tient le délai en local. L’API manque déjà ses objectifs quand elle tourne seule. Il reste à mesurer l’effet du batch sur une API stabilisée. [Mesures de capacité](CAPACITE.md)

## Périmètre livré

Le pipeline, l’API, le journal, le rejeu et les analyses à la demande sont disponibles. L’API expose les métriques HTTP par processus dans `/metrics`. Il reste la conteneurisation avec démarrage hors ligne, la CI, la collecte et l’agrégation des métriques, le tableau de bord, les alertes et la validation des objectifs HTTP pendant le rescoring.
