# Capacité de la version de référence

## Configuration et reproduction

J’ai testé l’API FastAPI avec un processus Uvicorn et la journalisation SQLite actuelle, qui valide une transaction par prédiction. Le poste Windows dispose d’un Intel Core i5-8350U et de huit processeurs logiques. Un Job Object limite le serveur à quatre processeurs logiques et à 8 Gio de mémoire engagée. k6 utilise les quatre autres processeurs logiques. Le système et le disque restent partagés. Le résultat décrit cette configuration locale. Le benchmark de référence a précédé l’ajout de la route `/metrics`. Son coût sous charge reste à mesurer. [Configuration et mesures HTTP](benchmark/baseline_capacity.json)

Le scénario k6 programme des arrivées à débit constant. Après 15 secondes de chauffe à 80 requêtes/s, il enchaîne cinq minutes à 400 puis cinq minutes à 800 requêtes/s, avec quatre secondes de grâce entre les phases. Le délai d’attente client est de trois secondes. Chaque exécution utilise un nouveau journal SQLite.

Depuis la racine du rendu, avec Python 3.11, [les dépendances de l’API](api/requirements.txt) et k6 installés.

```powershell
$k6 = (Get-Command k6).Source
python -B benchmark/run_windows.py --api api `
  --model baseline-311/sentiment.joblib --k6 $k6 `
  --scratch work/benchmark --output work/benchmark/baseline_reproduction.json
```

Le [scénario k6](benchmark/load.js) décrit les requêtes. Le [script de chronométrage](benchmark/time_components.py) reprend les mêmes chemins d’API et de modèle et écrit ses mesures dans le fichier passé à `--output`.

## Mesures avant optimisation

| Mesure | Palier 400 req/s | Palier 800 req/s |
| --- | ---: | ---: |
| Requêtes prévues | 120 000 | 240 000 |
| Requêtes lancées | 106 904 | 225 533 |
| Itérations non lancées | 13 097 | 14 467 |
| Réponses HTTP 200 | 129 (0,43/s) | 0 |
| Échecs de transport parmi les requêtes lancées | 99,88 % | 100 % |
| p95 des réponses HTTP 200 | 2 634 ms sur 129 réponses | Indisponible |
| Prédictions enregistrées dans SQLite | 38 160 | 6 469 |

La somme des requêtes lancées et des itérations non lancées diffère d’une unité du total théorique au palier 400. Le p95 porte uniquement sur les HTTP 200. La cible soutenue de moins de 150 ms au p95 et de moins de 0,5 % d’erreurs n’est pas atteinte. Au pic, le serveur est resté actif et a écrit des prédictions, tandis que k6 n’a reçu aucune réponse réussie. Le pic de mémoire engagée du serveur est de 2,37 Gio.

Les logs indiquent 246 erreurs de verrou SQLite, ainsi que des refus de connexion, des délais dépassés et des conflits d’adresse de socket côté générateur. Le nombre de lignes SQLite montre que certaines opérations ont atteint le journal malgré l’absence de réponse reçue. Le partage du poste limite l’attribution des échecs de transport à une cause précise.

## Diagnostic hors HTTP

Chaque niveau a mesuré 1 200 appels sur deux séries, avec le modèle et la fonction d’écriture existants. Un journal neuf a été utilisé par série.

| Threads concurrents | Inférence p95 | Écriture SQLite p95 | Erreurs de verrou |
| ---: | ---: | ---: | ---: |
| 1 | 2,72 ms | 65,1 ms | 0 |
| 8 | 2,66 ms | 193,4 ms | 0 |
| 32 | 3,15 ms | 1 589,4 ms | 6 |

L’écriture inclut l’ouverture de la connexion, l’insertion, la validation de la transaction et la fermeture. Son p95 augmente fortement sous concurrence, tandis que celui de l’inférence reste voisin de 3 ms. Ces mesures isolent la contention de persistance. Elles ne décomposent pas le p95 HTTP. [Détail des six séries](benchmark/component_timing.json)

## Rescoring des deux millions d’avis sous trafic

Un essai complémentaire a été réalisé après la première remise, à partir de la version servie avec `/metrics`. Le script fourni dans le kit génère les deux millions d’avis. L’API et le batch partagent quatre processeurs logiques et un plafond de 8 Gio de mémoire engagée. k6 tourne sur les quatre autres processeurs logiques du même poste Windows. Le disque et le système sont partagés. Les métriques HTTP sont mesurées par k6. [Résultats agrégés](benchmark/rescoring_capacity.json)

J’ai mesuré l’API seule pendant cinq minutes, puis relancé une API avec un journal neuf. Le batch a démarré au début du palier à 400 req/s proposées. Il a lu le CSV, chargé le modèle, prédit par lots de 512 et écrit un CSV de sorties synchronisé sur disque. J’ai vérifié les deux millions de lignes, la séquence des identifiants et les classes de sortie. Le trafic a couvert le traitement et le contrôle des sorties.

| Mesure | API seule | API avec rescoring intégral |
| --- | ---: | ---: |
| Durée du palier à 400 req/s proposées | 5 min | 6 min 04 s |
| Requêtes lancées par k6 | 113 770 | 140 820 |
| Réponses HTTP 200 reçues | 130 (0,43/s) | 187 (0,51/s) |
| p95 sur les réponses HTTP 200 | 2 902 ms | 2 868 ms |
| Échecs parmi les requêtes lancées | 99,89 % | 99,87 % |
| Durée du batch | — | 5 min 37 s |
| Prédictions du batch vérifiées | — | 2 000 000 |

Le batch a tenu le délai de 20 minutes. Son débit de bout en bout atteint environ 5 937 avis/s, contre les 1 667 avis/s requis. L’API n’a pas tenu les 400 req/s en sortie ni les objectifs de moins de 150 ms au p95 et de moins de 0,5 % d’erreurs. Le p95 porte sur les seules réponses réussies. Les échecs sont principalement des erreurs de transport. Les deux essais sont déjà en forte difficulté côté HTTP. Avec le générateur sur le même poste, la comparaison ne permet pas d’isoler l’effet du batch ni de valider l’exigence de cohabitation.

### Reproduire l’essai

Depuis la racine du dépôt, utiliser Python 3.11 avec les dépendances de l’API, k6, et un environnement disposant de NumPy et pandas pour le générateur du kit.

```powershell
$kit = 'CHEMIN_VERS_KIT_CANDIDAT'
New-Item -ItemType Directory -Path work -Force | Out-Null
python "$kit/charge/generer_historique.py" "$kit/data/avis_citoyens.csv" work/historique.csv
$k6 = (Get-Command k6).Source
python -B benchmark/run_rescoring.py --history work/historique.csv --k6 $k6 `
  --scratch work/benchmark --output work/rescoring_capacity.json
```

Le lanceur utilise [le scénario k6](benchmark/rescoring_load.js) et [le traitement par lots](benchmark/score_history.py). Il conserve ses journaux et le CSV prédit dans un dossier de travail par exécution.

## Travail restant et montée à 5×

- Relancer avec un générateur sur une autre machine. Tester ensuite une modification de la persistance à la fois. Garder l’engagement de confirmer une requête après écriture durable et remesurer le débit utile, le p95 et les erreurs.
- Refaire la comparaison avec un générateur séparé après stabilisation de l’API. Vérifier les objectifs HTTP et le délai du batch dans le même essai, à trafic proposé et ressources identiques.
- Pour viser 2 000 req/s en continu et 4 000 req/s en pic, tester des réplicas d’inférence, une persistance durable dimensionnée sur les écritures mesurées et un traitement nocturne isolé. Vérifier les métriques entre réplicas et le comportement lorsque la capacité d’écriture est atteinte.

Le démarrage hors ligne du conteneur, sa taille, la latence unitaire en conditions cibles et le monitoring multiprocessus restent à vérifier.
