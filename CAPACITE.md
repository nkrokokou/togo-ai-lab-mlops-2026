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

## Travail restant et montée à 5×

- Relancer avec un générateur sur une autre machine. Tester ensuite une modification de la persistance à la fois. Garder l’engagement de confirmer une requête après écriture durable et remesurer le débit utile, le p95 et les erreurs.
- Exécuter le rescoring des deux millions d’avis pendant que l’API reçoit du trafic. Le délai de 20 minutes exige environ 1 667 avis/s pour le traitement nocturne. Le débit du batch et son effet sur l’API restent à mesurer.
- Pour viser 2 000 req/s en continu et 4 000 req/s en pic, tester des réplicas d’inférence, une persistance durable dimensionnée sur les écritures mesurées et un traitement nocturne isolé. Vérifier les métriques entre réplicas et le comportement lorsque la capacité d’écriture est atteinte.

Le démarrage hors ligne du conteneur, sa taille, la latence unitaire en conditions cibles et le monitoring multiprocessus restent à vérifier.
