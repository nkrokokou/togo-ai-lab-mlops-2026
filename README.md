# Test pratique MLOps – Togo AI Lab

Rendu partiel. Le modèle de référence, l’API de prédiction, le journal SQLite, le rejeu chronologique, le contrôle de dérive à la demande, les mesures de capacité et la route `/metrics` sont disponibles.

## Démarrage local

Prérequis : Python 3.11. Les résultats ont été produits avec Python 3.11.18. Depuis la racine de l’archive extraite, ouvrir PowerShell.

```powershell
python --version
python -m venv .venv
$py = Join-Path (Get-Location) '.venv/Scripts/python.exe'
& $py -m pip install -r api/requirements.txt
$env:SENTIMENT_DB_PATH = Join-Path (Get-Location) 'work/predictions.sqlite3'
& $py -B -m uvicorn sentiment_api:app --app-dir api --host localhost --port 8000
```

Le serveur charge l’artefact `baseline-311/sentiment.joblib` inclus. Depuis un autre terminal, vérifier les trois routes.

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/model-info
$avis = @{id_avis = 'DEMO-01'; text = 'La demarche a ete facile et rapide.'}
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType 'application/json' -Body ($avis | ConvertTo-Json)
```

Pendant que l’API tourne, lire les compteurs et les durées au format Prometheus. Rejouer la requête de prédiction et refaire cette lecture pour voir évoluer les valeurs.

```powershell
(Invoke-WebRequest -UseBasicParsing http://localhost:8000/metrics).Content -split "`n" |
  Select-String 'sentiment_http_.*(total|_count).*route="/predict"'
```

Les compteurs et l’histogramme sont locaux au processus et repartent à zéro au redémarrage. Les lectures de `/metrics` sont exclues.

Arrêter le serveur avec Ctrl+C. Le journal du démarrage manuel reste dans `work/predictions.sqlite3`. Pour lancer les tests depuis la racine.

```powershell
& $py -B -m unittest discover -s api -v
& $py -B -m unittest discover -s baseline -v
```

Sur un système avec un shell POSIX, le Python de l’environnement virtuel est `.venv/bin/python`. Le lanceur de charge avec limites de ressources est spécifique à Windows.

## Reproduction des résultats

Utiliser le dossier `data` du **kit candidat fourni avec le test**. L’archive de rendu contient des résultats agrégés et le modèle entraîné. Les CSV bruts, les journaux SQLite et les fichiers de préparation à l’entretien restent à part.

```powershell
$kit = 'CHEMIN_VERS_KIT_CANDIDAT'
$train = Join-Path $kit 'data/avis_citoyens.csv'
$lot = Join-Path $kit 'data/lot_production_2026-11.csv'
$csat = Join-Path $kit 'data/csat_differe_2026-11.csv'
& $py -B baseline/train_baseline.py --data $train --output work/retraining
$rejeu = & $py -B api/run_full_replay.py --api api --lot $lot --csat $csat `
  --output work/replay_metrics.json | ConvertFrom-Json
& $py -B baseline/check_drift.py --training $train --lot $lot `
  --journal $rejeu.journal --model baseline-311/sentiment.joblib `
  --output work/drift_metrics.json
```

Le rejeu démarre sa propre API sur un port local et ouvre un journal neuf. L’entraînement de reproduction écrit dans `work/retraining` et préserve le modèle mesuré. `baseline/metrics.json` correspond au premier entraînement sous Python 3.12. `baseline-311/` contient le modèle et les métriques du run sous Python 3.11, utilisés pour le rejeu et le benchmark.

Sous PowerShell, avec k6 installé, reproduire les deux paliers et le chronométrage des composants.

```powershell
$k6 = (Get-Command k6).Source
& $py -B benchmark/run_windows.py --api api --model baseline-311/sentiment.joblib `
  --k6 $k6 --scratch work/benchmark --output work/baseline_capacity.json
& $py -B benchmark/time_components.py --api api --model baseline-311/sentiment.joblib `
  --scratch work/benchmark --output work/component_timing.json
```

## Rapports

- [ANOMALIES.md](ANOMALIES.md)
- [RAPPORT_PRODUCTION.md](RAPPORT_PRODUCTION.md)
- [CAPACITE.md](CAPACITE.md)
- [DECISIONS.md](DECISIONS.md)

Le [test de rescoring sous trafic](CAPACITE.md#rescoring-des-deux-millions-davis-sous-trafic) complète le benchmark. Les deux millions d’avis ont été traités en 5 min 37 s. L’API n’a pas tenu les objectifs à 400 req/s proposées.

Il reste la livraison conteneurisée, la CI, la collecte Prometheus, le tableau de bord et les alertes, puis une nouvelle mesure HTTP après optimisation pour valider la cohabitation avec le batch.
