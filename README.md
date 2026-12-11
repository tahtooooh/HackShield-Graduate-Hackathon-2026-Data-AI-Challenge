# VeriClaim · APOLLO

Prototype de traitement des sinistres automobiles. L’assuré dépose son dossier et suit sa décision. L’agent traite les dossiers en revue humaine ou fraude à partir des preuves et des clauses citées.

| Dépôt d’un sinistre | Revue d’un dossier |
| --- | --- |
| [![Formulaire de dépôt avec le cas de collision couvert](docs/screenshots/claimant.png)](docs/screenshots/claimant.png) | [![Espace agent avec les signaux de fraude et les citations](docs/screenshots/reviewer.png)](docs/screenshots/reviewer.png) |

## Lancer la démo

Avec Docker Desktop ouvert, exécuter depuis la racine du dépôt sous PowerShell.

```powershell
if (-not (Test-Path .env)) {
    if (Test-Path .env.vericlaim) {
        Copy-Item .env.vericlaim .env
    } else {
        ('POSTGRES_PASSWORD=' + [guid]::NewGuid().ToString('N')) | Set-Content -Encoding ascii .env
    }
}
docker compose up --build -d --wait
```

1. Ouvrir le [formulaire de sinistre](http://127.0.0.1:8765/) et choisir un dossier dans **Sample cases**.
2. Pour essayer l’analyse visuelle, joindre une photo JPEG ou PNG, puis renseigner **Main damage reported**. **Run the fraud model** active le profil historique facultatif.
3. Ouvrir l’[espace agent](http://127.0.0.1:8765/agent). Après revue, choisir une décision, saisir le motif et citer une preuve. Le résultat apparaît dans le suivi de l’assuré.

Le service génère la clé de l’agent au démarrage. Lire la clé depuis le conteneur.

```powershell
docker compose exec web cat /app/runs/reviewer-key.txt
```

Pour la démo lancée directement depuis Python, ouvrir `runs/reviewer-key.txt` dans le projet. La clé est générée au premier démarrage.

Pour inspecter PostgreSQL depuis la machine locale, utiliser `127.0.0.1:55432`, la base et l’utilisateur `vericlaim`, et le mot de passe généré dans `.env`. La revue des dossiers se fait depuis l’interface web.

`docker compose down` arrête les services et conserve les dossiers. Si le port 8765 est occupé, définir `VERICLAIM_PORT` dans `.env`. En cas d’échec au démarrage, consulter `docker compose ps` et `docker compose logs web db`. Réutiliser le mot de passe du volume PostgreSQL existant.

Les checkpoints sont montés en lecture seule depuis `models/`. Pour sélectionner un autre dossier local, définir `VERICLAIM_MODEL_DIR` dans `.env`. Une photo déposée sans modèle utilisable est envoyée en revue humaine. Le formulaire et le devis restent disponibles.

## Architecture

![Architecture locale de VeriClaim et services Docker Compose](docs/diagrams/architecture.svg)

[Source draw.io de l’architecture](docs/diagrams/architecture.drawio)

Le service `web` sert React et l’API Flask avec Waitress. Il charge les deux modèles sur CPU. Le service `db` stocke les évaluations, les photos et les décisions dans PostgreSQL. L’entraînement des modèles se fait séparément. [Entraînement et export](training/README.md)

## Parcours d’un dossier

![Flux de traitement, de la déclaration aux décisions automatique et humaine](docs/diagrams/claim-workflow.svg)

[Source draw.io du parcours](docs/diagrams/claim-workflow.drawio)

Le formulaire, le devis et l’analyse de la photo alimentent l’EvidenceStore. L’arbitre lit les seules preuves structurées validées. Le score documentaire peut orienter un dossier vers la revue fraude. Une photo contradictoire ou non concluante déclenche une revue humaine en l’absence d’un motif de revue prioritaire. Le score historique reste consultatif.

Les devis acceptés sont des fichiers TXT ou des PDF avec une couche texte. Chaque pièce est limitée à 8 Mo. Le contrat de démonstration et les dossiers fournis sont synthétiques.

## Vérifier les cas fournis

```powershell
docker compose exec web python -m unittest discover -s tests -q
docker compose exec web python -m vericlaim evaluate --output runs/evaluation
```

| Cas | Décision attendue | Routage |
| --- | --- | --- |
| Couvert lors d’un choc (`CLM-SYN-001`) | Couvert, 1 550 € après franchise | Automatique |
| Devis manquant (`CLM-SYN-002`) | Indéterminé | Revue humaine |
| Documents contradictoires (`CLM-SYN-003`) | Indéterminé | Revue fraude |
| Panne mécanique (`CLM-SYN-004`) | Non couvert | Automatique |

Les quatre cas ci-dessus servent à vérifier le flux de développement. Le test final de segmentation utilise 256 autres photos VehiDE. Le modèle photo livré obtient **32,21 % d’IoU moyen** et **47,52 % de Dice moyen**, contre **24,21 %** et **37,58 %** pour le checkpoint précédent. Le modèle historique de fraude atteint **10,62 % de précision**, **86,85 % de rappel** et **18,93 % de F1** sur 4 083 dossiers de 1996. [Protocole, latences et limites](training/README.md#final-evaluation)

Sur les quatre dossiers de développement, la vérification locale a mesuré **3,79 ms** en moyenne et **4,38 ms** au p95 pour le traitement seul. Les appels à des API externes coûtent **0 €** par dossier. Le coût de la machine et de l’électricité reste à mesurer.

## Tester les modèles de dommage et de fraude

La section [Lancer la démo](#lancer-la-démo) charge les checkpoints de [models/](models/). Pour lancer le même prototype sans les conteneurs, utiliser Python 3.13 et Node.js 22.

```powershell
py -3.13 -m venv .venv-vision-torch
.\.venv-vision-torch\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv-vision-torch\Scripts\python.exe -m pip install -r requirements-web-fraud.txt
npm --prefix web ci
npm --prefix web run build
.\.venv-vision-torch\Scripts\python.exe -m vericlaim.web --damage-model models/damage.pt --fraud-model models/fraud.joblib
```

## Kit du hackathon

[Sujet](BRIEF.md) · [Architecture de référence](ARCHITECTURE.md) · [Données](DATASETS.md) · [Évaluation](EVALUATION.md) · [Rendu](SUBMISSION.md)

[Rapport PDF de l’équipe APOLLO](report/APOLLO-VeriClaim-Report.pdf)
