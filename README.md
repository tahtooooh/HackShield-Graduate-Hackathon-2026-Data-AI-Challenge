# VeriClaim · APOLLO

Prototype de traitement des sinistres automobiles. L’assuré dépose son dossier et suit sa décision. L’agent traite les dossiers en revue humaine ou fraude à partir des preuves et des clauses citées.

## Lancer la démo

Avec Docker Desktop ouvert, exécuter depuis la racine du dépôt sous PowerShell.

```powershell
if (-not (Test-Path .env.vericlaim)) {
    ('POSTGRES_PASSWORD=' + [guid]::NewGuid().ToString('N')) | Set-Content -Encoding ascii .env.vericlaim
}
docker compose --env-file .env.vericlaim up --build -d --wait
```

1. Ouvrir le [formulaire de sinistre](http://127.0.0.1:8765/) et choisir un dossier dans **Sample cases**.
2. Pour essayer l’analyse visuelle, joindre une photo JPEG ou PNG, puis renseigner **Main damage reported**. **Run the fraud model** active le profil historique facultatif.
3. Ouvrir l’[espace agent](http://127.0.0.1:8765/agent). Après revue, choisir une décision, saisir le motif et citer une preuve. Le résultat apparaît dans le suivi de l’assuré.

Le service génère la clé de l’agent au démarrage. Lire la clé depuis le conteneur.

```powershell
docker compose --env-file .env.vericlaim exec web cat /app/runs/reviewer-key.txt
```

`docker compose --env-file .env.vericlaim down` arrête les services et conserve les dossiers. Si le port 8765 est occupé, définir `VERICLAIM_PORT` avant le lancement et ouvrir l’interface sur ce port.

## Architecture

![Architecture locale de VeriClaim et services Docker Compose](docs/diagrams/architecture.svg)

[Source draw.io de l’architecture](docs/diagrams/architecture.drawio)

Le service `web` sert React et l’API Flask avec Waitress. Il charge les deux modèles sur CPU. Le service `db` stocke les évaluations, les photos et les décisions dans PostgreSQL. L’entraînement des modèles se fait séparément. [Entraînement et export](training/README.md)

## Parcours d’un dossier

![Flux de traitement, de la déclaration aux décisions automatique et humaine](docs/diagrams/claim-workflow.svg)

[Source draw.io du parcours](docs/diagrams/claim-workflow.drawio)

Le formulaire, le devis et l’analyse de la photo alimentent l’EvidenceStore. L’arbitre lit les preuves structurées et produit une décision dont les citations sont validées. Le score documentaire oriente les contradictions vers la revue fraude. Un désaccord entre le dommage déclaré et le masque, combiné au score du modèle historique, peut déclencher une revue humaine.

Les devis acceptés sont des fichiers TXT ou des PDF avec une couche texte. Chaque pièce est limitée à 8 Mo. Le contrat de démonstration et les dossiers fournis sont synthétiques.

## Vérifier les cas fournis

```powershell
docker compose --env-file .env.vericlaim exec web python -m unittest discover -s tests -q
docker compose --env-file .env.vericlaim exec web python -m vericlaim evaluate --output runs/evaluation
```

| Cas | Décision attendue | Routage |
| --- | --- | --- |
| Couvert lors d’un choc (`CLM-SYN-001`) | Couvert, 1 550 € après franchise | Automatique |
| Devis manquant (`CLM-SYN-002`) | Indéterminé | Revue humaine |
| Documents contradictoires (`CLM-SYN-003`) | Indéterminé | Revue fraude |
| Panne mécanique (`CLM-SYN-004`) | Non couvert | Automatique |

Le modèle photo distingue sept types de dommages. Le score IoU moyen est de **30,23 %** sur 256 photos VehiDE tenues à l’écart de l’entraînement et du réglage des seuils.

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
