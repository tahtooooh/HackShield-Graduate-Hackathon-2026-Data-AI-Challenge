# Checklist de rendu

## A remettre

- [ ] depot lisible avec instructions d'installation ;
- [ ] prototype executable sur au moins un dossier complet ;
- [ ] schema ou contrat de l'EvidenceStore ;
- [ ] au moins une decision avec citations verifiables ;
- [ ] score de fraude et explication des signaux ;
- [ ] cas d'erreur ou de revue humaine ;
- [ ] evaluation avec protocole et chiffres ;
- [ ] limites, cout, latence et risques ;
- [ ] presentation de 5 a 8 minutes ;
- [ ] aucune donnee personnelle ni secret dans le depot.

## Format de demonstration

Lancer les deux services avec `docker compose up --build -d --wait` après l’initialisation de `.env` décrite dans le [README](README.md#lancer-la-démo). Consulter `docker compose ps`, puis ouvrir le [formulaire](http://127.0.0.1:8765/) et l’[espace agent](http://127.0.0.1:8765/agent).

- **Collision couverte**. Sélectionner **Covered collision** (`CLM-SYN-001`) dans **Sample cases** et envoyer le dossier avec son devis. Le suivi affiche **Covered** et **1 550 €** après la franchise de 300 €. Dans l’onglet **Automatic** de l’espace agent, afficher les preuves, les clauses C-01 et C-05 et la trace.
- **Pièce manquante**. Sélectionner **Missing estimate** (`CLM-SYN-002`) et envoyer le dossier. Le suivi affiche **In review**. Dans **Awaiting review**, lire l’estimation manquante et la clause C-03. Saisir les initiales, choisir une décision après vérification du dossier, renseigner le motif et citer une preuve. Actualiser le suivi pour retrouver la décision de l’agent.

Utiliser `docker compose exec web cat /app/runs/reviewer-key.txt` pour lire la clé locale. **Download decision JSON** fournit la recommandation initiale, la trace et la décision humaine lorsqu’elle existe.

```powershell
docker compose exec web python -m unittest discover -s tests -q
docker compose exec web python -m vericlaim evaluate --output runs/evaluation
```

Le [protocole d’évaluation](training/README.md#final-evaluation) sépare les quatre cas de développement, le réglage des seuils et le test final. Les fichiers de résultats et les images annotées restent dans `runs/` local.

1. Presenter le dossier entrant.
2. Montrer les sorties des specialistes.
3. Montrer l'EvidenceStore et les identifiants de preuves.
4. Afficher la decision, les citations et le score de fraude.
5. Executer un cas degrade et expliquer le comportement attendu.

## Questions de soutenance

- Quelle partie est deterministe et quelle partie est probabiliste ?
- Comment empechez-vous l'arbitre d'utiliser une piece brute ?
- Comment detectez-vous une citation inventee ?
- Quels cas doivent obligatoirement etre transmis a un humain ?
- Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?
