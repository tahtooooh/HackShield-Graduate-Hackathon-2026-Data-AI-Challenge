# VeriClaim Hackathon

## APOLLO - implementation locale

Une premiere chaine executable est disponible dans `vericlaim/`. Elle traite
les formulaires JSON, les devis texte fournis et les PDF avec une couche texte.
Elle construit l'EvidenceStore, applique les clauses du contrat synthetique,
calcule un risque heuristique et produit une decision avec des preuves citees.
Cette version fonctionne sans telecharger VehiDE et sans cle API.

### Installation et lancement

Prerequis : Python 3.11 ou plus recent. Depuis la racine du depot, sous Windows :

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m vericlaim run
.\.venv\Scripts\python.exe -m vericlaim evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Si `py` n'est pas disponible, utiliser le chemin de votre executable Python
pour la premiere commande. Sous Linux/macOS, creer l'environnement avec
`python3 -m venv .venv`, puis utiliser `.venv/bin/python` pour les commandes.

Pour traiter un seul dossier :

```powershell
.\.venv\Scripts\python.exe -m vericlaim run --claim-id CLM-SYN-003 --output runs/claim-demo
```

Par defaut, les dossiers JSON par sinistre sont ecrits dans `results/claims/`.
La commande produit aussi `results/example-decision.json`. La commande
`evaluate` ajoute `results/metrics.json`. Ces fichiers sont generes localement.
Chaque dossier contient les preuves, la decision, les erreurs et les etapes
de traitement. La commande `evaluate` retourne un code non nul si un resultat
attendu n'est pas obtenu. Les entrees/sorties invalides sont signalees avec
un code de sortie 2 et un message JSON sur stderr. Une citation introuvable
renvoie le statut `citation_invalid`. Une piece sans texte lisible porte
l'etat `low_quality` et part en revue humaine.

### Premiers playgrounds

```powershell
.\.venv\Scripts\python.exe -m playgrounds
```

Trois notebooks permettent d'explorer les dossiers, les regles de fraude et de
couverture, puis les annotations VehiDE. Voir [playgrounds/README.md](playgrounds/README.md)
pour les commandes et les dependances optionnelles. Aucun modele n'est encore
entraine par ces playgrounds.

L'entrainement des modeles est documente dans [training/README.md](training/README.md).

### Architecture implementee

`Formulaire + pieces -> extraction -> EvidenceStore valide -> clauses et
signaux de fraude -> arbitre -> decision JSON validee`.

L'orchestrateur est deterministe. L'arbitre ne recoit que l'EvidenceStore et
n'ouvre aucun fichier. Les tests verifient cette frontiere, le rejet des
citations inexistantes et les calculs de franchise. Le schema fourni de
l'EvidenceStore reste inchange ; `contracts/decision.schema.json` valide les
sorties de decision.

Le code est organise par responsabilite :

| Module | Role |
| --- | --- |
| `pipeline.py` | Enchainement fixe des etapes et trace des executions |
| `extraction.py` | Lecture des formulaires, polices, pieces et clauses |
| `evidence.py` | Construction et recherche des preuves |
| `fraud.py` | Signaux de fraude et controle de coherence |
| `arbitration.py` | Decision a partir des seules preuves structurees |
| `validation.py` | Schemas, citations, routage et montant indemnise |
| `money.py` | Validation des montants et calcul de franchise |
| `evaluation.py` | Comparaison des sorties aux resultats attendus |
| `cli.py` | Commandes de lancement et fichiers de sortie |
| `settings.py` | Chemins par defaut et seuil de revue |

Les conventions de code demandees pour la suite du projet sont dans `AGENTS.md`.

### Fraude et limites de cette premiere version

- Le score n'est pas une probabilite : 0,40 pour un ecart de montant superieur
  a `max(100 EUR, 20 % du devis)`, et 0,45 si le devis precede le sinistre.
  Un meme type de signal ne compte qu'une fois. Le seuil de revue fraude est 0,40.
- Ces comparaisons portent sur les dossiers de collision. La panne mecanique
  exclue du cas 004 est traitee avec C-02 ; son devis reutilise n'est pas interprete
  comme une preuve de fraude. Une piece manquante seule n'augmente pas le score.
- Si la declaration limite le choc a une piece connue (pare-chocs, porte ou
  aile) et que le devis indique uniquement d'autres pieces connues, le dossier
  part en revue humaine. La decision cite les deux sources sans ajouter de
  points de fraude.
- La recherche de clauses est une selection deterministe des identifiants du
  contrat synthetique fourni, pas un RAG general sur des contrats arbitraires.
  Les regles doivent etre adaptees et reevaluees pour tout autre contrat.
- Les SVG sont lus uniquement comme metadonnees de demonstration. Il n'y a
  encore ni modele de vision, ni evaluation VehiDE, ni OCR de PDF scannes.
- L'extracteur de devis reconnait les champs textuels du starter et leurs
  equivalents anglais simples ; les autres formats partent en revue humaine.
- La confiance est un indicateur de sources, pas une probabilite calibree.
  Le score de fraude nul signifie qu'aucun signal implemente n'a ete detecte.
- Le dossier `sample-claim/claim.json` contient une police sans dates de validite :
  cette version le transmet a un humain au lieu d'inventer ces dates. Le dossier
  complet de demonstration automatique est `CLM-SYN-001` du pack synthetique.
- Les quatre cas fournis sont des cas de developpement. Les chiffres dans
  `results/metrics.json` ne prouvent pas une generalisation sur des cas inconnus.
  Une evaluation separee et le rapport PDF final restent a completer.

Les sorties d'evaluation, les rapports locaux, les images VehiDE et
l'environnement `.venv` sont ignores par Git.
La livraison se fait dans le fork, sur `BRANCH_APOLLO`, selon l'email des
organisateurs ; aucun acces en ecriture au depot central n'est necessaire.

## Instructions du kit de depart

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
BRIEF.md                 Sujet et objectifs
ARCHITECTURE.md          Architecture cible et flux de demo
DATASETS.md              Donnees autorisees et regles de confidentialite
EVALUATION.md            Mesures et grille de notation
SUBMISSION.md            Checklist de rendu des equipes
EVALUATOR_GUIDE.md       Procedure de notation commune
contracts/               Contrats JSON de l'interface entre agents
data/sample-claim/       Dossier synthetique de demonstration
data/synthetic-dataset/  Cas, polices et contrat synthetiques
data/vehide/             Instructions pour le dataset image principal
```

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.
