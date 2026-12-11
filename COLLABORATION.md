# Organisation du travail dans le fork APOLLO

L'email de clarification des organisateurs remplace les anciennes instructions
qui demandaient un acces Write au depot central. Il faut travailler dans le
fork du groupe, sans demander cet acces ni pousser au depot central.

## Depot et branche

- Fork : https://github.com/tahtooooh/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
- Branche du groupe : `BRANCH_APOLLO` (nom d'equipe enregistre : APOLLO).
- Un seul fork suffit ; son proprietaire invite les autres membres via
  Settings > Collaborators, et ceux-ci acceptent l'invitation.

Pour recuperer la branche :

```powershell
git clone --branch BRANCH_APOLLO https://github.com/tahtooooh/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
git branch --show-current
git remote -v
```

## Avant de publier

1. Suivre le README pour installer et executer le prototype.
2. Executer les tests et l'evaluation synthetique ; examiner les resultats.
3. Completer le rapport PDF avec les membres, emails, methodes, mesures et limites.
4. Verifier les fichiers avec `git status` et `git diff` : aucune cle API,
   donnee personnelle reelle ou image de dataset externe ne doit etre ajoutee.
5. Commiter les fichiers utiles et pousser vers `origin BRANCH_APOLLO`.

Les organisateurs examinent directement le fork et la branche du groupe.
Le README, les resultats des cas synthetiques et le rapport PDF doivent etre
disponibles avant l'echeance indiquee dans leur email.
