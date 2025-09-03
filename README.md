# Phishing NLP Project

Détection des emails de phishing avec des modèles NLP modernes.

## Structure du projet
- `data/` : datasets et résultats
- `notebooks/` : notebooks exploratoires
- `src/` : code réutilisable pour encodage, classification, fine-tuning
- `tests/` : tests unitaires
- `scripts/` : scripts bash pour lancer les étapes principales

## Modèles utilisés
- all-MiniLM-L6-v2 (lightweight embeddings)
- all-mpnet-base-v2 (medium embeddings)
- Flan-T5-small (fine-tuning pour classification)

## Instructions
1. Installer les dépendances : `pip install -r requirements.txt`
2. Modifier les chemins dans `config.yaml` si besoin
3. Lancer les scripts bash pour exécuter les pipelines
