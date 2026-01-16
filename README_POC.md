# Agricultural Territory Management - POC

Ce projet est un Proof of Concept (POC) complet pour l'optimisation agricole territoriale en Nouvelle-Aquitaine.

## Composants
- **Backend**: FastAPI (Python) avec support ML (Random Forest, Gradient Boosting).
- **Base de données**: SQLite avec SQLAlchemy pour l'historique des simulations.
- **Frontend**: React (Vite) avec Tailwind CSS et Recharts pour les visualisations.
- **ML**: Modèles pré-entraînés pour la prédiction de rendement et le clustering territorial.

## Installation et Lancement

### 1. Backend
Assurez-vous d'avoir Python 3.10+ installé.
```bash
# Installation des dépendances
pip install -r requirements_api.txt
pip install sqlalchemy databases seaborn matplotlib

# Lancement du serveur
python3 api_main.py
```
Le backend sera disponible sur `http://localhost:8000`.

### 2. Frontend
Assurez-vous d'avoir Node.js installé.
```bash
cd frontend
npm install
npm run dev
```
Le frontend sera disponible sur `http://localhost:5173`.

## Visualisations Scientifiques
Les matrices demandées pour l'article scientifique ont été générées à la racine :
- `correlation_matrix_scientific.png`
- `confusion_matrix_scientific.png`
- `section_IV_results_complete.png`
