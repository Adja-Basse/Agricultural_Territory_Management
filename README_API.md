# API Agricultural Territory Management

API REST complète pour le framework d'optimisation agricole territoriale avec Machine Learning.

## Fonctionnalités

- Prédiction de rendement pour toutes les cultures
- Recommandation automatique de cultures optimales
- Identification des typologies territoriales
- Support batch pour plusieurs champs
- Documentation interactive Swagger

## Installation

### 1. Installer les dépendances

```bash
pip install -r requirements_api.txt
```

### 2. Vérifier les fichiers modèles

Assurez-vous que ces fichiers existent dans le même dossier :
- `random_forest_model.pkl`
- `gradient_boosting_model.pkl`
- `scaler.pkl`
- `label_encoder.pkl`
- `results_territorial_clustering.csv`

## Démarrage

```bash
python api_main.py
```

L'API démarre sur : `http://localhost:8000`

## Documentation

Documentation interactive Swagger : `http://localhost:8000/docs`

Documentation alternative ReDoc : `http://localhost:8000/redoc`

## Endpoints

### GET /

Page d'accueil avec liste des endpoints

### GET /health

Vérifier le statut de l'API et des modèles

**Réponse:**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "available_cultures": 56
}
```

### GET /cultures

Obtenir la liste de toutes les cultures disponibles

**Réponse:**
```json
[
  "01 - Blé tendre d'hiver et épeautre",
  "15 - Maïs grain non irrigué",
  "32 - Tournesol",
  ...
]
```

### GET /clusters

Obtenir les 3 typologies territoriales identifiées

**Réponse:**
```json
[
  {
    "cluster_id": 0,
    "departements": ["Charente", "Gironde", ...],
    "profil": {
      "ph_moyen": 6.79,
      "soc_moyen": 13.95,
      "fertilite_moyenne": 0.74
    }
  }
]
```

### GET /cluster/{dept_code}

Obtenir le cluster d'un département spécifique

**Exemple:**
```bash
GET /cluster/033
```

### POST /predict/yield

Prédire le rendement pour une culture donnée

**Requête:**
```json
{
  "champ": {
    "dept_code": "033",
    "temp_mean": 15.34,
    "precip_sum": 61574.5,
    "gdd": 1950.5,
    "soil_phh2o": 6.7,
    "soil_clay": 21.2,
    "soil_soc": 13.5,
    "soil_nitrogen": 1.3,
    "soil_cec": 12.9,
    "soil_fertility_index": 0.72,
    "area_ha": 50,
    "year": 2024
  },
  "culture": "01 - Blé tendre d'hiver et épeautre"
}
```

**Réponse:**
```json
{
  "culture": "01 - Blé tendre d'hiver et épeautre",
  "rendement_predit": 68.5,
  "rendement_rf": 67.8,
  "rendement_gb": 69.2,
  "intervalle_confiance": {
    "lower": 66.1,
    "upper": 70.9
  }
}
```

### POST /recommend

Recommander la meilleure culture pour un champ

**Requête:**
```json
{
  "dept_code": "033",
  "temp_mean": 15.34,
  "precip_sum": 61574.5,
  "gdd": 1950.5,
  "soil_phh2o": 6.7,
  "soil_clay": 21.2,
  "soil_soc": 13.5,
  "soil_nitrogen": 1.3,
  "soil_cec": 12.9,
  "soil_fertility_index": 0.72,
  "area_ha": 50,
  "year": 2024
}
```

**Réponse:**
```json
{
  "champ": {...},
  "cluster_territorial": 0,
  "culture_recommandee": {
    "culture": "32 - Tournesol",
    "rendement_predit": 28.7,
    "rendement_rf": 28.2,
    "rendement_gb": 29.1,
    "profit_net": 45250,
    "impact_environnemental": 0.20,
    "score_global": 82.3
  },
  "alternatives": [...],
  "recommandations_pratiques": [
    "Azote faible (1.3 g/kg): Fertilisation azotée"
  ]
}
```

### POST /predict/batch

Prédire pour plusieurs champs en une seule requête (max 100)

**Requête:**
```json
[
  {
    "dept_code": "033",
    "temp_mean": 15.34,
    ...
  },
  {
    "dept_code": "024",
    "temp_mean": 15.34,
    ...
  }
]
```

### GET /stats/dataset

Statistiques sur le dataset d'entraînement

**Réponse:**
```json
{
  "total_observations": 9408,
  "periode": {
    "debut": 2010,
    "fin": 2023
  },
  "departements": 12,
  "cultures": 56,
  "rendement_moyen": 42.5,
  "surface_totale": 1234567.89
}
```

### GET /stats/models

Performance des modèles ML

**Réponse:**
```json
[
  {
    "Model": "Random Forest",
    "R²_Test": 0.8680,
    "RMSE_Test": 10.34,
    "MAE_Test": 7.33
  },
  {
    "Model": "Gradient Boosting",
    "R²_Test": 0.9511,
    "RMSE_Test": 6.29,
    "MAE_Test": 4.01
  }
]
```

## Exemples d'utilisation

### Python (requests)

```python
import requests

# Recommandation pour un champ
champ = {
    "dept_code": "033",
    "temp_mean": 15.34,
    "precip_sum": 61574.5,
    "gdd": 1950.5,
    "soil_phh2o": 6.7,
    "soil_clay": 21.2,
    "soil_soc": 13.5,
    "soil_nitrogen": 1.3,
    "soil_cec": 12.9,
    "soil_fertility_index": 0.72,
    "area_ha": 50,
    "year": 2024
}

response = requests.post(
    "http://localhost:8000/recommend",
    json=champ
)

result = response.json()
print(f"Culture recommandée: {result['culture_recommandee']['culture']}")
print(f"Rendement: {result['culture_recommandee']['rendement_predit']:.2f} q/ha")
```

### cURL

```bash
# Health check
curl http://localhost:8000/health

# Liste des cultures
curl http://localhost:8000/cultures

# Prédiction rendement
curl -X POST http://localhost:8000/predict/yield \
  -H "Content-Type: application/json" \
  -d '{
    "champ": {
      "dept_code": "033",
      "temp_mean": 15.34,
      "precip_sum": 61574.5,
      "gdd": 1950.5,
      "soil_phh2o": 6.7,
      "soil_clay": 21.2,
      "soil_soc": 13.5,
      "soil_nitrogen": 1.3,
      "soil_cec": 12.9,
      "soil_fertility_index": 0.72,
      "area_ha": 50,
      "year": 2024
    },
    "culture": "01 - Blé tendre d'\''hiver et épeautre"
  }'
```

### JavaScript (fetch)

```javascript
// Recommandation
const champ = {
  dept_code: "033",
  temp_mean: 15.34,
  precip_sum: 61574.5,
  gdd: 1950.5,
  soil_phh2o: 6.7,
  soil_clay: 21.2,
  soil_soc: 13.5,
  soil_nitrogen: 1.3,
  soil_cec: 12.9,
  soil_fertility_index: 0.72,
  area_ha: 50,
  year: 2024
};

fetch('http://localhost:8000/recommend', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json'
  },
  body: JSON.stringify(champ)
})
.then(response => response.json())
.then(data => {
  console.log('Culture recommandée:', data.culture_recommandee.culture);
  console.log('Rendement:', data.culture_recommandee.rendement_predit);
});
```

## Test de l'API

Utiliser le client de test fourni :

```bash
python api_client_test.py
```

Ce script teste tous les endpoints automatiquement.

## Paramètres d'entrée

### ChampInput

| Paramètre | Type | Description | Min | Max |
|-----------|------|-------------|-----|-----|
| dept_code | str | Code département | - | - |
| temp_mean | float | Température moyenne (°C) | 0 | 30 |
| precip_sum | float | Précipitations (mm) | 0 | - |
| gdd | float | Growing Degree Days | 0 | - |
| soil_phh2o | float | pH du sol | 4 | 9 |
| soil_clay | float | Argile (%) | 0 | 100 |
| soil_soc | float | Carbone organique (g/kg) | 0 | - |
| soil_nitrogen | float | Azote (g/kg) | 0 | - |
| soil_cec | float | CEC (cmol/kg) | 0 | - |
| soil_fertility_index | float | Indice fertilité | 0 | 1 |
| area_ha | float | Surface (ha) | >0 | - |
| year | int | Année | 2010 | 2030 |

## Codes d'erreur

| Code | Description |
|------|-------------|
| 200 | Succès |
| 400 | Requête invalide (paramètres incorrects) |
| 404 | Ressource non trouvée |
| 500 | Erreur serveur |
| 503 | Service non disponible (modèles non chargés) |

## Performance

- Prédiction simple: ~50-100ms
- Recommandation (5 cultures): ~250-500ms
- Batch (100 champs): ~25-50s

## Production

Pour déployer en production :

1. Utiliser gunicorn au lieu d'uvicorn direct
2. Configurer un reverse proxy (nginx)
3. Activer HTTPS
4. Limiter les requêtes (rate limiting)
5. Ajouter authentification si nécessaire

Exemple avec gunicorn :

```bash
gunicorn api_main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Architecture

```
api_main.py
├── Modèles Pydantic (schemas)
├── Chargement modèles ML au démarrage
├── Routes API
│   ├── / (root)
│   ├── /health
│   ├── /cultures
│   ├── /clusters
│   ├── /predict/yield
│   ├── /recommend
│   ├── /predict/batch
│   └── /stats/*
└── Serveur Uvicorn

Dépendances:
├── random_forest_model.pkl
├── gradient_boosting_model.pkl
├── scaler.pkl
├── label_encoder.pkl
└── results_territorial_clustering.csv
```

## Support

Pour toute question ou problème :
- Documentation : http://localhost:8000/docs
- Tests : python api_client_test.py

## Licence

Copyright 2026 - Adja Fatou Basse
