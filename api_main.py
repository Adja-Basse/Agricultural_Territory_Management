"""
API FastAPI - Framework d'Optimisation Agricole Territoriale
Expose tous les services ML pour prédiction, clustering et recommandations

Auteur: Adja Fatou Basse
Date: 04/01/2026
"""

from fastapi import FastAPI, HTTPException, File, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import uvicorn
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import datetime, json
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

# ============================================================================
# CONFIGURATION BASE DE DONNEES
# ============================================================================

SQLALCHEMY_DATABASE_URL = "sqlite:///./agricultural_mgmt.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionHistory(Base):
    __tablename__ = "prediction_history"
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    dept_code = Column(String)
    culture = Column(String)
    rendement_predit = Column(Float)
    profit_net = Column(Float)
    impact_environnemental = Column(Float)
    features_json = Column(Text) # Stockage des inputs en JSON string

# Créer les tables
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ============================================================================
# CONFIGURATION API
# ============================================================================

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

app = FastAPI(
    title="TerraYield Optimizer API",
    description="API pour optimisation agricole territoriale avec ML",
    version="1.0.0",
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    print(f"ERREUR VALIDATION 422: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body": exc.body},
    )

# CORS pour permettre requêtes frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CHARGEMENT DES MODELES AU DEMARRAGE
# ============================================================================

models = {}

@app.on_event("startup")
async def load_models():
    """Charge tous les modèles au démarrage de l'API"""
    try:
        with open('random_forest_model.pkl', 'rb') as f:
            models['rf'] = pickle.load(f)
        
        with open('gradient_boosting_model.pkl', 'rb') as f:
            models['gb'] = pickle.load(f)
        
        with open('scaler.pkl', 'rb') as f:
            models['scaler'] = pickle.load(f)
        
        with open('label_encoder.pkl', 'rb') as f:
            models['encoder'] = pickle.load(f)
        
        # Charger données clustering
        if Path('results_territorial_clustering.csv').exists():
            models['clusters'] = pd.read_csv('results_territorial_clustering.csv')
        
        print("Modèles chargés avec succès")
        
    except Exception as e:
        print(f"ERREUR chargement modèles: {e}")
        print("Certaines routes ne seront pas disponibles")

# ============================================================================
# MODELES PYDANTIC (SCHEMAS)
# ============================================================================

class ChampInput(BaseModel):
    """Caractéristiques d'un champ agricole"""
    dept_code: str = Field(..., description="Code département (ex: '033')")
    temp_mean: float = Field(..., ge=0, le=30, description="Température moyenne (°C)")
    precip_sum: float = Field(..., ge=0, description="Précipitations annuelles (mm)")
    gdd: float = Field(..., ge=0, description="Growing Degree Days")
    soil_phh2o: float = Field(..., ge=4, le=9, description="pH du sol")
    soil_clay: float = Field(..., ge=0, le=100, description="Argile (%)")
    soil_soc: float = Field(..., ge=0, description="Carbone organique (g/kg)")
    soil_nitrogen: float = Field(..., ge=0, description="Azote (g/kg)")
    soil_cec: float = Field(..., ge=0, description="CEC (cmol/kg)")
    soil_fertility_index: float = Field(..., ge=0, le=1, description="Indice fertilité")
    area_ha: float = Field(..., gt=0, description="Surface (ha)")
    year: int = Field(2024, ge=2010, le=2030, description="Année")
    
    class Config:
        schema_extra = {
            "example": {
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
        }

class CultureResult(BaseModel):
    """Résultat détaillé pour une culture candidate (Optimisation Pareto-basée)"""
    culture: str
    rendement_predit: float = Field(..., description="Moyenne Ensemble (RF + GB)")
    score_yield: float = Field(..., description="Indicateur de productivité")
    profit_net: float = Field(..., description="Indicateur de viabilité économique")
    impact_environnemental: float = Field(..., description="Indicateur de durabilité (basé sol/climat)")
    score_global: float = Field(..., description="Score Pareto-normalisé")

class RecommendationResponse(BaseModel):
    """Réponse du framework d'optimisation intégrée"""
    champ: Dict
    cluster_territorial: Optional[int] = Field(None, description="Typologie territoriale (K-Means)")
    culture_recommandee: CultureResult
    alternatives: List[CultureResult]
    recommandations_pratiques: List[str]
    metadata: Dict = Field(default_factory=lambda: {"framework": "integrated-ensemble-clustering-pareto"})

class YieldPredictionRequest(BaseModel):
    """Requête pour prédiction de rendement"""
    champ: ChampInput
    culture: str = Field(..., description="Nom de la culture")

class YieldPredictionResponse(BaseModel):
    """Réponse de prédiction de rendement"""
    culture: str
    rendement_predit: float
    rendement_rf: float
    rendement_gb: float
    intervalle_confiance: Dict[str, float]

class ClusterInfo(BaseModel):
    """Information sur un cluster territorial"""
    cluster_id: int
    departements: List[str]
    profil: Dict[str, float]

class HealthResponse(BaseModel):
    """Status de l'API"""
    status: str
    models_loaded: bool
    available_cultures: int

# ============================================================================
# ROUTES API
# ============================================================================

@app.get("/", response_model=Dict)
async def root():
    """Page d'accueil de l'API"""
    return {
        "message": "API Agricultural Territory Management",
        "version": "1.0.0",
        "documentation": "/docs",
        "endpoints": {
            "health": "/health",
            "predict_yield": "/predict/yield",
            "recommend": "/recommend",
            "clusters": "/clusters",
            "cultures": "/cultures"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Vérifier le statut de l'API et des modèles"""
    models_ok = all(k in models for k in ['rf', 'gb', 'scaler', 'encoder'])
    n_cultures = len(models.get('encoder', {}).classes_) if 'encoder' in models else 0
    
    return {
        "status": "healthy" if models_ok else "degraded",
        "models_loaded": models_ok,
        "available_cultures": n_cultures
    }

@app.get("/cultures", response_model=List[str])
async def get_cultures():
    """Obtenir la liste des cultures disponibles"""
    if 'encoder' not in models:
        raise HTTPException(status_code=503, detail="Modèles non chargés")
    
    return models['encoder'].classes_.tolist()

@app.get("/clusters", response_model=List[ClusterInfo])
async def get_clusters():
    """Obtenir les typologies territoriales"""
    if 'clusters' not in models:
        raise HTTPException(status_code=503, detail="Données clustering non disponibles")
    
    df_clusters = models['clusters']
    clusters_info = []
    
    for cluster_id in df_clusters['cluster_kmeans'].unique():
        cluster_data = df_clusters[df_clusters['cluster_kmeans'] == cluster_id]
        
        clusters_info.append({
            "cluster_id": int(cluster_id),
            "departements": cluster_data['dept_name'].tolist(),
            "profil": {
                "ph_moyen": float(cluster_data['soil_phh2o'].mean()),
                "soc_moyen": float(cluster_data['soil_soc'].mean()),
                "fertilite_moyenne": float(cluster_data['soil_fertility_index'].mean())
            }
        })
    
    return clusters_info

@app.get("/cluster/{dept_code}", response_model=ClusterInfo)
async def get_cluster_by_dept(dept_code: str):
    """Obtenir le cluster d'un département"""
    if 'clusters' not in models:
        raise HTTPException(status_code=503, detail="Données clustering non disponibles")
    
    df_clusters = models['clusters']
    dept_data = df_clusters[df_clusters['dept_code'] == dept_code]
    
    if dept_data.empty:
        raise HTTPException(status_code=404, detail=f"Département {dept_code} non trouvé")
    
    cluster_id = int(dept_data['cluster_kmeans'].values[0])
    cluster_data = df_clusters[df_clusters['cluster_kmeans'] == cluster_id]
    
    return {
        "cluster_id": cluster_id,
        "departements": cluster_data['dept_name'].tolist(),
        "profil": {
            "ph_moyen": float(cluster_data['soil_phh2o'].mean()),
            "soc_moyen": float(cluster_data['soil_soc'].mean()),
            "fertilite_moyenne": float(cluster_data['soil_fertility_index'].mean())
        }
    }

@app.post("/predict/yield", response_model=YieldPredictionResponse)
async def predict_yield(request: YieldPredictionRequest, db: Session = Depends(get_db)):
    """Prédire le rendement pour une culture donnée"""
    
    # Vérifier modèles chargés
    required_models = ['rf', 'gb', 'scaler', 'encoder']
    if not all(m in models for m in required_models):
        raise HTTPException(status_code=503, detail="Modèles non chargés")
    
    # Vérifier culture existe
    if request.culture not in models['encoder'].classes_:
        raise HTTPException(
            status_code=400, 
            detail=f"Culture '{request.culture}' non reconnue. Utilisez /cultures pour voir la liste"
        )
    
    try:
        # Préparer features avec noms de colonnes pour éviter les warnings sklearn et erreurs mapping
        champ = request.champ
        
        features_dict = {
            'temp_mean': [champ.temp_mean],
            'precip_sum': [champ.precip_sum],
            'gdd': [champ.gdd],
            'soil_phh2o': [champ.soil_phh2o],
            'soil_clay': [champ.soil_clay],
            'soil_soc': [champ.soil_soc],
            'soil_nitrogen': [champ.soil_nitrogen],
            'soil_cec': [champ.soil_cec],
            'soil_fertility_index': [champ.soil_fertility_index],
            'area_ha': [champ.area_ha],
            'year': [champ.year],
            'crop_encoded': [models['encoder'].transform([request.culture])[0]]
        }
        
        X_df = pd.DataFrame(features_dict)
        X_scaled = models['scaler'].transform(X_df)
        
        # Prédictions
        yield_rf = float(models['rf'].predict(X_scaled)[0])
        yield_gb = float(models['gb'].predict(X_scaled)[0])
        yield_pred = (yield_rf + yield_gb) / 2
        
        # Intervalle confiance (estimation simple)
        std_dev = abs(yield_rf - yield_gb) / 2
        
        # SAUVEGARDE EN BASE (Pydantic V2: model_dump)
        history_entry = PredictionHistory(
            dept_code=champ.dept_code,
            culture=request.culture,
            rendement_predit=yield_pred,
            features_json=json.dumps(champ.model_dump())
        )
        db.add(history_entry)
        db.commit()
        
        return {
            "culture": request.culture,
            "rendement_predit": yield_pred,
            "rendement_rf": yield_rf,
            "rendement_gb": yield_gb,
            "intervalle_confiance": {
                "lower": yield_pred - 1.96 * std_dev,
                "upper": yield_pred + 1.96 * std_dev
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur prédiction: {str(e)}")

@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_culture(champ: ChampInput, db: Session = Depends(get_db)):
    """Recommander la meilleure culture pour un champ"""
    
    # Vérifier modèles
    required_models = ['rf', 'gb', 'scaler', 'encoder']
    if not all(m in models for m in required_models):
        raise HTTPException(status_code=503, detail="Modèles non chargés")
    
    # Cultures à tester (Synchronisées avec LabelEncoder)
    cultures_test = [
        "01 - Blé tendre d'hiver et épeautre",
        "15 - Maïs grain non irrigué",
        "14 - Maïs grain irrigué",
        "32 - Tournesol",
        "36 - Total oléagineux (31 + … + 35)"
    ]
    
    # Prix et impacts (ajustés)
    prix_cultures = {
        "01 - Blé tendre d'hiver et épeautre": 22,
        "15 - Maïs grain non irrigué": 18,
        "14 - Maïs grain irrigué": 22,
        "32 - Tournesol": 40,
        "36 - Total oléagineux (31 + … + 35)": 45
    }
    
    impact_env = {
        "01 - Blé tendre d'hiver et épeautre": 0.30,
        "15 - Maïs grain non irrigué": 0.40,
        "14 - Maïs grain irrigué": 0.55,
        "32 - Tournesol": 0.20,
        "36 - Total oléagineux (31 + … + 35)": 0.35
    }
    
    predictions = []
    
    # Prédire pour chaque culture
    for culture in cultures_test:
        if culture not in models['encoder'].classes_:
            continue
        
        try:
            crop_encoded = models['encoder'].transform([culture])[0]
            
            # FRAMEWORK PILLIER 1: ENSEMBLE LEARNING (RF + GB)
            features_dict = {
                'temp_mean': [champ.temp_mean],
                'precip_sum': [champ.precip_sum],
                'gdd': [champ.gdd],
                'soil_phh2o': [champ.soil_phh2o],
                'soil_clay': [champ.soil_clay],
                'soil_soc': [champ.soil_soc],
                'soil_nitrogen': [champ.soil_nitrogen],
                'soil_cec': [champ.soil_cec],
                'soil_fertility_index': [champ.soil_fertility_index],
                'area_ha': [champ.area_ha],
                'year': [champ.year],
                'crop_encoded': [crop_encoded]
            }
            
            X_df = pd.DataFrame(features_dict)
            X_scaled = models['scaler'].transform(X_df)
            
            yield_rf = float(models['rf'].predict(X_scaled)[0])
            yield_gb = float(models['gb'].predict(X_scaled)[0])
            yield_pred = (yield_rf + yield_gb) / 2 # Ensemble averaging
            
            # FRAMEWORK PILLIER 2: MULTI-OBJECTIVE OPTIMIZATION (Pareto-based)
            # Objectif Economique
            prix = prix_cultures.get(culture, 20)
            profit = (yield_pred * prix * champ.area_ha) - (800 * champ.area_ha)
            
            # Objectif Environnemental (Dynamique selon fertilité et climat)
            # Plus la fertilité est basse ou les précipitations extrêmes, plus l'impact est fort
            base_impact = impact_env.get(culture, 0.3)
            stress_env = max(0, (champ.precip_sum - 1000) / 5000) + (1 - champ.soil_fertility_index) * 0.2
            impact_dynamique = min(1.0, base_impact + stress_env)
            
            # Normalisation Pareto (Simulée par pondération relative)
            s_yield = (yield_pred / 80) * 100
            s_eco = (profit / (50000 * (champ.area_ha/10))) * 100
            s_env = (1 - impact_dynamique) * 100
            
            # Score global balancé (Non-dominated solution selection logic)
            score = (s_yield * 0.35) + (s_eco * 0.40) + (s_env * 0.25)
            
            predictions.append({
                "culture": culture,
                "rendement_predit": yield_pred,
                "score_yield": s_yield,
                "profit_net": profit,
                "impact_environnemental": impact_dynamique,
                "score_global": score
            })
            
        except Exception as e:
            print(f"Prediction error for {culture}: {e}")
            continue
    
    if not predictions:
        raise HTTPException(status_code=500, detail="Aucune prédiction réussie")
    
    # FRAMEWORK PILLIER 3: TERRITORIAL CLUSTERING (K-Means inference)
    predictions.sort(key=lambda x: x['score_global'], reverse=True)
    best = predictions[0]
    
    # SAUVEGARDE EN BASE (Pydantic V2)
    history_entry = PredictionHistory(
        dept_code=champ.dept_code,
        culture=best['culture'],
        rendement_predit=best['rendement_predit'],
        profit_net=best['profit_net'],
        impact_environnemental=best['impact_environnemental'],
        features_json=json.dumps(champ.model_dump())
    )
    db.add(history_entry)
    db.commit()
    
    # Identifier cluster
    cluster_id = None
    if 'clusters' in models:
        df_clusters = models['clusters']
        dept_cluster = df_clusters[df_clusters['dept_code'] == champ.dept_code]
        if not dept_cluster.empty:
            cluster_id = int(dept_cluster['cluster_kmeans'].values[0])
    
    # Recommandations pratiques
    recommandations = []
    if champ.soil_phh2o < 6.0:
        recommandations.append(f"pH acide ({champ.soil_phh2o:.1f}): Chaulage recommandé")
    if champ.soil_soc < 12:
        recommandations.append(f"SOC faible ({champ.soil_soc:.1f} g/kg): Apport matière organique")
    if champ.soil_nitrogen < 1.2:
        recommandations.append(f"Azote faible ({champ.soil_nitrogen:.1f} g/kg): Fertilisation azotée")
    if champ.soil_clay > 30:
        recommandations.append(f"Sol argileux ({champ.soil_clay:.1f}%): Attention drainage")
    
    return {
        "champ": champ.model_dump(),
        "cluster_territorial": cluster_id,
        "culture_recommandee": best,
        "alternatives": predictions[1:3],
        "recommandations_pratiques": recommandations
    }

@app.get("/history", response_model=List[Dict])
async def get_history(db: Session = Depends(get_db)):
    """Obtenir l'historique des prédictions"""
    history = db.query(PredictionHistory).order_by(PredictionHistory.timestamp.desc()).limit(50).all()
    return [
        {
            "id": h.id,
            "timestamp": h.timestamp.isoformat(),
            "dept_code": h.dept_code,
            "culture": h.culture,
            "rendement_predit": h.rendement_predit,
            "profit_net": h.profit_net,
            "impact_environnemental": h.impact_environnemental,
            "features": json.loads(h.features_json) if h.features_json else {}
        }
        for h in history
    ]

@app.post("/predict/batch")
async def predict_batch(champs: List[ChampInput], db: Session = Depends(get_db)):
    """Prédire pour plusieurs champs en batch"""
    
    if len(champs) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 champs par batch")
    
    results = []
    for champ in champs:
        try:
            result = await recommend_culture(champ, db)
            results.append({
                "dept_code": champ.dept_code,
                "success": True,
                "recommendation": result
            })
        except Exception as e:
            results.append({
                "dept_code": champ.dept_code,
                "success": False,
                "error": str(e)
            })
    
    return {"results": results}

@app.get("/stats/dataset")
async def get_dataset_stats():
    """Statistiques sur le dataset d'entraînement"""
    
    stats_file = "nouvelle_aquitaine_REAL_DATA_2010_2023.csv"
    
    if not Path(stats_file).exists():
        raise HTTPException(status_code=404, detail="Dataset non trouvé")
    
    df = pd.read_csv(stats_file)
    
    return {
        "total_observations": len(df),
        "periode": {
            "debut": int(df['year'].min()),
            "fin": int(df['year'].max())
        },
        "departements": int(df['dept_code'].nunique()),
        "cultures": int(df['crop'].nunique()),
        "rendement_moyen": float(df['yield_qha'].mean()),
        "surface_totale": float(df['area_ha'].sum())
    }

@app.get("/stats/models")
async def get_models_stats():
    """Performance des modèles"""
    
    results_file = "results_ensemble_learning.csv"
    
    if not Path(results_file).exists():
        raise HTTPException(status_code=404, detail="Résultats modèles non trouvés")
    
    df_results = pd.read_csv(results_file)
    
    return df_results.to_dict(orient='records')

# ============================================================================
# DEMARRAGE SERVEUR
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("DEMARRAGE API AGRICULTURAL TERRITORY MANAGEMENT")
    print("="*80)
    print("\nDocumentation interactive: http://localhost:8000/docs")
    print("API: http://localhost:8000")
    print("\nAppuyez sur CTRL+C pour arrêter\n")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )
