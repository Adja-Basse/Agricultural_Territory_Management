import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

# Configuration esthétique
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelweight'] = 'bold'

# 1. Chargement des données
DATA_FILE = "nouvelle_aquitaine_REAL_DATA_2010_2023.csv"
if not Path(DATA_FILE).exists():
    print(f"Erreur: {DATA_FILE} introuvable.")
    exit(1)

df = pd.read_csv(DATA_FILE)

# Features pour corrélation
FEATURES = ['temp_mean', 'precip_sum', 'gdd', 'soil_phh2o', 'soil_clay', 'soil_soc', 'soil_nitrogen', 'yield_qha']
corr_matrix = df[FEATURES].corr()

# 2. Génération de la Matrice de Corrélation
plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', 
            square=True, linewidths=.5, cbar_kws={"shrink": .8})
plt.title("Matrice de Corrélation des Facteurs Agro-Climatiques\n(Project: Agricultural Territory Management)", fontsize=16, pad=20)
plt.savefig("correlation_matrix_scientific.png", dpi=300, bbox_inches='tight')
print("✅ Matrice de corrélation générée : correlation_matrix_scientific.png")

# 3. Génération de la Matrice de Confusion
# Comme c'est un problème de régression, nous discrétisons les rendements en classes
# pour obtenir une matrice de confusion significative pour l'article.
try:
    with open('random_forest_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le_crop = pickle.load(f)

    # Préparation d'un sous-ensemble pour le test
    # (On recréé la même logique que section_IV pour avoir des résultats cohérents)
    top_crops = df.groupby('crop')['area_ha'].sum().nlargest(10).index
    df_ml = df[df['crop'].isin(top_crops) & df['yield_qha'].notna()].copy()
    df_ml['crop_encoded'] = le_crop.transform(df_ml['crop'])
    
    CLIMATE_FEATURES = ['temp_mean', 'precip_sum', 'gdd']
    SOIL_FEATURES = ['soil_phh2o', 'soil_clay', 'soil_soc', 'soil_nitrogen', 'soil_cec', 'soil_fertility_index']
    MANAGEMENT_FEATURES = ['area_ha', 'year']
    X_features = CLIMATE_FEATURES + SOIL_FEATURES + MANAGEMENT_FEATURES + ['crop_encoded']
    
    # Simple imputer for missing values
    for feat in X_features:
        if df_ml[feat].isna().sum() > 0:
            df_ml[feat] = df_ml[feat].fillna(df_ml[feat].median())

    X = df_ml[X_features]
    y_true = df_ml['yield_qha']
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    # Discrétisation en 4 quartiles de rendement
    labels = ["Faible", "Moyen-F", "Moyen-E", "Élevé"]
    y_true_cat = pd.qcut(y_true, 4, labels=labels)
    
    # On utilise les mêmes limites pour y_pred
    bins = pd.qcut(y_true, 4, retbins=True)[1]
    y_pred_cat = pd.cut(y_pred, bins=bins, labels=labels, include_lowest=True)
    
    # Nettoyage des NaNs potentiels (si y_pred est hors limites)
    y_pred_cat = y_pred_cat.fillna("Faible" if y_pred.min() < bins[0] else "Élevé")

    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=labels)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Prédiction (Classe de Rendement)', fontsize=12)
    plt.ylabel('Réel (Classe de Rendement)', fontsize=12)
    plt.title('Matrice de Confusion Discrétisée (Random Forest)\nEvaluation de la Performance Territoriale', fontsize=16, pad=20)
    plt.savefig("confusion_matrix_scientific.png", dpi=300, bbox_inches='tight')
    print("✅ Matrice de confusion générée : confusion_matrix_scientific.png")

except Exception as e:
    print(f"❌ Erreur lors de la génération de la matrice de confusion : {e}")
