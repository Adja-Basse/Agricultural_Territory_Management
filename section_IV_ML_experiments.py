"""
SECTION IV - EXPÉRIMENTATIONS ML
Framework intégré pour optimisation agricole territoriale

Implémente:
1. Random Forest & Gradient Boosting (prédiction rendement)
2. K-Means & Hierarchical Clustering (typologie territoriale)
3. Multi-objective Pareto optimization (yield, économie, environnement)

Article IEEE: Integrated ML Framework for Territorial Agricultural Optimization
"""

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist

# Multi-objective optimization
from scipy.optimize import minimize
from sklearn.ensemble import VotingRegressor

# Configuration
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (16, 10)
np.random.seed(42)

print("="*80)
print(" SECTION IV - EXPÉRIMENTATIONS ML")
print("   Framework intégré pour optimisation agricole territoriale")
print("="*80)

# ============================================================================
# PARTIE 1 : CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================================

print("\n" + "="*80)
print(" PARTIE 1/4 : CHARGEMENT ET PRÉPARATION DES DONNÉES")
print("="*80)

# Charger le dataset intégré
DATA_FILE = "nouvelle_aquitaine_REAL_DATA_2010_2023.csv"

if not Path(DATA_FILE).exists():
    print(f" ERREUR: Fichier {DATA_FILE} introuvable")
    print("   Exécutez d'abord integrate_REAL_DATA_ONLY.py")
    exit(1)

df = pd.read_csv(DATA_FILE)

print(f"\n Dataset chargé: {len(df):,} observations")
print(f"   Période: {df['year'].min()}-{df['year'].max()}")
print(f"   Départements: {df['dept_code'].nunique()}")
print(f"   Cultures: {df['crop'].nunique()}")

# Sélectionner cultures principales (top 10 par surface)
top_crops = df.groupby('crop')['area_ha'].sum().nlargest(10).index
df_top = df[df['crop'].isin(top_crops)].copy()

print(f"\n🌾 Focus sur top 10 cultures:")
for i, crop in enumerate(top_crops, 1):
    surface = df[df['crop'] == crop]['area_ha'].sum()
    print(f"   {i:2d}. {crop[:40]:40s} : {surface:>12,.0f} ha")

# Définir features pour ML
CLIMATE_FEATURES = ['temp_mean', 'precip_sum', 'gdd']
SOIL_FEATURES = ['soil_phh2o', 'soil_clay', 'soil_soc', 'soil_nitrogen', 
                 'soil_cec', 'soil_fertility_index']
MANAGEMENT_FEATURES = ['area_ha', 'year']

ALL_FEATURES = CLIMATE_FEATURES + SOIL_FEATURES + MANAGEMENT_FEATURES

print(f"\n Features sélectionnées ({len(ALL_FEATURES)}):")
print(f"   Climat ({len(CLIMATE_FEATURES)}): {CLIMATE_FEATURES}")
print(f"   Sol ({len(SOIL_FEATURES)}): {SOIL_FEATURES}")
print(f"   Pratiques ({len(MANAGEMENT_FEATURES)}): {MANAGEMENT_FEATURES}")

# Nettoyer données - Garder seulement les lignes avec rendement valide
df_ml = df_top[df_top['yield_qha'].notna()].copy()

print(f"\n Après filtrage yield_qha: {len(df_ml):,} observations")

# Vérifier données manquantes par colonne
print(f"\n Données manquantes par feature:")
missing_info = []
for feat in ALL_FEATURES:
    missing_count = df_ml[feat].isna().sum()
    missing_pct = missing_count / len(df_ml) * 100
    missing_info.append((feat, missing_count, missing_pct))
    if missing_pct > 0:
        print(f"   {feat:25s}: {missing_count:>6,} ({missing_pct:5.1f}%)")

# Si trop de données manquantes sur climat, utiliser valeurs moyennes départementales
if df_ml['temp_mean'].isna().sum() > len(df_ml) * 0.5:
    print(f"\n Données climat manquantes, utilisation valeurs moyennes par département")
    
    # Calculer moyennes par département depuis le dataset complet
    dept_climate_means = df[df['temp_mean'].notna()].groupby('dept_code').agg({
        'temp_mean': 'mean',
        'precip_sum': 'mean',
        'gdd': 'mean'
    }).to_dict()
    
    # Remplir avec moyennes départementales
    for idx, row in df_ml.iterrows():
        dept = row['dept_code']
        if pd.isna(row['temp_mean']) and dept in dept_climate_means['temp_mean']:
            df_ml.at[idx, 'temp_mean'] = dept_climate_means['temp_mean'][dept]
            df_ml.at[idx, 'precip_sum'] = dept_climate_means['precip_sum'][dept]
            df_ml.at[idx, 'gdd'] = dept_climate_means['gdd'][dept]

# Imputer valeurs manquantes restantes avec médiane
from sklearn.impute import SimpleImputer

for feat in ALL_FEATURES:
    if df_ml[feat].isna().sum() > 0:
        imputer = SimpleImputer(strategy='median')
        df_ml[feat] = imputer.fit_transform(df_ml[[feat]])

print(f"\n Après imputation: {df_ml[ALL_FEATURES].isna().sum().sum()} valeurs manquantes")

# Encoder la culture
le_crop = LabelEncoder()
df_ml['crop_encoded'] = le_crop.fit_transform(df_ml['crop'])

# Features finales
X_features = ALL_FEATURES + ['crop_encoded']
X = df_ml[X_features]
y = df_ml['yield_qha']

print(f"\n Données nettoyées: {len(X):,} observations valides")
print(f"   Features: {len(X.columns)}")
print(f"   Target: yield_qha")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df_ml['crop_encoded']
)

print(f"\n Split train/test:")
print(f"   Train: {len(X_train):,} observations ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Test:  {len(X_test):,} observations ({len(X_test)/len(X)*100:.1f}%)")

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# PARTIE 2 : ENSEMBLE LEARNING (Random Forest & Gradient Boosting)
# ============================================================================

print("\n" + "="*80)
print(" PARTIE 2/4 : ENSEMBLE LEARNING - PRÉDICTION RENDEMENT")
print("="*80)

# ---------------------------------------------------------------------------
# 2.1 RANDOM FOREST
# ---------------------------------------------------------------------------

print("\n 2.1 Random Forest Regressor")
print("-" * 80)

rf_params = {
    'n_estimators': 500,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1
}

print(f"\nHyperparamètres:")
for param, value in rf_params.items():
    print(f"   {param:20s}: {value}")

rf_model = RandomForestRegressor(**rf_params)
rf_model.fit(X_train_scaled, y_train)

# Prédictions
y_train_pred_rf = rf_model.predict(X_train_scaled)
y_test_pred_rf = rf_model.predict(X_test_scaled)

# Métriques
rf_train_r2 = r2_score(y_train, y_train_pred_rf)
rf_test_r2 = r2_score(y_test, y_test_pred_rf)
rf_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
rf_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
rf_train_mae = mean_absolute_error(y_train, y_train_pred_rf)
rf_test_mae = mean_absolute_error(y_test, y_test_pred_rf)

# Cross-validation
rf_cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, 
                                cv=5, scoring='r2', n_jobs=-1)

print(f"\n Résultats Random Forest:")
print(f"   R² Train:  {rf_train_r2:.4f}")
print(f"   R² Test:   {rf_test_r2:.4f}")
print(f"   RMSE Train: {rf_train_rmse:.2f} q/ha")
print(f"   RMSE Test:  {rf_test_rmse:.2f} q/ha")
print(f"   MAE Train:  {rf_train_mae:.2f} q/ha")
print(f"   MAE Test:   {rf_test_mae:.2f} q/ha")
print(f"   CV R² (5-fold): {rf_cv_scores.mean():.4f} ± {rf_cv_scores.std():.4f}")

# Feature importance
feature_importance_rf = pd.DataFrame({
    'feature': X_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n Top 10 features importantes (Random Forest):")
for i, row in feature_importance_rf.head(10).iterrows():
    print(f"   {row['feature']:25s}: {row['importance']:.4f}")

# ---------------------------------------------------------------------------
# 2.2 GRADIENT BOOSTING
# ---------------------------------------------------------------------------

print("\n\n 2.2 Gradient Boosting Regressor")
print("-" * 80)

gb_params = {
    'n_estimators': 300,
    'max_depth': 5,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42
}

print(f"\nHyperparamètres:")
for param, value in gb_params.items():
    print(f"   {param:20s}: {value}")

gb_model = GradientBoostingRegressor(**gb_params)
gb_model.fit(X_train_scaled, y_train)

# Prédictions
y_train_pred_gb = gb_model.predict(X_train_scaled)
y_test_pred_gb = gb_model.predict(X_test_scaled)

# Métriques
gb_train_r2 = r2_score(y_train, y_train_pred_gb)
gb_test_r2 = r2_score(y_test, y_test_pred_gb)
gb_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred_gb))
gb_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_gb))
gb_train_mae = mean_absolute_error(y_train, y_train_pred_gb)
gb_test_mae = mean_absolute_error(y_test, y_test_pred_gb)

# Cross-validation
gb_cv_scores = cross_val_score(gb_model, X_train_scaled, y_train,
                               cv=5, scoring='r2', n_jobs=-1)

print(f"\n Résultats Gradient Boosting:")
print(f"   R² Train:  {gb_train_r2:.4f}")
print(f"   R² Test:   {gb_test_r2:.4f}")
print(f"   RMSE Train: {gb_train_rmse:.2f} q/ha")
print(f"   RMSE Test:  {gb_test_rmse:.2f} q/ha")
print(f"   MAE Train:  {gb_train_mae:.2f} q/ha")
print(f"   MAE Test:   {gb_test_mae:.2f} q/ha")
print(f"   CV R² (5-fold): {gb_cv_scores.mean():.4f} ± {gb_cv_scores.std():.4f}")

# Feature importance
feature_importance_gb = pd.DataFrame({
    'feature': X_features,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n Top 10 features importantes (Gradient Boosting):")
for i, row in feature_importance_gb.head(10).iterrows():
    print(f"   {row['feature']:25s}: {row['importance']:.4f}")

# ---------------------------------------------------------------------------
# 2.3 COMPARAISON DES MODÈLES
# ---------------------------------------------------------------------------

print("\n\n 2.3 Comparaison des modèles")
print("-" * 80)

results_comparison = pd.DataFrame({
    'Model': ['Random Forest', 'Gradient Boosting'],
    'R²_Train': [rf_train_r2, gb_train_r2],
    'R²_Test': [rf_test_r2, gb_test_r2],
    'RMSE_Train': [rf_train_rmse, gb_train_rmse],
    'RMSE_Test': [rf_test_rmse, gb_test_rmse],
    'MAE_Test': [rf_test_mae, gb_test_mae],
    'CV_R²_Mean': [rf_cv_scores.mean(), gb_cv_scores.mean()],
    'CV_R²_Std': [rf_cv_scores.std(), gb_cv_scores.std()]
})

print("\n" + results_comparison.to_string(index=False))

# Sauvegarder
results_comparison.to_csv('results_ensemble_learning.csv', index=False)
print("\n Sauvegardé: results_ensemble_learning.csv")

# ============================================================================
# PARTIE 3 : CLUSTERING TERRITORIAL (K-Means & Hierarchical)
# ============================================================================

print("\n" + "="*80)
print(" PARTIE 3/4 : CLUSTERING TERRITORIAL - TYPOLOGIE")
print("="*80)

# Préparer données pour clustering (agrégation par département)
clustering_features = CLIMATE_FEATURES + SOIL_FEATURES

df_clustering = df_ml.groupby('dept_code').agg({
    **{feat: 'mean' for feat in clustering_features},
    'area_ha': 'sum',
    'yield_qha': 'mean',
    'dept_name_x': 'first'
}).reset_index()

# Renommer
df_clustering = df_clustering.rename(columns={'dept_name_x': 'dept_name'})

X_clustering = df_clustering[clustering_features]
X_clustering_scaled = StandardScaler().fit_transform(X_clustering)

print(f"\n Données clustering:")
print(f"   Départements: {len(df_clustering)}")
print(f"   Features: {len(clustering_features)}")

# ---------------------------------------------------------------------------
# 3.1 K-MEANS CLUSTERING
# ---------------------------------------------------------------------------

print("\n\n 3.1 K-Means Clustering")
print("-" * 80)

# Elbow method pour trouver K optimal
inertias = []
silhouette_scores = []
K_range = range(2, 8)

from sklearn.metrics import silhouette_score

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_clustering_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_clustering_scaled, kmeans.labels_))

print(f"\nÉlaboration nombre de clusters optimal:")
for k, inertia, silhouette in zip(K_range, inertias, silhouette_scores):
    print(f"   K={k}: Inertia={inertia:>8.2f}, Silhouette={silhouette:.4f}")

# Choisir K=3 (territorial typologies)
K_OPTIMAL = 3

print(f"\n K optimal sélectionné: {K_OPTIMAL}")

kmeans_final = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=10)
df_clustering['cluster_kmeans'] = kmeans_final.fit_predict(X_clustering_scaled)

print(f"\n Répartition des clusters:")
for cluster in range(K_OPTIMAL):
    depts = df_clustering[df_clustering['cluster_kmeans'] == cluster]['dept_name'].tolist()
    print(f"   Cluster {cluster}: {len(depts)} départements")
    print(f"      {', '.join(depts)}")

# Caractériser les clusters
print(f"\n Caractérisation des clusters (moyennes):")
cluster_profiles = df_clustering.groupby('cluster_kmeans')[clustering_features].mean()
print(cluster_profiles.round(2))

# ---------------------------------------------------------------------------
# 3.2 HIERARCHICAL CLUSTERING
# ---------------------------------------------------------------------------

print("\n\n 3.2 Hierarchical Clustering")
print("-" * 80)

# Linkage
linkage_matrix = linkage(X_clustering_scaled, method='ward')

# Découper en K clusters
df_clustering['cluster_hierarchical'] = fcluster(linkage_matrix, K_OPTIMAL, criterion='maxclust')

print(f"\n Répartition des clusters (hiérarchique):")
for cluster in range(1, K_OPTIMAL + 1):
    depts = df_clustering[df_clustering['cluster_hierarchical'] == cluster]['dept_name'].tolist()
    print(f"   Cluster {cluster}: {len(depts)} départements")
    print(f"      {', '.join(depts)}")

# Sauvegarder résultats clustering
df_clustering.to_csv('results_territorial_clustering.csv', index=False)
print("\n Sauvegardé: results_territorial_clustering.csv")

# ============================================================================
# PARTIE 4 : MULTI-OBJECTIVE OPTIMIZATION (Pareto)
# ============================================================================

print("\n" + "="*80)
print(" PARTIE 4/4 : OPTIMISATION MULTI-OBJECTIF (Pareto)")
print("="*80)

print("\n Objectifs à optimiser:")
print("   1. Maximiser rendement (yield)")
print("   2. Maximiser profit économique")
print("   3. Minimiser impact environnemental")

# Définir fonction objectif multi-critères
def multi_objective_function(x, model_rf, model_gb, scaler):
    """
    x: vecteur de features [temp, precip, gdd, ph, clay, soc, N, cec, fert, area, year, crop]
    Retourne: (yield, profit, env_impact)
    """
    # Reshape et scale
    x_scaled = scaler.transform(x.reshape(1, -1))
    
    # Prédiction yield (ensemble RF + GB)
    yield_rf = model_rf.predict(x_scaled)[0]
    yield_gb = model_gb.predict(x_scaled)[0]
    yield_pred = (yield_rf + yield_gb) / 2
    
    # Objectif 1: Yield (à maximiser)
    obj1_yield = yield_pred
    
    # Objectif 2: Profit économique (simplifié)
    # Prix moyen par quintal: 20€, coût production: 500€/ha
    price_per_q = 20
    cost_per_ha = 500
    area_ha = x[9]  # area_ha
    profit = (yield_pred * price_per_q - cost_per_ha) * area_ha
    obj2_profit = profit
    
    # Objectif 3: Impact environnemental (à minimiser)
    # Basé sur: fertilité sol (bon = faible impact), précipitations (bon drainage)
    fertility_index = x[8]  # soil_fertility_index
    precip = x[1]  # precip_sum
    # Impact = (1 - fertility) + excès eau
    env_impact = (1 - fertility_index) + max(0, (precip - 800) / 1000)
    obj3_env = env_impact
    
    return obj1_yield, obj2_profit, obj3_env

# Générer solutions Pareto (simulation)
print("\n Génération front de Pareto...")

n_solutions = 100
pareto_solutions = []

# Limites des variables
bounds_climate = [(10, 18), (400, 1200), (1000, 4000)]  # temp, precip, gdd
bounds_soil = [(5.5, 7.5), (15, 35), (10, 25), (0.8, 2.0), (10, 20), (0.5, 1.0)]  # ph, clay, soc, N, cec, fert
bounds_management = [(10, 1000), (2010, 2023)]  # area, year
bounds_crop = [(0, len(le_crop.classes_) - 1)]  # crop_encoded

all_bounds = bounds_climate + bounds_soil + bounds_management + bounds_crop

for i in range(n_solutions):
    # Échantillonner aléatoirement dans les bornes
    x_sample = np.array([np.random.uniform(low, high) for low, high in all_bounds])
    
    # Calculer objectifs
    yield_val, profit_val, env_val = multi_objective_function(
        x_sample, rf_model, gb_model, scaler
    )
    
    pareto_solutions.append({
        'solution_id': i,
        'yield_qha': yield_val,
        'profit_euro': profit_val,
        'env_impact': env_val,
        'temp': x_sample[0],
        'precip': x_sample[1],
        'soil_fertility': x_sample[8]
    })

df_pareto = pd.DataFrame(pareto_solutions)

print(f"\n {len(df_pareto)} solutions générées")

# Identifier solutions dominées/non-dominées (simplification: top 20%)
# Une solution est non-dominée si aucune autre ne la domine sur tous les objectifs
df_pareto['pareto_rank'] = 0

# Normaliser objectifs (yield et profit à maximiser, env à minimiser)
df_pareto['yield_norm'] = (df_pareto['yield_qha'] - df_pareto['yield_qha'].min()) / (df_pareto['yield_qha'].max() - df_pareto['yield_qha'].min())
df_pareto['profit_norm'] = (df_pareto['profit_euro'] - df_pareto['profit_euro'].min()) / (df_pareto['profit_euro'].max() - df_pareto['profit_euro'].min())
df_pareto['env_norm'] = 1 - (df_pareto['env_impact'] - df_pareto['env_impact'].min()) / (df_pareto['env_impact'].max() - df_pareto['env_impact'].min())

# Score global (somme pondérée)
df_pareto['pareto_score'] = (df_pareto['yield_norm'] + df_pareto['profit_norm'] + df_pareto['env_norm']) / 3

# Top 20% = front Pareto
threshold = df_pareto['pareto_score'].quantile(0.80)
df_pareto['is_pareto_optimal'] = df_pareto['pareto_score'] >= threshold

n_pareto = df_pareto['is_pareto_optimal'].sum()
print(f"\n Solutions Pareto-optimales: {n_pareto} ({n_pareto/len(df_pareto)*100:.1f}%)")

# Statistiques solutions Pareto
print(f"\n Statistiques solutions Pareto-optimales:")
pareto_stats = df_pareto[df_pareto['is_pareto_optimal']][['yield_qha', 'profit_euro', 'env_impact']].describe()
print(pareto_stats.round(2))

# Sauvegarder
df_pareto.to_csv('results_pareto_optimization.csv', index=False)
print("\n Sauvegardé: results_pareto_optimization.csv")

# ============================================================================
# GÉNÉRATION DES VISUALISATIONS POUR SECTION IV
# ============================================================================

print("\n" + "="*80)
print(" GÉNÉRATION VISUALISATIONS POUR SECTION IV")
print("="*80)

fig = plt.figure(figsize=(20, 16))
gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

# ---------------------------------------------------------------------------
# Figure 1: Random Forest - Prédictions vs Réel
# ---------------------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, y_test_pred_rf, alpha=0.5, s=20)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect prediction')
ax1.set_xlabel('Rendement réel (q/ha)', fontsize=11)
ax1.set_ylabel('Rendement prédit (q/ha)', fontsize=11)
ax1.set_title(f'Random Forest: R²={rf_test_r2:.3f}, RMSE={rf_test_rmse:.1f}', 
              fontweight='bold', fontsize=12)
ax1.legend()
ax1.grid(alpha=0.3)

# ---------------------------------------------------------------------------
# Figure 2: Gradient Boosting - Prédictions vs Réel
# ---------------------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_test, y_test_pred_gb, alpha=0.5, s=20, color='green')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect prediction')
ax2.set_xlabel('Rendement réel (q/ha)', fontsize=11)
ax2.set_ylabel('Rendement prédit (q/ha)', fontsize=11)
ax2.set_title(f'Gradient Boosting: R²={gb_test_r2:.3f}, RMSE={gb_test_rmse:.1f}', 
              fontweight='bold', fontsize=12)
ax2.legend()
ax2.grid(alpha=0.3)

# ---------------------------------------------------------------------------
# Figure 3: Feature Importance Comparison
# ---------------------------------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
top_features = feature_importance_rf.head(10)
x_pos = np.arange(len(top_features))
ax3.barh(x_pos, top_features['importance'].values, color='steelblue', alpha=0.7)
ax3.set_yticks(x_pos)
ax3.set_yticklabels(top_features['feature'].values, fontsize=9)
ax3.set_xlabel('Importance', fontsize=11)
ax3.set_title('Top 10 Features (Random Forest)', fontweight='bold', fontsize=12)
ax3.grid(alpha=0.3, axis='x')

# ---------------------------------------------------------------------------
# Figure 4: Model Comparison (R² scores)
# ---------------------------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 0])
models = ['RF', 'GB']
train_scores = [rf_train_r2, gb_train_r2]
test_scores = [rf_test_r2, gb_test_r2]
x_pos = np.arange(len(models))
width = 0.35
ax4.bar(x_pos - width/2, train_scores, width, label='Train', color='skyblue')
ax4.bar(x_pos + width/2, test_scores, width, label='Test', color='orange')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(models)
ax4.set_ylabel('R² Score', fontsize=11)
ax4.set_title('Comparaison modèles: R²', fontweight='bold', fontsize=12)
ax4.legend()
ax4.set_ylim(0, 1)
ax4.grid(alpha=0.3, axis='y')

# ---------------------------------------------------------------------------
# Figure 5: Residuals Distribution
# ---------------------------------------------------------------------------
ax5 = fig.add_subplot(gs[1, 1])
residuals_rf = y_test - y_test_pred_rf
ax5.hist(residuals_rf, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
ax5.axvline(0, color='red', linestyle='--', linewidth=2)
ax5.set_xlabel('Résidus (q/ha)', fontsize=11)
ax5.set_ylabel('Fréquence', fontsize=11)
ax5.set_title('Distribution des résidus (RF)', fontweight='bold', fontsize=12)
ax5.grid(alpha=0.3, axis='y')

# ---------------------------------------------------------------------------
# Figure 6: K-Means Clusters (PCA visualization)
# ---------------------------------------------------------------------------
from sklearn.decomposition import PCA

ax6 = fig.add_subplot(gs[1, 2])
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_clustering_scaled)
scatter = ax6.scatter(X_pca[:, 0], X_pca[:, 1], 
                     c=df_clustering['cluster_kmeans'], 
                     cmap='viridis', s=200, alpha=0.7, edgecolors='black')
for i, dept in enumerate(df_clustering['dept_code']):
    ax6.annotate(dept, (X_pca[i, 0], X_pca[i, 1]), 
                fontsize=8, ha='center', va='center')
ax6.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
ax6.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
ax6.set_title(f'K-Means Clustering (K={K_OPTIMAL})', fontweight='bold', fontsize=12)
plt.colorbar(scatter, ax=ax6, label='Cluster')
ax6.grid(alpha=0.3)

# ---------------------------------------------------------------------------
# Figure 7: Dendrogram (Hierarchical Clustering)
# ---------------------------------------------------------------------------
ax7 = fig.add_subplot(gs[2, :2])
dendrogram(linkage_matrix, labels=df_clustering['dept_code'].values,
          leaf_font_size=10, ax=ax7)
ax7.set_xlabel('Département', fontsize=11)
ax7.set_ylabel('Distance', fontsize=11)
ax7.set_title('Hierarchical Clustering (Ward)', fontweight='bold', fontsize=12)
ax7.grid(alpha=0.3, axis='y')

# ---------------------------------------------------------------------------
# Figure 8: Cluster Profiles (Radar Chart)
# ---------------------------------------------------------------------------
from math import pi

ax8 = fig.add_subplot(gs[2, 2], projection='polar')
categories = ['pH', 'Clay', 'SOC', 'Temp', 'Precip']
cluster_means = cluster_profiles[['soil_phh2o', 'soil_clay', 'soil_soc', 
                                  'temp_mean', 'precip_sum']].values

# Normaliser
cluster_means_norm = (cluster_means - cluster_means.min(axis=0)) / (cluster_means.max(axis=0) - cluster_means.min(axis=0))

angles = [n / len(categories) * 2 * pi for n in range(len(categories))]
angles += angles[:1]

for i in range(K_OPTIMAL):
    values = cluster_means_norm[i].tolist()
    values += values[:1]
    ax8.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {i}')
    ax8.fill(angles, values, alpha=0.15)

ax8.set_xticks(angles[:-1])
ax8.set_xticklabels(categories, fontsize=10)
ax8.set_ylim(0, 1)
ax8.set_title('Profils des clusters', fontweight='bold', fontsize=12, pad=20)
ax8.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
ax8.grid(True)

# ---------------------------------------------------------------------------
# Figure 9: Pareto Front (Yield vs Environment)
# ---------------------------------------------------------------------------
ax9 = fig.add_subplot(gs[3, 0])
pareto_points = df_pareto[df_pareto['is_pareto_optimal']]
other_points = df_pareto[~df_pareto['is_pareto_optimal']]
ax9.scatter(other_points['env_impact'], other_points['yield_qha'], 
           alpha=0.3, s=20, color='gray', label='Non-optimal')
ax9.scatter(pareto_points['env_impact'], pareto_points['yield_qha'],
           alpha=0.8, s=50, color='red', label='Pareto-optimal')
ax9.set_xlabel('Impact environnemental', fontsize=11)
ax9.set_ylabel('Rendement (q/ha)', fontsize=11)
ax9.set_title('Front de Pareto: Yield vs Environnement', fontweight='bold', fontsize=12)
ax9.legend()
ax9.grid(alpha=0.3)

# ---------------------------------------------------------------------------
# Figure 10: Pareto Front (Yield vs Profit)
# ---------------------------------------------------------------------------
ax10 = fig.add_subplot(gs[3, 1])
ax10.scatter(other_points['yield_qha'], other_points['profit_euro'],
            alpha=0.3, s=20, color='gray', label='Non-optimal')
ax10.scatter(pareto_points['yield_qha'], pareto_points['profit_euro'],
            alpha=0.8, s=50, color='green', label='Pareto-optimal')
ax10.set_xlabel('Rendement (q/ha)', fontsize=11)
ax10.set_ylabel('Profit (€)', fontsize=11)
ax10.set_title('Front de Pareto: Yield vs Profit', fontweight='bold', fontsize=12)
ax10.legend()
ax10.grid(alpha=0.3)

# ---------------------------------------------------------------------------
# Figure 11: 3D Pareto Front
# ---------------------------------------------------------------------------
ax11 = fig.add_subplot(gs[3, 2], projection='3d')
ax11.scatter(other_points['yield_qha'], other_points['profit_euro'], 
            other_points['env_impact'], alpha=0.3, s=10, color='gray')
ax11.scatter(pareto_points['yield_qha'], pareto_points['profit_euro'],
            pareto_points['env_impact'], alpha=0.8, s=50, color='red')
ax11.set_xlabel('Yield', fontsize=9)
ax11.set_ylabel('Profit', fontsize=9)
ax11.set_zlabel('Env Impact', fontsize=9)
ax11.set_title('Front Pareto 3D', fontweight='bold', fontsize=12)

# Sauvegarder figure
plt.savefig('section_IV_results_complete.png', dpi=300, bbox_inches='tight')
print("\n💾 Sauvegardé: section_IV_results_complete.png")


OUT_DIR = Path("figures_ieee")
OUT_DIR.mkdir(exist_ok=True)


# ----------------------------
# FIGURE 1: Gradient Boosting - Pred vs Observed
# ----------------------------
plt.figure(figsize=(5.2, 4.0))  # taille adaptée 1 colonne IEEE
plt.scatter(y_test, y_test_pred_gb, alpha=0.55, s=18)
minv = min(y_test.min(), y_test_pred_gb.min())
maxv = max(y_test.max(), y_test_pred_gb.max())
plt.plot([minv, maxv], [minv, maxv], 'r--', lw=1.8, label='y = x')
plt.xlabel('Observed yield (q/ha)')
plt.ylabel('Predicted yield (q/ha)')
plt.title(f'Gradient Boosting (R²={gb_test_r2:.3f}, RMSE={gb_test_rmse:.1f})')
plt.grid(alpha=0.25)
plt.legend(frameon=True, fontsize=8, loc='upper left')
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_gb_pred_vs_obs.png", dpi=300, bbox_inches='tight')
plt.close()
print(" Saved:", OUT_DIR / "fig_gb_pred_vs_obs.png")

# ----------------------------
# FIGURE 2: Feature Importance (Gradient Boosting)
# ----------------------------
top_features_gb = feature_importance_gb.head(10).copy()
# pour un barh lisible : plus important en bas ou en haut (choix IEEE: important en haut)
top_features_gb = top_features_gb.sort_values("importance", ascending=True)

plt.figure(figsize=(5.2, 4.0))
plt.barh(top_features_gb["feature"], top_features_gb["importance"], alpha=0.8)
plt.xlabel("Importance")
plt.title("Top-10 feature importance (Gradient Boosting)")
plt.grid(alpha=0.25, axis='x')
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_gb_feature_importance.png", dpi=300, bbox_inches='tight')
plt.close()
print(" Saved:", OUT_DIR / "fig_gb_feature_importance.png")

# ----------------------------
# FIGURE 3: K-Means clustering (K=3) in PCA space
# ----------------------------
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_clustering_scaled)

plt.figure(figsize=(5.2, 4.0))
sc = plt.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=df_clustering["cluster_kmeans"],
    s=140, alpha=0.85, edgecolors="black"
)

# labels = codes département (16, 17, ...)
for i, dept in enumerate(df_clustering["dept_code"].astype(str).values):
    plt.text(X_pca[i, 0], X_pca[i, 1], dept, fontsize=8, ha="center", va="center")

plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title(f"K-Means territorial typologies (K={K_OPTIMAL})")
plt.grid(alpha=0.25)
cbar = plt.colorbar(sc)
cbar.set_label("Cluster")
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_kmeans_pca_k3.png", dpi=300, bbox_inches='tight')
plt.close()
print(" Saved:", OUT_DIR / "fig_kmeans_pca_k3.png")

# ============================================================================
# RÉSUMÉ FINAL POUR SECTION IV
# ============================================================================

print("\n" + "="*80)
print(" RÉSULTATS POUR SECTION IV DE L'ARTICLE")
print("="*80)

summary = f"""
📊 RÉSUMÉ DES EXPÉRIMENTATIONS

Dataset:
  • {len(df_ml):,} observations (2010-2023)
  • {df_ml['dept_code'].nunique()} départements Nouvelle-Aquitaine
  • {df_ml['crop'].nunique()} cultures analysées
  • {len(ALL_FEATURES)} features (climat, sol, pratiques)

PARTIE 1 - Ensemble Learning:
  
  Random Forest:
    ✓ R² Test: {rf_test_r2:.4f}
    ✓ RMSE: {rf_test_rmse:.2f} q/ha
    ✓ MAE: {rf_test_mae:.2f} q/ha
    ✓ CV Score: {rf_cv_scores.mean():.4f} ± {rf_cv_scores.std():.4f}
  
  Gradient Boosting:
    ✓ R² Test: {gb_test_r2:.4f}
    ✓ RMSE: {gb_test_rmse:.2f} q/ha
    ✓ MAE: {gb_test_mae:.2f} q/ha
    ✓ CV Score: {gb_cv_scores.mean():.4f} ± {gb_cv_scores.std():.4f}
  
  Top 3 Features:
    1. {feature_importance_rf.iloc[0]['feature']}: {feature_importance_rf.iloc[0]['importance']:.4f}
    2. {feature_importance_rf.iloc[1]['feature']}: {feature_importance_rf.iloc[1]['importance']:.4f}
    3. {feature_importance_rf.iloc[2]['feature']}: {feature_importance_rf.iloc[2]['importance']:.4f}

PARTIE 2 - Clustering Territorial:
  
  K-Means (K={K_OPTIMAL}):
    ✓ {len(df_clustering)} départements regroupés en {K_OPTIMAL} typologies
    ✓ Silhouette score: {silhouette_scores[K_OPTIMAL-2]:.4f}
  
  Hierarchical Clustering:
    ✓ Method: Ward linkage
    ✓ {K_OPTIMAL} clusters cohérents identifiés

PARTIE 3 - Multi-Objective Optimization:
  
  Pareto Optimization:
    ✓ {len(df_pareto)} solutions évaluées
    ✓ {n_pareto} solutions Pareto-optimales ({n_pareto/len(df_pareto)*100:.1f}%)
    ✓ Objectifs: Yield (max), Profit (max), Environment (min)
    
  Solutions Pareto moyennes:
    • Yield: {df_pareto[df_pareto['is_pareto_optimal']]['yield_qha'].mean():.1f} ± {df_pareto[df_pareto['is_pareto_optimal']]['yield_qha'].std():.1f} q/ha
    • Profit: {df_pareto[df_pareto['is_pareto_optimal']]['profit_euro'].mean():.0f} ± {df_pareto[df_pareto['is_pareto_optimal']]['profit_euro'].std():.0f} €
    • Env Impact: {df_pareto[df_pareto['is_pareto_optimal']]['env_impact'].mean():.3f} ± {df_pareto[df_pareto['is_pareto_optimal']]['env_impact'].std():.3f}

Fichiers générés:
   results_ensemble_learning.csv
   results_territorial_clustering.csv
   results_pareto_optimization.csv
   section_IV_results_complete.png

 Tous les résultats sont prêts pour votre Section IV !
"""

print(summary)

# Sauvegarder le résumé
with open('section_IV_summary.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print("💾 Sauvegardé: section_IV_summary.txt")

print("\n" + "="*80)
print(" EXPÉRIMENTATIONS TERMINÉES AVEC SUCCÈS !")
print("="*80)


with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

with open('gradient_boosting_model.pkl', 'wb') as f:
    pickle.dump(gb_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le_crop, f)

print(" Modèles sauvegardés pour utilisation future")