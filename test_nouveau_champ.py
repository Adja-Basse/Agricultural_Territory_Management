"""
TEST DU FRAMEWORK SUR UN NOUVEAU CHAMP
Recommandations agricoles personnalisées

Utilise les modèles entraînés pour:
1. Prédire le rendement attendu
2. Identifier la typologie territoriale
3. Générer recommandations optimales

Auteur: Adja Fatou Basse
Date: 04/01/2026
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("TEST FRAMEWORK SUR NOUVEAU CHAMP")
print("="*80)

# ============================================================================
# ETAPE 1 : CHARGER LES MODELES ENTRAINES
# ============================================================================

print("\nChargement des modèles...")

try:
    with open('random_forest_model.pkl', 'rb') as f:
        rf_model = pickle.load(f)
    print("   Random Forest chargé")
    
    with open('gradient_boosting_model.pkl', 'rb') as f:
        gb_model = pickle.load(f)
    print("   Gradient Boosting chargé")
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("   Scaler chargé")
    
    with open('label_encoder.pkl', 'rb') as f:
        le_crop = pickle.load(f)
    print("   Label Encoder chargé")
    
    models_loaded = True
    print("\nModèles chargés avec succès")
    
except FileNotFoundError as e:
    print(f"\nERREUR: Fichier modèle non trouvé: {e}")
    print("Veuillez d'abord exécuter section_IV_ML_experiments.py avec sauvegarde")
    models_loaded = False

# ============================================================================
# ETAPE 2 : DEFINIR LES CARACTERISTIQUES DU NOUVEAU CHAMP
# ============================================================================

print("\n" + "="*80)
print("DEFINITION DU NOUVEAU CHAMP")
print("="*80)

# Exemple: Nouveau champ en Gironde (033)
# MODIFIEZ CES VALEURS SELON VOTRE CHAMP
nouveau_champ = {
    # LOCALISATION
    'dept_code': '033',
    'dept_name': 'Gironde',
    
    # CLIMAT (moyenne départementale ou données 2024)
    'temp_mean': 15.34,      # Température moyenne annuelle (°C)
    'precip_sum': 61574.5,   # Précipitations annuelles (mm)
    'gdd': 1950.5,           # Growing Degree Days
    
    # SOL (analyse de sol du champ)
    'soil_phh2o': 6.7,       # pH du sol
    'soil_clay': 21.2,       # Argile (%)
    'soil_soc': 13.5,        # Carbone organique (g/kg)
    'soil_nitrogen': 1.3,    # Azote (g/kg)
    'soil_cec': 12.9,        # CEC (cmol/kg)
    'soil_fertility_index': 0.72,  # Indice fertilité
    
    # PRATIQUES ENVISAGEES
    'area_ha': 50,           # Surface du champ (hectares)
    'year': 2024,            # Année de culture
}

print("\nLocalisation:")
print(f"   Département: {nouveau_champ['dept_name']} ({nouveau_champ['dept_code']})")
print(f"   Surface: {nouveau_champ['area_ha']} ha")
print(f"   Année: {nouveau_champ['year']}")

print("\nConditions climatiques:")
print(f"   Température: {nouveau_champ['temp_mean']:.1f} degres C")
print(f"   Précipitations: {nouveau_champ['precip_sum']:.0f} mm/an")
print(f"   GDD: {nouveau_champ['gdd']:.0f}")

print("\nCaractéristiques du sol:")
print(f"   pH: {nouveau_champ['soil_phh2o']:.1f}")
print(f"   Argile: {nouveau_champ['soil_clay']:.1f}%")
print(f"   Carbone organique: {nouveau_champ['soil_soc']:.1f} g/kg")
print(f"   Azote: {nouveau_champ['soil_nitrogen']:.1f} g/kg")
print(f"   Indice fertilité: {nouveau_champ['soil_fertility_index']:.2f}")

# ============================================================================
# ETAPE 3 : IDENTIFIER LA TYPOLOGIE TERRITORIALE
# ============================================================================

print("\n" + "="*80)
print("IDENTIFICATION TYPOLOGIE TERRITORIALE")
print("="*80)

# Charger les résultats de clustering
clustering_file = 'results_territorial_clustering.csv'

if Path(clustering_file).exists():
    df_clusters = pd.read_csv(clustering_file)
    
    # Trouver le cluster du département
    dept_cluster = df_clusters[df_clusters['dept_code'] == nouveau_champ['dept_code']]
    
    if not dept_cluster.empty:
        cluster_id = int(dept_cluster['cluster_kmeans'].values[0])
        print(f"\nTypologie identifiée: Cluster {cluster_id}")
        
        # Caractériser le cluster
        cluster_depts = df_clusters[df_clusters['cluster_kmeans'] == cluster_id]['dept_name'].tolist()
        print(f"\nDépartements similaires (même cluster):")
        for dept in cluster_depts:
            print(f"   - {dept}")
        
        # Profil du cluster
        cluster_profile = df_clusters[df_clusters['cluster_kmeans'] == cluster_id].iloc[0]
        print(f"\nProfil pédoclimatique du cluster:")
        print(f"   pH moyen: {cluster_profile['soil_phh2o']:.2f}")
        print(f"   SOC moyen: {cluster_profile['soil_soc']:.2f} g/kg")
        print(f"   Fertilité: {cluster_profile['soil_fertility_index']:.2f}")
    else:
        print(f"\nDépartement {nouveau_champ['dept_code']} non trouvé dans clustering")
        cluster_id = None
else:
    print(f"\nFichier {clustering_file} non trouvé")
    print("Exécutez d'abord section_IV_ML_experiments.py")
    cluster_id = None

# ============================================================================
# ETAPE 4 : PREDICTION DU RENDEMENT POUR DIFFERENTES CULTURES
# ============================================================================

print("\n" + "="*80)
print("PREDICTION RENDEMENT POUR DIFFERENTES CULTURES")
print("="*80)

# Cultures à tester
cultures_test = [
    '01 - Blé tendre d\'hiver et épeautre',
    '15 - Maïs grain non irrigué',
    '32 - Tournesol',
    '06 - Orge d\'hiver',
    '31 - Colza d\'hiver'
]

# Prix de vente moyens par quintal (euros)
prix_cultures = {
    '01 - Blé tendre d\'hiver et épeautre': 20,
    '15 - Maïs grain non irrigué': 18,
    '32 - Tournesol': 35,
    '06 - Orge d\'hiver': 18,
    '31 - Colza d\'hiver': 40
}

# Impact environnemental relatif (0=faible, 1=fort)
impact_env_cultures = {
    '01 - Blé tendre d\'hiver et épeautre': 0.30,
    '15 - Maïs grain non irrigué': 0.45,
    '32 - Tournesol': 0.20,
    '06 - Orge d\'hiver': 0.25,
    '31 - Colza d\'hiver': 0.35
}

predictions = []

if models_loaded:
    print("\nUtilisation des modèles entraînés pour prédiction...\n")
    
    # Préparer features de base
    features_base = [
        nouveau_champ['temp_mean'],
        nouveau_champ['precip_sum'],
        nouveau_champ['gdd'],
        nouveau_champ['soil_phh2o'],
        nouveau_champ['soil_clay'],
        nouveau_champ['soil_soc'],
        nouveau_champ['soil_nitrogen'],
        nouveau_champ['soil_cec'],
        nouveau_champ['soil_fertility_index'],
        nouveau_champ['area_ha'],
        nouveau_champ['year']
    ]
    
    for culture in cultures_test:
        try:
            # Encoder la culture
            crop_encoded = le_crop.transform([culture])[0]
            
            # Créer vecteur features
            X_nouveau = np.array(features_base + [crop_encoded]).reshape(1, -1)
            
            # Normaliser
            X_scaled = scaler.transform(X_nouveau)
            
            # Prédire avec les deux modèles
            yield_pred_rf = rf_model.predict(X_scaled)[0]
            yield_pred_gb = gb_model.predict(X_scaled)[0]
            
            # Moyenne ensemble
            yield_pred = (yield_pred_rf + yield_pred_gb) / 2
            
            # Calcul profit
            prix_par_q = prix_cultures.get(culture, 20)
            cout_production = 800  # euros/ha
            
            revenu = yield_pred * prix_par_q * nouveau_champ['area_ha']
            cout = cout_production * nouveau_champ['area_ha']
            profit = revenu - cout
            
            # Impact environnemental
            impact_env = impact_env_cultures.get(culture, 0.3)
            
            # Score global (rendement 40%, profit 40%, environnement 20%)
            score_global = (
                (yield_pred / 100) * 40 + 
                (profit / 50000) * 40 + 
                (1 - impact_env) * 20
            )
            
            predictions.append({
                'culture': culture,
                'rendement_predit_rf': yield_pred_rf,
                'rendement_predit_gb': yield_pred_gb,
                'rendement_predit': yield_pred,
                'prix_unitaire': prix_par_q,
                'revenu_total': revenu,
                'cout_total': cout,
                'profit_net': profit,
                'impact_env': impact_env,
                'score_global': score_global
            })
            
        except ValueError:
            print(f"   Culture {culture} non trouvée dans le label encoder")
            continue

else:
    print("\nModèles non disponibles, prédiction impossible")
    print("Veuillez d'abord exécuter section_IV_ML_experiments.py")

# ============================================================================
# ETAPE 5 : AFFICHAGE DES RESULTATS
# ============================================================================

if predictions:
    # Trier par score global
    df_predictions = pd.DataFrame(predictions).sort_values('score_global', ascending=False)
    
    print("="*80)
    print("RESULTATS DES PREDICTIONS (Trié par score global)")
    print("="*80)
    
    for idx, row in df_predictions.iterrows():
        print(f"\n{row['culture']}")
        print(f"   Rendement RF:      {row['rendement_predit_rf']:>6.1f} q/ha")
        print(f"   Rendement GB:      {row['rendement_predit_gb']:>6.1f} q/ha")
        print(f"   Rendement moyen:   {row['rendement_predit']:>6.1f} q/ha")
        print(f"   Revenu total:      {row['revenu_total']:>10,.0f} euros")
        print(f"   Coût production:   {row['cout_total']:>10,.0f} euros")
        print(f"   Profit net:        {row['profit_net']:>10,.0f} euros")
        print(f"   Impact env.:       {row['impact_env']:>6.2f} (0=faible, 1=fort)")
        print(f"   Score global:      {row['score_global']:>6.1f}/100")
    
    # ============================================================================
    # ETAPE 6 : RECOMMANDATION FINALE
    # ============================================================================
    
    print("\n" + "="*80)
    print("RECOMMANDATION FINALE")
    print("="*80)
    
    best_culture = df_predictions.iloc[0]
    
    print(f"\nCulture recommandée: {best_culture['culture']}")
    print(f"\nRaisons:")
    print(f"   1. Rendement attendu: {best_culture['rendement_predit']:.1f} q/ha")
    print(f"   2. Profit net estimé: {best_culture['profit_net']:,.0f} euros")
    print(f"   3. Impact environnemental: {best_culture['impact_env']:.2f}")
    print(f"   4. Score global: {best_culture['score_global']:.1f}/100")
    
    # Recommandations pratiques
    print(f"\nRecommandations pratiques:")
    
    recommendations = []
    
    if nouveau_champ['soil_phh2o'] < 6.0:
        recommendations.append(
            f"   - pH acide ({nouveau_champ['soil_phh2o']:.1f}): "
            f"Chaulage recommandé (apport de calcaire)"
        )
    elif nouveau_champ['soil_phh2o'] > 7.5:
        recommendations.append(
            f"   - pH basique ({nouveau_champ['soil_phh2o']:.1f}): "
            f"Surveiller disponibilité des micronutriments"
        )
    
    if nouveau_champ['soil_soc'] < 12:
        recommendations.append(
            f"   - Carbone organique faible ({nouveau_champ['soil_soc']:.1f} g/kg): "
            f"Apport de matière organique recommandé"
        )
    
    if nouveau_champ['soil_nitrogen'] < 1.2:
        recommendations.append(
            f"   - Azote faible ({nouveau_champ['soil_nitrogen']:.1f} g/kg): "
            f"Fertilisation azotée à prévoir"
        )
    
    if nouveau_champ['soil_clay'] > 30:
        recommendations.append(
            f"   - Sol argileux ({nouveau_champ['soil_clay']:.1f}%): "
            f"Attention au drainage et travail du sol"
        )
    
    if recommendations:
        for rec in recommendations:
            print(rec)
    else:
        print("   - Conditions pédologiques satisfaisantes")
    
    if cluster_id is not None:
        print(f"\nContexte territorial:")
        print(f"   Votre champ appartient au Cluster {cluster_id}")
        print(f"   Pratiques adaptées aux départements similaires identifiés")
    
    # Top 3 cultures alternatives
    print(f"\nTop 3 cultures alternatives:")
    for i, (idx, row) in enumerate(df_predictions.head(3).iterrows(), 1):
        print(f"   {i}. {row['culture'][:40]:40s} - Score: {row['score_global']:.1f}/100")
    
    # ============================================================================
    # ETAPE 7 : VISUALISATION COMPARATIVE
    # ============================================================================
    
    print("\n" + "="*80)
    print("GENERATION VISUALISATION COMPARATIVE")
    print("="*80)
    
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Rendements comparés
    ax1 = axes[0, 0]
    cultures_short = [c.split(' - ')[1] if ' - ' in c else c for c in df_predictions['culture']]
    rendements = df_predictions['rendement_predit'].tolist()
    colors = ['green' if i == 0 else 'steelblue' for i in range(len(cultures_short))]
    ax1.barh(cultures_short, rendements, color=colors)
    ax1.set_xlabel('Rendement prédit (q/ha)', fontsize=12)
    ax1.set_title('Rendements prédits par culture', fontweight='bold', fontsize=13)
    ax1.grid(alpha=0.3, axis='x')
    
    # 2. Profits comparés
    ax2 = axes[0, 1]
    profits = df_predictions['profit_net'].tolist()
    colors = ['green' if i == 0 else 'steelblue' for i in range(len(cultures_short))]
    ax2.barh(cultures_short, profits, color=colors)
    ax2.set_xlabel('Profit net (euros)', fontsize=12)
    ax2.set_title('Profits nets estimés', fontweight='bold', fontsize=13)
    ax2.grid(alpha=0.3, axis='x')
    
    # 3. Impact environnemental
    ax3 = axes[1, 0]
    impacts = df_predictions['impact_env'].tolist()
    colors = ['red' if imp > 0.4 else 'orange' if imp > 0.3 else 'green' for imp in impacts]
    ax3.barh(cultures_short, impacts, color=colors)
    ax3.set_xlabel('Impact environnemental', fontsize=12)
    ax3.set_title('Impact environnemental par culture', fontweight='bold', fontsize=13)
    ax3.grid(alpha=0.3, axis='x')
    ax3.set_xlim(0, 1)
    
    # 4. Radar chart - Comparaison multicritère top 3
    ax4 = plt.subplot(2, 2, 4, projection='polar')
    
    categories = ['Rendement', 'Profit', 'Eco-friendly']
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    for idx, row in df_predictions.head(3).iterrows():
        # Normaliser les valeurs 0-1
        values = [
            row['rendement_predit'] / df_predictions['rendement_predit'].max(),
            row['profit_net'] / df_predictions['profit_net'].max(),
            1 - row['impact_env']
        ]
        values += values[:1]
        
        culture_label = row['culture'].split(' - ')[1] if ' - ' in row['culture'] else row['culture']
        ax4.plot(angles, values, 'o-', linewidth=2, label=culture_label[:20])
        ax4.fill(angles, values, alpha=0.15)
    
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(categories, fontsize=11)
    ax4.set_ylim(0, 1)
    ax4.set_title('Comparaison multicritère (Top 3)', fontweight='bold', fontsize=13, pad=20)
    ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('nouveau_champ_recommandations.png', dpi=300, bbox_inches='tight')
    print("\nSauvegardé: nouveau_champ_recommandations.png")
    
    # Sauvegarder résultats
    df_predictions.to_csv('nouveau_champ_predictions.csv', index=False)
    print("Sauvegardé: nouveau_champ_predictions.csv")
    
    # ============================================================================
    # RESUME FINAL
    # ============================================================================
    
    print("\n" + "="*80)
    print("ANALYSE TERMINEE")
    print("="*80)
    
    print(f"""
RESUME POUR LE NOUVEAU CHAMP

Localisation:
  Département: {nouveau_champ['dept_name']} ({nouveau_champ['dept_code']})
  Surface: {nouveau_champ['area_ha']} ha
  Cluster territorial: {cluster_id if cluster_id is not None else 'Non identifié'}

Caractéristiques:
  pH: {nouveau_champ['soil_phh2o']:.1f}
  Fertilité: {nouveau_champ['soil_fertility_index']:.2f}/1.00
  Climat: {nouveau_champ['temp_mean']:.1f} degres C, {nouveau_champ['precip_sum']:.0f} mm

CULTURE RECOMMANDEE: {best_culture['culture']}
  Rendement attendu: {best_culture['rendement_predit']:.1f} q/ha
  Profit net estimé: {best_culture['profit_net']:,.0f} euros
  Impact environnemental: {best_culture['impact_env']:.2f}
  Score global: {best_culture['score_global']:.1f}/100

Alternatives:
  2. {df_predictions.iloc[1]['culture']} (score: {df_predictions.iloc[1]['score_global']:.1f})
  3. {df_predictions.iloc[2]['culture']} (score: {df_predictions.iloc[2]['score_global']:.1f})

Fichiers générés:
  nouveau_champ_predictions.csv
  nouveau_champ_recommandations.png
""")

print("="*80)
print("Recommandations prêtes pour le nouveau champ")
print("="*80)
