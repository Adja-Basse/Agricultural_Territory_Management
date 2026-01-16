"""
Client Python pour tester l'API Agricultural Territory Management

Exemples d'utilisation de tous les endpoints
"""

import requests
import json

# Configuration
API_URL = "http://localhost:8000"

def test_health():
    """Tester le statut de l'API"""
    print("\n" + "="*80)
    print("TEST HEALTH CHECK")
    print("="*80)
    
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))

def test_get_cultures():
    """Obtenir la liste des cultures"""
    print("\n" + "="*80)
    print("TEST GET CULTURES")
    print("="*80)
    
    response = requests.get(f"{API_URL}/cultures")
    print(f"Status: {response.status_code}")
    cultures = response.json()
    print(f"\nNombre de cultures: {len(cultures)}")
    print("\nPremières 10 cultures:")
    for i, culture in enumerate(cultures[:10], 1):
        print(f"  {i}. {culture}")

def test_get_clusters():
    """Obtenir les typologies territoriales"""
    print("\n" + "="*80)
    print("TEST GET CLUSTERS")
    print("="*80)
    
    response = requests.get(f"{API_URL}/clusters")
    print(f"Status: {response.status_code}")
    clusters = response.json()
    
    for cluster in clusters:
        print(f"\nCluster {cluster['cluster_id']}:")
        print(f"  Départements: {', '.join(cluster['departements'])}")
        print(f"  pH moyen: {cluster['profil']['ph_moyen']:.2f}")
        print(f"  Fertilité: {cluster['profil']['fertilite_moyenne']:.2f}")

def test_predict_yield():
    """Tester prédiction de rendement"""
    print("\n" + "="*80)
    print("TEST PREDICT YIELD")
    print("="*80)
    
    # Définir champ test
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
    
    # Tester pour blé tendre
    data = {
        "champ": champ,
        "culture": "01 - Blé tendre d'hiver et épeautre"
    }
    
    response = requests.post(f"{API_URL}/predict/yield", json=data)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nCulture: {result['culture']}")
        print(f"Rendement prédit: {result['rendement_predit']:.2f} q/ha")
        print(f"  - Random Forest: {result['rendement_rf']:.2f} q/ha")
        print(f"  - Gradient Boosting: {result['rendement_gb']:.2f} q/ha")
        print(f"Intervalle confiance 95%: [{result['intervalle_confiance']['lower']:.2f}, {result['intervalle_confiance']['upper']:.2f}]")
    else:
        print(f"Erreur: {response.json()}")

def test_recommend():
    """Tester recommandation de culture"""
    print("\n" + "="*80)
    print("TEST RECOMMEND CULTURE")
    print("="*80)
    
    # Champ test en Gironde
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
    
    response = requests.post(f"{API_URL}/recommend", json=champ)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        
        print(f"\nDépartement: {result['champ']['dept_code']}")
        print(f"Cluster territorial: {result['cluster_territorial']}")
        
        print(f"\nCULTURE RECOMMANDEE: {result['culture_recommandee']['culture']}")
        print(f"  Rendement: {result['culture_recommandee']['rendement_predit']:.2f} q/ha")
        print(f"  Profit net: {result['culture_recommandee']['profit_net']:,.0f} euros")
        print(f"  Impact env.: {result['culture_recommandee']['impact_environnemental']:.2f}")
        print(f"  Score global: {result['culture_recommandee']['score_global']:.1f}/100")
        
        print(f"\nALTERNATIVES:")
        for i, alt in enumerate(result['alternatives'], 2):
            print(f"  {i}. {alt['culture']}")
            print(f"     Score: {alt['score_global']:.1f}/100, Rendement: {alt['rendement_predit']:.1f} q/ha")
        
        if result['recommandations_pratiques']:
            print(f"\nRECOMMANDATIONS PRATIQUES:")
            for rec in result['recommandations_pratiques']:
                print(f"  - {rec}")
    else:
        print(f"Erreur: {response.json()}")

def test_batch_predict():
    """Tester prédiction batch"""
    print("\n" + "="*80)
    print("TEST BATCH PREDICTION")
    print("="*80)
    
    # Plusieurs champs
    champs = [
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
        },
        {
            "dept_code": "024",
            "temp_mean": 15.34,
            "precip_sum": 61574.5,
            "gdd": 1950.5,
            "soil_phh2o": 6.5,
            "soil_clay": 24.8,
            "soil_soc": 15.3,
            "soil_nitrogen": 1.5,
            "soil_cec": 14.8,
            "soil_fertility_index": 0.75,
            "area_ha": 75,
            "year": 2024
        }
    ]
    
    response = requests.post(f"{API_URL}/predict/batch", json=champs)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        results = response.json()['results']
        print(f"\nNombre de prédictions: {len(results)}")
        
        for i, result in enumerate(results, 1):
            print(f"\nChamp {i} (Dept: {result['dept_code']}):")
            if result['success']:
                rec = result['recommendation']['culture_recommandee']
                print(f"  Culture: {rec['culture']}")
                print(f"  Rendement: {rec['rendement_predit']:.2f} q/ha")
            else:
                print(f"  Erreur: {result['error']}")
    else:
        print(f"Erreur: {response.json()}")

def test_stats():
    """Tester les statistiques"""
    print("\n" + "="*80)
    print("TEST STATISTICS")
    print("="*80)
    
    # Stats dataset
    response = requests.get(f"{API_URL}/stats/dataset")
    if response.status_code == 200:
        stats = response.json()
        print("\nDATASET:")
        print(f"  Total observations: {stats['total_observations']:,}")
        print(f"  Période: {stats['periode']['debut']}-{stats['periode']['fin']}")
        print(f"  Départements: {stats['departements']}")
        print(f"  Cultures: {stats['cultures']}")
        print(f"  Rendement moyen: {stats['rendement_moyen']:.2f} q/ha")
    
    # Stats modèles
    response = requests.get(f"{API_URL}/stats/models")
    if response.status_code == 200:
        models = response.json()
        print("\nMODELES:")
        for model in models:
            print(f"\n  {model['Model']}:")
            print(f"    R² Test: {model['R²_Test']:.4f}")
            print(f"    RMSE Test: {model['RMSE_Test']:.2f} q/ha")

def run_all_tests():
    """Exécuter tous les tests"""
    print("="*80)
    print("CLIENT API - AGRICULTURAL TERRITORY MANAGEMENT")
    print("="*80)
    
    try:
        # Test connexion
        requests.get(f"{API_URL}/")
        print("\nConnexion API OK")
        
        # Tous les tests
        test_health()
        test_get_cultures()
        test_get_clusters()
        test_predict_yield()
        test_recommend()
        test_batch_predict()
        test_stats()
        
        print("\n" + "="*80)
        print("TOUS LES TESTS TERMINES")
        print("="*80)
        
    except requests.exceptions.ConnectionError:
        print("\nERREUR: Impossible de se connecter à l'API")
        print(f"Vérifiez que l'API est lancée sur {API_URL}")
        print("\nPour démarrer l'API: python api_main.py")

if __name__ == "__main__":
    run_all_tests()
