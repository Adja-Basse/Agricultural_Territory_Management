import pandas as pd
import numpy as np
import pickle
import os

model_path = "/Users/postgres/Desktop/Agricultural_Territory_Management /"
with open(os.path.join(model_path, 'random_forest_model.pkl'), 'rb') as f:
    rf = pickle.load(f)
with open(os.path.join(model_path, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)
with open(os.path.join(model_path, 'label_encoder.pkl'), 'rb') as f:
    encoder = pickle.load(f)

cultures = ['01 - Blé tendre d\'hiver et épeautre', '15 - Maïs grain non irrigué']
feature_names = [
    'temp_mean', 'precip_sum', 'gdd', 'soil_phh2o', 'soil_clay', 'soil_soc',
    'soil_nitrogen', 'soil_cec', 'soil_fertility_index', 'area_ha', 'year', 'crop_encoded'
]

def test_inputs(temp, rain):
    print(f"\n--- Testing Temp={temp}, Rain={rain} ---")
    for culture in cultures:
        crop_enc = encoder.transform([culture])[0]
        # Test avec noms (DataFrame)
        df = pd.DataFrame([{
            'temp_mean': temp, 'precip_sum': rain, 'gdd': 1800, 'soil_phh2o': 6.5,
            'soil_clay': 20, 'soil_soc': 15, 'soil_nitrogen': 1.5, 'soil_cec': 15,
            'soil_fertility_index': 0.75, 'area_ha': 10, 'year': 2025, 'crop_encoded': crop_enc
        }])
        X_scaled_df = scaler.transform(df)
        pred_df = rf.predict(X_scaled_df)[0]
        
        # Test sans noms (Numpy)
        X_np = np.array([[temp, rain, 1800, 6.5, 20, 15, 1.5, 15, 0.75, 10, 2025, crop_enc]])
        X_scaled_np = scaler.transform(X_np)
        pred_np = rf.predict(X_scaled_np)[0]
        
        print(f"{culture}:")
        print(f"  DF (With Names): {pred_df:.2f}")
        print(f"  NP (No Names):   {pred_np:.2f}")

test_inputs(15.5, 800)
test_inputs(25.0, 200) # Sécheresse/Canicule
