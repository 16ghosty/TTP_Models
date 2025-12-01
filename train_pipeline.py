# train_pipeline.py
# This script orchestrates the entire model training pipeline.

import pandas as pd
import numpy as np

# Import the refactored functions from our scripts
from prepare_data import prepare_data
from route_prediction_model import train_route_prediction_model
from transport_method_model import train_transport_method_model
from trade_forecaster import train_trade_forecaster_model

# --- Configuration ---
# In a real-world scenario, this would be in a separate config file (e.g., config.yaml)

# Level 1 Model: Route Prediction
ROUTE_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'valueOfGoodsItemCIFUSD', 
    'shpmtQuantity', 'mfn_ad_val_rate'
]
ROUTE_MODEL_FEATURES_CATEGORICAL = [
    'shpName', 'shpCountry', 'portOfLading', 'customsRegime', 'goodsShipped'
]
ROUTE_MODEL_TARGET = 'conRoute'
ROUTE_MODEL_FILENAME = 'route_prediction_model.joblib'

# Level 1 Model: Transport Method Prediction
TRANSPORT_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'valueOfGoodsItemCIFUSD', 
    'shpmtQuantity', 'mfn_ad_val_rate'
]
TRANSPORT_MODEL_FEATURES_CATEGORICAL = [
    'conCountry', 'shpCountry', 'portOfLading', 'customsRegime', 'shpmtUnit', 'goodsShipped'
]
TRANSPORT_MODEL_TARGET = 'transportMethod'
TRANSPORT_MODEL_FILENAME = 'transport_method_model.joblib'

# Level 2 Model: Trade Forecaster (Regression)
FORECASTER_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'shpmtQuantity', 'mfn_ad_val_rate'
]
FORECASTER_MODEL_FEATURES_CATEGORICAL = [
    'conCountry', 'shpCountry', 'portOfLading', 'customsRegime', 'shpmtUnit', 'goodsShipped',
    'predicted_route', 'predicted_transport_method'
]
FORECASTER_MODEL_TARGET = 'valueOfGoodsItemCIFUSD'
FORECASTER_MODEL_FILENAME = 'trade_forecaster_model.joblib'


def main():
    """Main function to run the entire training pipeline."""
    print("--- Starting Full Model Training Pipeline ---")

    # --- Step 1: Data Preparation ---
    print("\n[Step 1/4] Preparing and enriching data...")
    enriched_df = prepare_data()
    if enriched_df is None:
        print("Data preparation failed. Halting pipeline.")
        return
    print("Data preparation complete.")

    # --- Step 2: Train Level 1 Models ---
    print("\n[Step 2/4] Training Level 1 models (Route and Transport)...")
    
    route_model = train_route_prediction_model(
        df=enriched_df.copy(),
        numerical_features=ROUTE_MODEL_FEATURES_NUMERICAL,
        categorical_features=ROUTE_MODEL_FEATURES_CATEGORICAL,
        target_column=ROUTE_MODEL_TARGET,
        model_filename=ROUTE_MODEL_FILENAME
    )
    if route_model is None:
        print("Route model training failed. Halting pipeline.")
        return
    print("Route prediction model trained successfully.")

    transport_model = train_transport_method_model(
        df=enriched_df.copy(),
        numerical_features=TRANSPORT_MODEL_FEATURES_NUMERICAL,
        categorical_features=TRANSPORT_MODEL_FEATURES_CATEGORICAL,
        target_column=TRANSPORT_MODEL_TARGET,
        model_filename=TRANSPORT_MODEL_FILENAME
    )
    if transport_model is None:
        print("Transport method model training failed. Halting pipeline.")
        return
    print("Transport method model trained successfully.")
    
    print("Level 1 models trained.")

    # --- Step 3: Create Augmented Dataset ---
    print("\n[Step 3/4] Creating augmented dataset with Level 1 predictions...")
    
    # It's important to use the original feature lists for prediction
    route_features_for_pred = ROUTE_MODEL_FEATURES_NUMERICAL + ROUTE_MODEL_FEATURES_CATEGORICAL
    transport_features_for_pred = TRANSPORT_MODEL_FEATURES_NUMERICAL + TRANSPORT_MODEL_FEATURES_CATEGORICAL
    
    df_for_route_pred = enriched_df[route_features_for_pred]
    df_for_transport_pred = enriched_df[transport_features_for_pred]

    enriched_df['predicted_route'] = route_model.predict(df_for_route_pred)
    enriched_df['predicted_transport_method'] = transport_model.predict(df_for_transport_pred)
    
    print("Augmented dataset created with new columns: 'predicted_route', 'predicted_transport_method'")
    
    # --- Step 4: Train Level 2 Model (Trade Forecaster) ---
    print("\n[Step 4/4] Training Level 2 model (Trade Forecaster)...")
    
    forecaster_model = train_trade_forecaster_model(
        df=enriched_df.copy(),
        numerical_features=FORECASTER_MODEL_FEATURES_NUMERICAL,
        categorical_features=FORECASTER_MODEL_FEATURES_CATEGORICAL,
        target_column=FORECASTER_MODEL_TARGET,
        model_filename=FORECASTER_MODEL_FILENAME
    )
    if forecaster_model is None:
        print("Trade forecaster model training failed. Halting pipeline.")
        return
    print("Trade forecaster model trained successfully.")

    print("\n--- Full Model Training Pipeline Complete ---")
    print("All models have been trained and saved to .joblib files.")


if __name__ == '__main__':
    main()