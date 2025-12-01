# train_pipeline.py
# This script orchestrates the entire model training pipeline.

import pandas as pd
import numpy as np

# Import the refactored functions from our scripts
from prepare_data import prepare_data
from route_prediction_model import train_route_prediction_model
from transport_method_model import train_transport_method_model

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
    
    # Train Route Prediction Model
    route_model = train_route_prediction_model(
        df=enriched_df.copy(),  # Use a copy to prevent side effects
        numerical_features=ROUTE_MODEL_FEATURES_NUMERICAL,
        categorical_features=ROUTE_MODEL_FEATURES_CATEGORICAL,
        target_column=ROUTE_MODEL_TARGET,
        model_filename=ROUTE_MODEL_FILENAME
    )
    if route_model is None:
        print("Route model training failed. Halting pipeline.")
        return
    print("Route prediction model trained successfully.")

    # Train Transport Method Model
    transport_model = train_transport_method_model(
        df=enriched_df.copy(), # Use a copy to prevent side effects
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
    
    # Select the features that were used for training the L1 models
    route_features = ROUTE_MODEL_FEATURES_NUMERICAL + ROUTE_MODEL_FEATURES_CATEGORICAL
    transport_features = TRANSPORT_MODEL_FEATURES_NUMERICAL + TRANSPORT_MODEL_FEATURES_CATEGORICAL
    
    # Ensure the dataframe for prediction has the same columns in the same order
    df_for_route_pred = enriched_df[route_features]
    df_for_transport_pred = enriched_df[transport_features]

    # Add predictions as new columns
    enriched_df['predicted_route'] = route_model.predict(df_for_route_pred)
    enriched_df['predicted_transport_method'] = transport_model.predict(df_for_transport_pred)
    
    print("Augmented dataset created with new columns: 'predicted_route', 'predicted_transport_method'")
    print(enriched_df[['predicted_route', 'predicted_transport_method']].head())
    
    augmented_dataset_path = 'augmented_trade_data.csv'
    enriched_df.to_csv(augmented_dataset_path, index=False)
    print(f"Augmented dataset saved to {augmented_dataset_path}")

    # --- Step 4: Train Level 2 Model (Trade Forecaster) ---
    print("\n[Step 4/4] Training Level 2 model (Trade Forecaster)...")
    # TODO: This step requires refactoring trade_forecaster.py into a function
    # that accepts the augmented_df and trains the final regression model.
    print("Placeholder for Level 2 model training.")
    
    print("\n--- Full Model Training Pipeline Complete ---")


if __name__ == '__main__':
    main()
