# predict.py
# This script uses the trained models to make a prediction on a single input.

import pandas as pd
import numpy as np
import joblib

# --- Configuration ---
# This should match the configuration in the training pipeline
ROUTE_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'valueOfGoodsItemCIFUSD', 
    'shpmtQuantity', 'mfn_ad_val_rate'
]
ROUTE_MODEL_FEATURES_CATEGORICAL = [
    'shpName', 'shpCountry', 'portOfLading', 'customsRegime', 'goodsShipped'
]

TRANSPORT_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'valueOfGoodsItemCIFUSD', 
    'shpmtQuantity', 'mfn_ad_val_rate'
]
TRANSPORT_MODEL_FEATURES_CATEGORICAL = [
    'conCountry', 'shpCountry', 'portOfLading', 'customsRegime', 'shpmtUnit', 'goodsShipped'
]

FORECASTER_MODEL_FEATURES_NUMERICAL = [
    'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 'shpmtQuantity', 'mfn_ad_val_rate',
    'Year', 'Month', 'Day' # Added date features
]
FORECASTER_MODEL_FEATURES_CATEGORICAL = [
    'conCountry', 'shpCountry', 'portOfLading', 'customsRegime', 'shpmtUnit', 'goodsShipped',
    'predicted_route', 'predicted_transport_method'
]

# --- Load Models ---
try:
    print("Loading trained models...")
    route_model = joblib.load('route_prediction_model.joblib')
    transport_model = joblib.load('transport_method_model.joblib')
    forecaster_model = joblib.load('trade_forecaster_model.joblib')
    print("Models loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading model: {e}. Please run train_pipeline.py first.")
    exit()


def get_user_input():
    """Gets user input for the features required for prediction."""
    print("\nPlease enter the shipment details for prediction:")
    
    input_data = {}
    
    # Using a subset of features for user-friendliness
    # In a real app, this would be a form with dropdowns etc.
    print("\n--- Shipment & Product Details ---")
    input_data['hsCode'] = input("Enter the 6-digit HS Code: ")
    input_data['shpmtDate'] = input("Enter shipment date (YYYY-MM-DD): ")
    input_data['grossWeightKg'] = float(input("Enter Gross Weight (Kg): "))
    input_data['shpmtQuantity'] = float(input("Enter Shipment Quantity: "))
    input_data['shpmtValueMXN'] = float(input("Enter Shipment Value (MXN): "))

    print("\n--- Location & Party Details ---")
    input_data['conCountry'] = input("Enter Consignee Country: ")
    input_data['shpCountry'] = input("Enter Shipper Country: ")
    input_data['portOfLading'] = input("Enter Port of Lading: ")

    # Add other required features with default/example values for simplicity
    # These would be filled from a real data source in a production application
    input_data['volumeTEU'] = 0 
    input_data['valueOfGoodsItemCIFUSD'] = 0 # This is what we are predicting, so it's not a direct input
    input_data['shpName'] = 'DEFAULT_SHIPPER'
    input_data['customsRegime'] = 'Final Import / Export'
    input_data['goodsShipped'] = 'DEFAULT_GOODS'
    input_data['shpmtUnit'] = 'DEFAULT_UNIT'
        
    return pd.DataFrame([input_data])

def prepare_input_data(user_input_df):
    """
    Prepares the user input data by looking up tariff information and
    performing feature engineering.
    """
    print("\n--- Preparing input data for prediction ---")
    
    # --- 1. Tariff Lookup ---
    try:
        df_tariffs = pd.read_excel('tariff_database_2025.xlsx')
    except FileNotFoundError:
        print("Error: tariff_database_2025.xlsx not found.")
        return None

    # Create 6-digit HS code for joining
    user_input_df['hscode_6_digit'] = user_input_df['hsCode'].astype(str).str[:6]
    df_tariffs['hscode_6_digit'] = df_tariffs['hts8'].astype(str).str[:6]

    # Perform a left merge to get the first matching tariff info
    # We drop duplicates to ensure one prediction per input
    input_with_tariff = pd.merge(
        user_input_df, 
        df_tariffs.drop_duplicates(subset=['hscode_6_digit']),
        on='hscode_6_digit', 
        how='left'
    )
    
    # Fill any missing tariff values with 0
    input_with_tariff['mfn_ad_val_rate'].fillna(0, inplace=True)
    print("Tariff lookup complete.")
    
    # --- 2. Feature Engineering ---
    input_with_tariff['shpmtDate'] = pd.to_datetime(input_with_tariff['shpmtDate'])
    input_with_tariff['Year'] = input_with_tariff['shpmtDate'].dt.year
    input_with_tariff['Month'] = input_with_tariff['shpmtDate'].dt.month
    input_with_tariff['Day'] = input_with_tariff['shpmtDate'].dt.day
    print("Date feature engineering complete.")

    return input_with_tariff


def main():
    """Main function to get user input and run the full prediction pipeline."""
    
    # 1. Get input from the user
    user_input_df = get_user_input()

    # 2. Prepare the input data (tariff lookup, feature engineering)
    prediction_df = prepare_input_data(user_input_df)
    
    if prediction_df is None:
        print("Prediction cannot proceed due to data preparation errors.")
        return

    # 3. Prediction Pipeline
    print("\n--- Running Prediction Pipeline ---")

    # Step 3a: Predict with Level 1 Models
    route_features = ROUTE_MODEL_FEATURES_NUMERICAL + ROUTE_MODEL_FEATURES_CATEGORICAL
    transport_features = TRANSPORT_MODEL_FEATURES_NUMERICAL + TRANSPORT_MODEL_FEATURES_CATEGORICAL

    # Ensure columns exist and are in the correct order
    df_for_route_pred = prediction_df[route_features]
    df_for_transport_pred = prediction_df[transport_features]

    predicted_route = route_model.predict(df_for_route_pred)[0]
    predicted_transport = transport_model.predict(df_for_transport_pred)[0]

    print(f"\n[L1 Prediction] Predicted Route: {predicted_route}")
    print(f"[L1 Prediction] Predicted Transport Method: {predicted_transport}")

    # Step 3b: Augment the input with L1 predictions
    prediction_df['predicted_route'] = predicted_route
    prediction_df['predicted_transport_method'] = predicted_transport
    
    # Step 3c: Predict with Level 2 Model
    forecaster_features = FORECASTER_MODEL_FEATURES_NUMERICAL + FORECASTER_MODEL_FEATURES_CATEGORICAL
    df_for_forecaster_pred = prediction_df[forecaster_features]
    
    predicted_value = forecaster_model.predict(df_for_forecaster_pred)[0]

    print("\n--- Final Prediction ---")
    print(f"[L2 Prediction] Predicted Shipment Value (CIF USD): ${predicted_value:,.2f}")
    print("------------------------")


if __name__ == '__main__':
    main()
