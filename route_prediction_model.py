import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np

def train_route_prediction_model(min_class_frequency=5):
    """
    Loads the Panjiva dataset, preprocesses it, and trains a model
    to predict the conRoute.
    """
    model_filename = 'route_prediction_model.joblib'
    try:
        model_pipeline = joblib.load(model_filename)
        print("Loaded trained model from file.")
        return model_pipeline
    except FileNotFoundError:
        print("Trained model not found. Training a new model...")

    print("Loading and preprocessing data for route prediction model...")
    
    try:
        df = pd.read_excel("panjiva_processed.xlsx")
    except FileNotFoundError:
        print("Error: panjiva_processed.xlsx not found.")
        print("Please ensure the processed Excel file is in the same directory.")
        return None

    # --- Basic Cleaning from EDA ---
    cols_to_drop_initial = [
        'conCity', 'standardTaxPayment1ValueMXN', 'exciseTaxValueMXN', 
        'standardTaxPayment2ValueMXN', 'valueAddedTaxRate', 'valueAddedTax1ValueMXN',
        'valueAddedTax2ValueMXN', 'naftaTaxRate', 'newCarTaxValueMXN', 
        'freightValueMXN', 'insuranceValueMXN', 'customsProcessingTax2ValueMXN',
        'exciseTaxRate'
    ]
    df.drop(columns=cols_to_drop_initial, inplace=True, errors='ignore')

    # --- Feature and Target Specific Cleaning ---
    target = 'conRoute'

    # Define leaky features to remove
    leaky_features = ['conFullAddress', 'conOriginalFormat', 'conName', 'conRegistrationNumber']
    df.drop(columns=leaky_features, inplace=True, errors='ignore')

    # Drop rows where target is missing (a large portion of the data)
    df.dropna(subset=[target], inplace=True)

    # --- High Cardinality and Imbalance Handling ---
    # Keep only classes (routes) that appear at least a few times
    class_counts = df[target].value_counts()
    routes_to_keep = class_counts[class_counts >= min_class_frequency].index
    
    if len(routes_to_keep) < 2:
        print(f"Error: Not enough classes with minimum frequency {min_class_frequency} to train a model.")
        print("Try lowering the min_class_frequency.")
        return None
        
    df_filtered = df[df[target].isin(routes_to_keep)]
    
    numerical_features = [
        'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 
        'valueOfGoodsItemCIFUSD', 'shpmtQuantity'
    ]
    categorical_features = [
        'shpName', 'shpCountry', 'portOfLading', 'customsRegime', 'goodsShipped'
    ]
    
    features = numerical_features + categorical_features
    X = df_filtered[features]
    y = df_filtered[target]

    print(f"Dataset shape after filtering: {X.shape}")
    print(f"Number of unique routes to predict: {len(routes_to_keep)}")
    print(f"Target class distribution before sampling (top 10):\n{y.value_counts().head(10)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- Create Preprocessing Pipelines ---
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    # --- Model Training Pipeline with Sampler ---
    model_pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('sampler', RandomOverSampler(random_state=42)),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'))
    ])

    print("\nTraining the route prediction model...")
    model_pipeline.fit(X_train, y_train)

    # --- Evaluation ---
    print("\nEvaluating the model on the test set...")
    y_pred = model_pipeline.predict(X_test)

    print("\nClassification Report:")
    # Set zero_division=0 to handle cases where a class in the test set has no predictions
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Save the trained model
    joblib.dump(model_pipeline, model_filename)
    print(f"Trained model saved to {model_filename}")

    return model_pipeline

def get_user_input():
    """Gets user input for the features required for prediction."""
    print("\nPlease enter the following details for prediction:")
    
    numerical_features = {
        'volumeTEU': 'Volume (TEU)',
        'grossWeightKg': 'Gross Weight (Kg)',
        'shpmtValueMXN': 'Shipment Value (MXN)',
        'valueOfGoodsItemCIFUSD': 'Value of Goods (CIF USD)',
        'shpmtQuantity': 'Shipment Quantity'
    }
    
    categorical_features = {
        'shpName': 'Shipper Name',
        'shpCountry': 'Shipper Country',
        'portOfLading': 'Port of Lading',
        'customsRegime': 'Customs Regime',
        'goodsShipped': 'Description of Goods Shipped'
    }
    
    input_data = {}
    for feature, description in numerical_features.items():
        while True:
            try:
                value = float(input(f"Enter {description}: "))
                input_data[feature] = value
                break
            except ValueError:
                print("Invalid input. Please enter a number.")

    for feature, description in categorical_features.items():
        input_data[feature] = input(f"Enter {description}: ")
        
    return pd.DataFrame([input_data])

def predict_top_routes(model, user_input):
    """Predicts the top 3 routes and their probabilities."""
    probabilities = model.predict_proba(user_input)
    top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
    
    top_3_routes = model.classes_[top_3_indices]
    top_3_probabilities = probabilities[0][top_3_indices]
    
    return top_3_routes, top_3_probabilities

if __name__ == '__main__':
    # To run this model, you might need to install the following libraries:
    # pip install pandas openpyxl scikit-learn imbalanced-learn joblib
    
    # Train or load the model
    model = train_route_prediction_model(min_class_frequency=5)
    
    if model:
        # Get user input
        user_input = get_user_input()
        
        # Predict top 3 routes
        routes, probabilities = predict_top_routes(model, user_input)
        
        # Display the results
        print("\n--- Top 3 Predicted Routes ---")
        for route, prob in zip(routes, probabilities):
            print(f"Route: {route}, Probability: {prob:.2f}")