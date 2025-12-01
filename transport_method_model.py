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

def train_transport_method_model():
    """
    Loads the Panjiva dataset, preprocesses it, and trains a model
    to predict the transportMethod.
    """
    model_filename = 'transport_method_model.joblib'
    try:
        model_pipeline = joblib.load(model_filename)
        print("Loaded trained model from file.")
        return model_pipeline
    except FileNotFoundError:
        print("Trained model not found. Training a new model...")
        
    print("Loading and preprocessing data for transport method model...")
    
    try:
        df = pd.read_excel("panjiva_processed.xlsx")
    except FileNotFoundError:
        print("Error: panjiva_processed.xlsx not found.")
        print("Please ensure the processed Excel file is in the same directory.")
        return None

    # --- Basic Cleaning from EDA ---
    # Drop columns with 100% missing values found in EDA
    cols_to_drop_initial = [
        'conCity', 'standardTaxPayment1ValueMXN', 'exciseTaxValueMXN', 
        'standardTaxPayment2ValueMXN', 'valueAddedTaxRate', 'valueAddedTax1ValueMXN',
        'valueAddedTax2ValueMXN', 'naftaTaxRate', 'newCarTaxValueMXN', 
        'freightValueMXN', 'insuranceValueMXN', 'customsProcessingTax2ValueMXN',
        'exciseTaxRate'
    ]
    df.drop(columns=cols_to_drop_initial, inplace=True, errors='ignore')

    # Define target and features
    target = 'transportMethod'
    
    # Drop rows where target is missing
    df.dropna(subset=[target], inplace=True)

    numerical_features = [
        'volumeTEU', 'grossWeightKg', 'shpmtValueMXN', 
        'valueOfGoodsItemCIFUSD', 'shpmtQuantity'
    ]
    categorical_features = [
        'conCountry', 'shpCountry', 'portOfLading', 'customsRegime', 
        'shpmtUnit', 'goodsShipped'
    ]
    
    features = numerical_features + categorical_features
    X = df[features]
    y = df[target]

    print(f"Dataset shape: {X.shape}")
    print(f"Target class distribution before sampling:\n{y.value_counts()}")

    # Split data into training and testing sets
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

    # Create a preprocessor object using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    # --- Model Training Pipeline with Sampler ---
    # Note: The sampler is correctly placed to only act on the training data
    model_pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('sampler', RandomOverSampler(random_state=42)),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'))
    ])

    print("\nTraining the model...")
    model_pipeline.fit(X_train, y_train)

    # --- Evaluation ---
    print("\nEvaluating the model on the test set...")
    y_pred = model_pipeline.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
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
        'conCountry': 'Consignee Country',
        'shpCountry': 'Shipper Country',
        'portOfLading': 'Port of Lading',
        'customsRegime': 'Customs Regime',
        'shpmtUnit': 'Shipment Unit',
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

def predict_top_transport_methods(model, user_input):
    """Predicts the top 3 transport methods and their probabilities."""
    probabilities = model.predict_proba(user_input)
    top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
    
    top_3_methods = model.classes_[top_3_indices]
    top_3_probabilities = probabilities[0][top_3_indices]
    
    return top_3_methods, top_3_probabilities

if __name__ == '__main__':
    # To run this model, you might need to install the following libraries:
    # pip install pandas openpyxl scikit-learn imbalanced-learn joblib
    
    # Train or load the model
    model = train_transport_method_model()
    
    if model:
        # Get user input
        user_input = get_user_input()
        
        # Predict top 3 transport methods
        methods, probabilities = predict_top_transport_methods(model, user_input)
        
        # Display the results
        print("\n--- Top 3 Predicted Transport Methods ---")
        for method, prob in zip(methods, probabilities):
            print(f"Method: {method}, Probability: {prob:.2f}")