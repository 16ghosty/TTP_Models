# Import necessary libraries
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

# Import the data preparation function from our new script
from prepare_data import prepare_data

def train_transport_method_model(df, numerical_features, categorical_features, target_column='transportMethod', model_filename='transport_method_model.joblib'):
    """
    Preprocesses the input DataFrame and trains a model to predict the transportMethod.

    Args:
        df (pd.DataFrame): The input DataFrame containing the combined shipment and tariff data.
        numerical_features (list): List of numerical feature column names.
        categorical_features (list): List of categorical feature column names.
        target_column (str): The name of the target variable column.
        model_filename (str): The filename to save the trained model to.

    Returns:
        A trained scikit-learn pipeline model.
    """
    print("--- Training Transport Method Model ---")

    # --- Basic Cleaning from EDA ---
    cols_to_drop_initial = [
        'conCity', 'standardTaxPayment1ValueMXN', 'exciseTaxValueMXN', 
        'standardTaxPayment2ValueMXN', 'valueAddedTaxRate', 'valueAddedTax1ValueMXN',
        'valueAddedTax2ValueMXN', 'naftaTaxRate', 'newCarTaxValueMXN', 
        'freightValueMXN', 'insuranceValueMXN', 'customsProcessingTax2ValueMXN',
        'exciseTaxRate'
    ]
    df.drop(columns=cols_to_drop_initial, inplace=True, errors='ignore')

    # Define target and features
    df.dropna(subset=[target_column], inplace=True)

    features = numerical_features + categorical_features
    X = df[features]
    y = df[target_column]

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
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Save the trained model
    joblib.dump(model_pipeline, model_filename)
    print(f"Trained model saved to {model_filename}")

    return model_pipeline

if __name__ == '__main__':
    # This block is for testing the refactored function independently.
    # To run this, you might need to install the following libraries:
    # .venv/bin/pip install pandas openpyxl scikit-learn imbalanced-learn joblib

    print("--- Starting Test Run for transport_method_model.py ---")
    
    # 1. Load data using the prepare_data script
    enriched_df = prepare_data()

    if enriched_df is not None:
        # 2. Define features for the model
        # Including a new tariff feature
        numerical_features = [
            'volumeTEU', 
            'grossWeightKg',
            'shpmtValueMXN',
            'valueOfGoodsItemCIFUSD',
            'shpmtQuantity',
            'mfn_ad_val_rate'  # <-- New tariff feature added
        ]
        
        categorical_features = [
            'conCountry',
            'shpCountry',
            'portOfLading',
            'customsRegime',
            'shpmtUnit',
            'goodsShipped'
        ]

        # 3. Train the model using the refactored function
        trained_model = train_transport_method_model(
            df=enriched_df,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            target_column='transportMethod'
        )

        if trained_model:
            print("\n--- Test Run Successful: Model training complete. ---")
        else:
            print("\n--- Test Run Failed: Model training did not complete successfully. ---")
    else:
        print("\n--- Test Run Failed: Data preparation failed. ---")
