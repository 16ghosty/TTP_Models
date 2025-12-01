# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np

def train_trade_forecaster_model(df, numerical_features, categorical_features, target_column='valueOfGoodsItemCIFUSD', model_filename='trade_forecaster_model.joblib'):
    """
    Trains a regression model to predict the value of goods (CIF USD) based on 
    the augmented dataset.

    Args:
        df (pd.DataFrame): The augmented DataFrame with Level 1 predictions.
        numerical_features (list): List of numerical feature column names.
        categorical_features (list): List of categorical feature column names.
        target_column (str): The name of the target variable column.
        model_filename (str): The filename to save the trained model to.

    Returns:
        A trained scikit-learn pipeline model.
    """
    print("--- Training Level 2 Trade Forecaster Model ---")

    # --- Feature Engineering ---
    # Extract date features from the shipment date
    if 'shpmtDate' in df.columns:
        df['shpmtDate'] = pd.to_datetime(df['shpmtDate'])
        df['Year'] = df['shpmtDate'].dt.year
        df['Month'] = df['shpmtDate'].dt.month
        df['Day'] = df['shpmtDate'].dt.day
        # Add the new date features to the numerical features list
        numerical_features.extend(['Year', 'Month', 'Day'])
    else:
        print("Warning: 'shpmtDate' column not found. Skipping date feature engineering.")

    # Drop rows where target is missing
    df.dropna(subset=[target_column], inplace=True)

    features = numerical_features + categorical_features
    X = df[features]
    y = df[target_column]

    print(f"Dataset shape: {X.shape}")

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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

    # --- Model Training Pipeline ---
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LGBMRegressor(random_state=42))
    ])

    print("\nTraining the LightGBM regression model...")
    model_pipeline.fit(X_train, y_train)

    # --- Evaluation ---
    print("\nEvaluating the model on the test set...")
    y_pred = model_pipeline.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nRegression Model Evaluation:")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R²): {r2:.2f}")
    
    # Save the trained model
    joblib.dump(model_pipeline, model_filename)
    print(f"Trained model saved to {model_filename}")

    return model_pipeline


if __name__ == '__main__':
    # This block is for testing the refactored function independently.
    # .venv/bin/pip install lightgbm
    
    print("--- Starting Test Run for trade_forecaster.py ---")
    
    # 1. Load the augmented data created by train_pipeline.py
    try:
        augmented_df = pd.read_csv('augmented_trade_data.csv')
        print("Loaded augmented data successfully.")
    except FileNotFoundError:
        print("Error: augmented_trade_data.csv not found. Please run train_pipeline.py first.")
        augmented_df = None

    if augmented_df is not None:
        # 2. Define features for the model
        # This includes original features, tariff features, and the L1 model predictions
        numerical_features = [
            'volumeTEU', 
            'grossWeightKg', 
            'shpmtValueMXN', 
            'shpmtQuantity',
            'mfn_ad_val_rate'
        ]
        
        categorical_features = [
            'conCountry', 
            'shpCountry', 
            'portOfLading', 
            'customsRegime', 
            'shpmtUnit', 
            'goodsShipped',
            'predicted_route',           # <-- New L1 prediction feature
            'predicted_transport_method' # <-- New L1 prediction feature
        ]

        # 3. Train the model using the refactored function
        trained_model = train_trade_forecaster_model(
            df=augmented_df,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            target_column='valueOfGoodsItemCIFUSD'
        )

        if trained_model:
            print("\n--- Test Run Successful: Model training complete. ---")
        else:
            print("\n--- Test Run Failed: Model training did not complete successfully. ---")