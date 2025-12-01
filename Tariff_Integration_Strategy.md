# Tariff Integration Strategy

This document outlines a comprehensive strategy for integrating the `tariff_database_2025.xlsx` into the existing trade forecasting and shipment prediction models. The current implementation consists of two distinct systems, and the integration approach for each is detailed below.

## System 1: Aggregate Trade Value Forecasting

**Files:** `trade_forecaster.py`, `Trade_Forecasting_Tariff_Mexico.ipynb`

This system forecasts the total trade value for a given country and HTS code. It already uses an older tariff file (`Cleaned_Final_Tariffs.csv`), so the primary task is to update the data source.

### Integration Steps

1.  **Update Data Loading:** Modify `trade_forecaster.py` to read the new Excel file. This requires changing the `pd.read_csv` function to `pd.read_excel`. You will also need to ensure the `openpyxl` library is installed (`pip install openpyxl`).

    ```python
    # Before
    df_tariffs = pd.read_csv('Cleaned_Final_Tariffs.csv')

    # After
    df_tariffs = pd.read_excel('tariff_database_2025.xlsx')
    ```

2.  **Column Mapping and Data Cleaning:** The new Excel file may have different column names or data formats. The existing code expects specific columns like `HSCode`, `MFN_Ad_Valorem_Rate`, `Special_Ad_Valorem_Rate`, `Effective_Date`, and `Expiration_Date`. You will need to adapt the script to use the new columns. The notebook `Trade_Forecasting_Tariff_Mexico.ipynb` contains the original data cleaning and merging logic, which will be an essential reference.

    For example, if the new Excel file has a column named `Tariff_Rate` instead of `MFN_Ad_Valorem_Rate`, you would need to rename it during the data loading process:

    ```python
    # Example of renaming columns to match the existing script's expectations
    df_tariffs.rename(columns={
        'Tariff_Rate': 'MFN_Ad_Valorem_Rate',
        'HS_Code': 'HSCode'
    }, inplace=True)
    ```

3.  **Verify Data Merging:** The script merges the trade data with the tariff data on the HTS code. It is crucial to ensure that the HTS code columns in both `df_trade` and the new `df_tariffs` have the same data type before merging.

## System 2: Shipment Property Prediction

**Files:** `route_prediction_model.py`, `transport_method_model.py`, `panjiva_processed.xlsx` (training data)

This system predicts the shipping route and transport method for individual shipments. It does not currently use tariff data, so integrating it would be a new feature to enhance the models' predictive power. The hypothesis is that higher tariffs might influence logistical decisions, such as choosing different routes or transport methods.

### Integration Steps

1.  **Feature Engineering:** The core idea is to add tariff rates as a new input feature to the models.

2.  **Load and Merge Tariff Data:** In both `route_prediction_model.py` and `transport_method_model.py`, load the `tariff_database_2025.xlsx` and merge it with the main training data (`panjiva_processed.xlsx`) based on the HTS code.

    ```python
    # In both model training scripts
    df_shipments = pd.read_excel('panjiva_processed.xlsx')
    df_tariffs = pd.read_excel('tariff_database_2025.xlsx')

    # Ensure HTS code columns are of the same type, then merge
    # This assumes the HTS code is available in df_shipments
    df_merged = pd.merge(df_shipments, df_tariffs, on='HTS_Code', how='left')

    # Fill any missing tariff values with a default (e.g., 0)
    df_merged['MFN_Ad_Valorem_Rate'].fillna(0, inplace=True)
    ```

3.  **Add Tariff as a Feature:** Add the relevant tariff rate column(s) to the list of `numerical_features` in both scripts.

    ```python
    # In route_prediction_model.py and transport_method_model.py
    numerical_features = [
        # ... existing numerical features ...
        'MFN_Ad_Valorem_Rate' # Add the new feature
    ]
    ```

4.  **Retrain Models:** With the new, enriched feature set, the models can be retrained. The existing training functions (`train_route_prediction_model` and `train_transport_method_model`) can be used as is, as they will automatically incorporate the new feature.

## Summary and Benefits

By implementing this two-pronged strategy, you can achieve the following:

1.  **More Accurate Aggregate Forecasts:** The `trade_forecaster` will use the most up-to-date tariff information from `tariff_database_2025.xlsx`, leading to more accurate and relevant trade value predictions.
2.  **Enhanced Shipment Predictions:** The `route_prediction_model` and `transport_method_model` will be able to leverage tariff data as a new predictive feature, potentially uncovering new patterns and improving the accuracy of route and transport method predictions.

This approach ensures that all parts of your forecasting system are using the latest tariff data in the most effective way.
