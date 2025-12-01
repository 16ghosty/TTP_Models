# Revised Tariff Integration Strategy

This document provides a revised strategy for integrating the `tariff_database_2025.xlsx` into the trade prediction pipeline. This strategy is based on the architecture revealed in `architecture_diagram.md`, which shows a sequential pipeline where the Route and Transport models' outputs are used as inputs for the final Trade Forecaster model.

## Corrected Architectural Understanding

The models form a dependency chain:
1.  **Level 1 Models:** The `Route Prediction Model` and `Transport Method Model` are trained on the initial dataset.
2.  **Level 2 Model:** The `Trade Forecaster Model` is trained on an "augmented dataset" that includes the original data *plus* the predictions from the Level 1 models.

This means the most effective way to integrate tariff data is to introduce it at the very beginning of the pipeline, so its benefits can propagate through all subsequent models.

## Updated Architecture with Tariff Integration

The following diagram illustrates how the `tariff_database_2025.xlsx` will be integrated into the training phase.

```mermaid
graph TD
    subgraph "Data Preparation"
        A[panjiva_processed.xlsx] --> M1;
        T[tariff_database_2025.xlsx] --> M1;
        M1(Merge Data) --> P((Enriched Dataset));
    end

    subgraph "Training Phase"
        P --> B(Route Prediction Model Training);
        P --> C(Transport Method Model Training);
        B --> D[route_prediction_model.joblib];
        C --> E[transport_method_model.joblib];
        
        P -- "Predictions added as features" --> F((Augmented Dataset));
        B -- "Generate predictions" --> F;
        C -- "Generate predictions" --> F;

        F --> G(Trade Forecaster Model Training);
        G --> H[trade_forecaster_model.joblib];
    end

    subgraph "Prediction (Inference) Phase"
        I{User Input} --> T_lookup(Tariff Lookup);
        T --> T_lookup;
        T_lookup -- "Tariff data" --> L;

        I --> D;
        I --> E;
        
        D -- "Predicts route" --> J(Predicted Route);
        E -- "Predicts transport method" --> K(Predicted Transport Method);
        
        I --> L((Combined Feature Set));
        J --> L;
        K --> L;

        L --> H;
        H -- "Makes final forecast" --> M{Predicted customsValueUSD};
    end

    %% Styles
    style A fill:#FFC0CB,stroke:#B0405A,stroke-width:2px,color:#000
    style T fill:#FFC0CB,stroke:#B0405A,stroke-width:2px,color:#000
    style F fill:#FFC0CB,stroke:#B0405A,stroke-width:2px,color:#000
    style P fill:#D3D3D3,stroke:#696969,stroke-width:2px,color:#000
    style I fill:#ADD8E6,stroke:#4682B4,stroke-width:2px,color:#000
    style M fill:#90EE90,stroke:#2E8B57,stroke-width:2px,color:#000
```

## Step-by-Step Integration Plan

### Part 1: Training Phase

1.  **Create an Enriched Dataset:**
    *   Load both `panjiva_processed.xlsx` and `tariff_database_2025.xlsx` using pandas.
    *   Merge them into a single DataFrame based on the HTS code. This new "Enriched Dataset" will contain all the original shipment features plus the new tariff-related features (e.g., `MFN_Ad_Valorem_Rate`).
    *   Handle any missing tariff values, for example, by filling them with 0 or the mean.

2.  **Retrain Level 1 Models:**
    *   Modify `route_prediction_model.py` and `transport_method_model.py`.
    *   Update the feature list in each script to include the new tariff feature(s) (e.g., add `'MFN_Ad_Valorem_Rate'` to `numerical_features`).
    *   Train the models using the "Enriched Dataset". This will create updated `.joblib` files that understand the tariff features.

3.  **Create the Augmented Dataset:**
    *   Use the newly retrained Level 1 models to generate route and transport method predictions for the entire "Enriched Dataset".
    *   Add these predictions as new columns to the "Enriched Dataset" to create the final "Augmented Dataset".

4.  **Retrain Level 2 Model:**
    *   Modify `trade_forecaster.py`.
    *   Update its training process to use the "Augmented Dataset".
    *   Ensure the feature list for the `Trade Forecaster Model` includes the new tariff features and the predictions from the Level 1 models.
    *   Train the model and save the final `trade_forecaster_model.joblib`.

### Part 2: Prediction (Inference) Phase

The prediction process must also be updated to reflect the new features.

1.  **Gather User Input:** Collect the standard input features from the user (e.g., country, HTS code, etc.).

2.  **Perform Tariff Lookup:**
    *   Based on the user's input HTS code, look up the corresponding tariff data from `tariff_database_2025.xlsx`.

3.  **Create Combined Feature Set:**
    *   Combine the user input with the retrieved tariff data.
    *   Feed this combined set to the retrained `route_prediction_model.joblib` and `transport_method_model.joblib` to get the predicted route and transport method.
    *   Assemble the final feature set for the trade forecaster, which includes:
        *   User Input
        *   Tariff Data
        *   Predicted Route
        *   Predicted Transport Method

4.  **Make Final Forecast:**
    *   Feed the final, combined feature set into the retrained `trade_forecaster_model.joblib` to get the final predicted customs value.

This revised strategy ensures that the valuable information in the tariff database is leveraged at every stage of the prediction pipeline, leading to a more accurate and robust forecasting system.
