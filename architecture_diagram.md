```mermaid
graph TD
    subgraph "Training Phase"
        A[panjiva_processed.xlsx] --> B(Route Prediction Model Training);
        A --> C(Transport Method Model Training);
        B --> D[route_prediction_model.joblib];
        C --> E[transport_method_model.joblib];
        
        A -- "Predictions added as features" --> F((Augmented Dataset));
        B -- "Generate predictions" --> F;
        C -- "Generate predictions" --> F;

        F --> G(Trade Forecaster Model Training);
        G --> H[trade_forecaster_model.joblib];
    end

    subgraph "Prediction (Inference) Phase"
        I{User Input} --> D;
        I --> E;
        
        D -- "Predicts route" --> J(Predicted Route);
        E -- "Predicts transport method" --> K(Predicted Transport Method);
        
        I --> L((Combined Feature Set));
        J --> L;
        K --> L;

        L --> H;
        H -- "Makes final forecast" --> M{Predicted customsValueUSD};
    end

    %% Styles with improved contrast
    style A fill:#FFC0CB,stroke:#B0405A,stroke-width:2px,color:#000
    style F fill:#FFC0CB,stroke:#B0405A,stroke-width:2px,color:#000
    style I fill:#ADD8E6,stroke:#4682B4,stroke-width:2px,color:#000
    style M fill:#90EE90,stroke:#2E8B57,stroke-width:2px,color:#000
```
