# Route Prediction Model Script Documentation

This document provides instructions and details for using the `route_prediction_model.py` script.

## 1. Description

The `route_prediction_model.py` script trains a machine learning model to predict the top 3 most likely shipping routes for a given shipment. The script first attempts to load a pre-trained model. If a model is not found, it trains a new one using the `panjiva_processed.xlsx` dataset and saves it for future use.

Once the model is ready, the script prompts the user to enter shipment details, and then outputs the top 3 predicted routes with their corresponding probabilities.

## 2. Inputs

### Required File

The script requires the following file to be present in the same directory:

*   `panjiva_processed.xlsx`: This file should contain the processed Panjiva trade data.

### User-Provided Inputs

When you run the script, you will be prompted to enter the following information:

*   **Volume (TEU):** The volume of the shipment in Twenty-foot Equivalent Units.
*   **Gross Weight (Kg):** The gross weight of the shipment in kilograms.
*   **Shipment Value (MXN):** The value of the shipment in Mexican Pesos.
*   **Value of Goods (CIF USD):** The Cost, Insurance, and Freight (CIF) value of the goods in US Dollars.
*   **Shipment Quantity:** The quantity of goods in the shipment.
*   **Shipper Name:** The name of the shipper.
*   **Shipper Country:** The country of the shipper.
*   **Port of Lading:** The port where the goods were loaded.
*   **Customs Regime:** The customs regime under which the goods are being imported/exported.
*   **Description of Goods Shipped:** A description of the goods shipped.

## 3. Features

The model uses a combination of numerical and categorical features to make predictions:

### Numerical Features:
*   `volumeTEU`
*   `grossWeightKg`
*   `shpmtValueMXN`
*   `valueOfGoodsItemCIFUSD`
*   `shpmtQuantity`

### Categorical Features:
*   `shpName`
*   `shpCountry`
*   `portOfLading`
*   `customsRegime`
*   `goodsShipped`

## 4. Target Variable

The model is trained to predict the following target variable:

*   `conRoute`: The route taken by the consignment.

## 5. Output

The script will output the top 3 predicted routes and their probabilities.

### Example Output:

```
--- Top 3 Predicted Routes ---
Route: Park Avenue, Probability: 0.25
Route: Curtis Bridge Road, Probability: 0.17
Route: South 28th Street, Probability: 0.12
```

## 6. How to Run the Script

1.  Make sure you have the required file (`panjiva_processed.xlsx`) in the same directory as the script.
2.  Open your terminal or command prompt.
3.  Navigate to the directory where the script is located.
4.  Run the script using the following command:

    ```
    python route_prediction_model.py
    ```

5.  Enter the required information when prompted.