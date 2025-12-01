
# Transport Method Prediction Model Script Documentation

This document provides instructions and details for using the `transport_method_model.py` script.

## 1. Description

The `transport_method_model.py` script trains a machine learning model to predict the top 3 most likely transport methods for a given shipment. The script first attempts to load a pre-trained model. If a model is not found, it trains a new one using the `panjiva_processed.xlsx` dataset and saves it for future use.

Once the model is ready, the script prompts the user to enter shipment details, and then outputs the top 3 predicted transport methods with their corresponding probabilities.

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
*   **Consignee Country:** The country of the consignee.
*   **Shipper Country:** The country of the shipper.
*   **Port of Lading:** The port where the goods were loaded.
*   **Customs Regime:** The customs regime under which the goods are being imported/exported.
*   **Shipment Unit:** The unit of measurement for the shipment quantity.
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
*   `conCountry`
*   `shpCountry`
*   `portOfLading`
*   `customsRegime`
*   `shpmtUnit`
*   `goodsShipped`

## 4. Target Variable

The model is trained to predict the following target variable:

*   `transportMethod`: The method used for transporting the goods (e.g., Maritime, Air, Rail).

## 5. Output

The script will output the top 3 predicted transport methods and their probabilities.

### Example Output:

```
--- Top 3 Predicted Transport Methods ---
Method: Unknown, Probability: 0.35
Method: Truck, Probability: 0.30
Method: Maritime, Probability: 0.26
```

## 6. How to Run the Script

1.  Make sure you have the required file (`panjiva_processed.xlsx`) in the same directory as the script.
2.  Open your terminal or command prompt.
3.  Navigate to the directory where the script is located.
4.  Run the script using the following command:

    ```
    python transport_method_model.py
    ```

5.  Enter the required information when prompted.
