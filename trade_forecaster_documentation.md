
# Trade Forecaster Script Documentation

This document provides instructions and details for using the `trade_forecaster.py` script.

## 1. Inputs Required

To run the script, you need to provide the following inputs when prompted:

*   **Country Name:** The name of the country for which you want to forecast trade value (e.g., Mexico).
*   **HTS Code:** The Harmonized Tariff Schedule code for the product you want to forecast (e.g., 84072900).

### Required Files

The script requires the following files to be present in the same directory:

*   `Cleaned_Final_Tariffs.csv`: This file should contain the cleaned tariff data.
*   `Trade_data_union.csv`: This file should contain the trade data.

## 2. Features

The machine learning model uses the following features to predict the trade value:

*   `Year`: The year of the trade data.
*   `HTS Number`: The HTS code of the product.
*   `MFN_Ad_Valorem_Rate`: The Most-Favored-Nation ad valorem rate.
*   `Special_Ad_Valorem_Rate`: The special ad valorem rate.
*   `Month`: The month of the trade data.
*   `Day`: The day of the trade data.
*   `Has_Active_Tariff`: A binary indicator of whether the tariff is active.
*   `Customs_Value_x_MFN_Rate`: An interaction term between the customs value and the MFN ad valorem rate.
*   `Customs_Value_x_Special_Rate`: An interaction term between the customs value and the special ad valorem rate.

## 3. Target Variable

The model is trained to predict the following target variable:

*   `Customs Value`: The value of the traded goods.

## 4. Output

The script will output a 5-year forecast of the trade value for the specified country and HTS code. The output will be displayed in the console, with each year's forecast presented in a clear format.

### Example Output:

```
Forecast for HTS code 84072900 in Mexico:
  Year 2025: $12,345,678.90
  Year 2026: $13,456,789.01
  Year 2027: $14,567,890.12
  Year 2028: $15,678,901.23
  Year 2029: $16,789,012.34
```
