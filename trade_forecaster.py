
import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
import numpy as np

def forecast_trade_value(country, hts_code):
    """
    Forecasts trade value for a given country and HTS code.

    Args:
        country (str): The country to forecast for.
        hts_code (str): The HTS code to forecast for.
    """
    try:
        # Load the datasets
        df_tariffs = pd.read_csv('Cleaned_Final_Tariffs.csv')
        df_trade = pd.read_csv('Trade_data_union.csv')

        # Clean and preprocess data
        df_tariffs['MFN_Ad_Valorem_Rate'] = df_tariffs['MFN_Ad_Valorem_Rate'].fillna(0)
        df_tariffs['MFN_Text_Rate'] = df_tariffs['MFN_Text_Rate'].fillna('Not Applicable')
        df_tariffs['Special_Rate_Description'] = df_tariffs['Special_Rate_Description'].fillna('Not Applicable')
        df_tariffs['Effective_Date'] = pd.to_datetime(df_tariffs['Effective_Date'])
        df_tariffs['Expiration_Date'] = pd.to_datetime(df_tariffs['Expiration_Date'])
        df_tariffs['HSCode'] = df_tariffs['HSCode'].astype('int64')

        percentile_99 = df_trade['Customs Value'].quantile(0.99)
        df_trade_cleaned = df_trade[df_trade['Customs Value'] <= percentile_99].copy()

        # Filter data for the given country and HTS code
        df_tariffs_filtered = df_tariffs[df_tariffs['Trade_Agreement'] == country.upper()].copy()
        df_trade_filtered = df_trade_cleaned[(df_trade_cleaned['Country'] == country) & (df_trade_cleaned['HTS Number'] == int(hts_code))].copy()

        if df_trade_filtered.empty:
            print(f"No trade data found for country '{country}' and HTS code '{hts_code}'.")
            return

        # Merge the datasets
        df_merged = pd.merge(df_trade_filtered, df_tariffs_filtered, how='left', left_on='HTS Number', right_on='HSCode')

        # Feature Engineering
        df_merged['Date'] = pd.to_datetime(df_merged['Year'].astype(str))
        df_merged['Month'] = df_merged['Date'].dt.month
        df_merged['Day'] = df_merged['Date'].dt.day
        df_merged['Has_Active_Tariff'] = (df_merged['Status'] == 'Active').astype(int)
        df_merged['Customs_Value_x_MFN_Rate'] = df_merged['Customs Value'] * df_merged['MFN_Ad_Valorem_Rate']
        df_merged['Customs_Value_x_Special_Rate'] = df_merged['Customs Value'] * df_merged['Special_Ad_Valorem_Rate']

        # Prepare data for modeling
        features = ['Year', 'HTS Number', 'MFN_Ad_Valorem_Rate', 'Special_Ad_Valorem_Rate', 'Month', 'Day', 'Has_Active_Tariff', 'Customs_Value_x_MFN_Rate', 'Customs_Value_x_Special_Rate']
        target = 'Customs Value'

        df_merged = df_merged.dropna(subset=features)

        X = df_merged[features]
        y = df_merged[target]

        if len(X) < 2:
            print(f"Not enough data to train a model for country '{country}' and HTS code '{hts_code}'.")
            return

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the LightGBM model
        model = LGBMRegressor(random_state=42)
        model.fit(X_train, y_train)

        # Create a future dataframe for prediction
        last_year = df_merged['Year'].max()
        future_years = [last_year + i for i in range(1, 6)]
        future_data = pd.DataFrame({
            'Year': future_years,
            'HTS Number': int(hts_code),
            'MFN_Ad_Valorem_Rate': df_merged['MFN_Ad_Valorem_Rate'].mean(),
            'Special_Ad_Valorem_Rate': df_merged['Special_Ad_Valorem_Rate'].mean(),
            'Month': 1,
            'Day': 1,
            'Has_Active_Tariff': 1,
            'Customs_Value_x_MFN_Rate': 0, # Placeholder
            'Customs_Value_x_Special_Rate': 0 # Placeholder
        })
        future_data['Customs_Value_x_MFN_Rate'] = future_data['MFN_Ad_Valorem_Rate'] * 1 # Placeholder for customs value
        future_data['Customs_Value_x_Special_Rate'] = future_data['Special_Ad_Valorem_Rate'] * 1 # Placeholder for customs value


        # Make predictions
        predictions = model.predict(future_data[features])

        # Print the forecast
        print(f"\nForecast for HTS code {hts_code} in {country}:")
        for year, prediction in zip(future_years, predictions):
            print(f"  Year {year}: ${prediction:,.2f}")

    except FileNotFoundError as e:
        print(f"Error: {e}. Please make sure the required CSV files are in the same directory.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    country_input = input("Enter the country name (e.g., Mexico): ")
    hts_code_input = input("Enter the HTS code (e.g., 84072900): ")
    forecast_trade_value(country_input, hts_code_input)
