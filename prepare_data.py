import pandas as pd
import os

def prepare_data(panjiva_path='panjivasupplychainintelligence-sampledata(1).xlsx', tariff_path='tariff_database_2025.xlsx'):
    """
    Loads Panjiva shipment data and tariff data, truncates HS codes to 6 digits, 
    and merges them. It also tracks and reports the outcome of the join.

    Args:
        panjiva_path (str): Path to the Panjiva data Excel file.
        tariff_path (str): Path to the tariff database Excel file.

    Returns:
        pd.DataFrame: Merged DataFrame with shipment and tariff data.
    """
    try:
        print(f"Loading Panjiva data from: {panjiva_path}")
        df_panjiva = pd.read_excel(panjiva_path)
        print(f"Panjiva data shape: {df_panjiva.shape}")

        print(f"Loading tariff data from: {tariff_path}")
        df_tariffs = pd.read_excel(tariff_path)
        print(f"Tariff data shape: {df_tariffs.shape}")

        # --- HS Code Truncation to 6 Digits ---
        # Convert HS code columns to string, take the first 6 characters.
        if 'hsCode' in df_panjiva.columns:
            df_panjiva['hscode_6_digit'] = df_panjiva['hsCode'].astype(str).str[:6]
        else:
            raise KeyError("'hscode' column not found in the Panjiva data file.")

        if 'hts8' in df_tariffs.columns:
            df_tariffs['hscode_6_digit'] = df_tariffs['hts8'].astype(str).str[:6]
        else:
            raise KeyError("'hts8' column not found in the tariff data file.")

        print("Successfully created 6-digit HS code columns for joining.")

        # --- Merge DataFrames on 6-Digit HS Code ---
        print("Merging datasets on 6-digit HS codes...")
        df_merged = pd.merge(df_panjiva, df_tariffs, on='hscode_6_digit', how='left')
        print(f"Merged data shape: {df_merged.shape}")

        # --- Track and Report Join Outcome ---
        # We'll check for a key tariff column that should be non-null after a successful merge.
        key_tariff_col = 'mfn_ad_val_rate' 
        if key_tariff_col in df_merged.columns:
            successful_joins = df_merged[key_tariff_col].notna().sum()
            total_rows = len(df_merged)
            join_success_rate = (successful_joins / total_rows) * 100 if total_rows > 0 else 0
            
            print("\n--- Join Outcome Analysis ---")
            print(f"Total rows in merged data: {total_rows}")
            print(f"Rows with a successful tariff match: {successful_joins}")
            print(f"Join success rate: {join_success_rate:.2f}%")
            print("-----------------------------\
")
        else:
            print(f"Warning: Key tariff column '{key_tariff_col}' not found for join analysis.")

        # --- Handle Missing Tariff Values ---
        # Get a list of columns from the original tariffs dataframe to fill
        tariff_cols_to_fill = [col for col in df_tariffs.columns if col not in ['hscode_6_digit']]

        for col in tariff_cols_to_fill:
            if col in df_merged.columns and df_merged[col].isna().any():
                # Fill NaNs with 0 for numeric, 'None' for object/string columns
                if pd.api.types.is_numeric_dtype(df_merged[col]):
                    df_merged[col].fillna(0, inplace=True)
                else:
                    df_merged[col].fillna('None', inplace=True)
        print("Filled NaN values in all newly added tariff columns.")

        print("Data preparation complete.")
        return df_merged

    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the required Excel files are in the current directory.")
        return None
    except KeyError as e:
        print(f"Error: A required column was not found. {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None


if __name__ == '__main__':
    enriched_df = prepare_data()
    if enriched_df is not None:
        print("\n--- Final Enriched DataFrame ---")
        print(enriched_df.head())
        print("\nInfo:")
        enriched_df.info()
        print(f"\nSuccessfully prepared data with final shape: {enriched_df.shape}")
        print("--------------------------------\n")