import pandas as pd

def inspect_panjiva_file_deep():
    """
    Loads the first 20 rows of the Panjiva Excel file without assuming a header
    to visually inspect the data and find the true header row and HS code column.
    """
    try:
        # Load the first 20 rows, treating the entire block as data
        df_panjiva_raw = pd.read_excel('panjivasupplychainintelligence-sampledata(1).xlsx', header=None, nrows=20)
        
        print("--- Raw data from panjivasupplychainintelligence-sampledata(1).xlsx (first 20 rows) ---")
        # Display all columns for thorough inspection
        with pd.option_context('display.max_rows', None, 'display.max_columns', None):
            print(df_panjiva_raw)
        print("------------------------------------------------------------------------------------")
        
        print("\nInstructions:")
        print("1. Look at the raw data above to identify which row number (starting from 0) looks like the real header.")
        print("2. Once you find the header row, you can re-run the script with the 'header' parameter in pd.read_excel.")
        print("3. After identifying the header, find the column that contains the HS codes.")

    except FileNotFoundError as e:
        print(f"Error: {e}. Please make sure the required Excel file is in the same directory.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    inspect_panjiva_file_deep()