import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create a directory to save the plots
if not os.path.exists('eda_plots'):
    os.makedirs('eda_plots')

def eda_trade_data(file_path, chunk_size=100000):
    """Performs EDA on the large Trade_data_union.csv file."""
    print(f"--- EDA for {file_path} ---")
    
    try:
        # Get column names from the first chunk
        first_chunk = next(pd.read_csv(file_path, chunksize=1, encoding='utf-8'))
        print("Columns:", first_chunk.columns.tolist())
    except StopIteration:
        print("File is empty.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Initialize variables for aggregating stats
    numerical_stats = {}
    categorical_counts = {}
    
    # Process file in chunks
    for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size, encoding='utf-8')):
        print(f"Processing chunk {i+1}...")
        
        # Get numerical and categorical columns
        numerical_cols = chunk.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = chunk.select_dtypes(include=['object']).columns.tolist()
        
        # Aggregate numerical stats
        if not numerical_stats:
            for col in numerical_cols:
                numerical_stats[col] = chunk[col].describe()
        else:
            for col in numerical_cols:
                numerical_stats[col] = pd.concat([numerical_stats[col], chunk[col].describe()], axis=1).mean(axis=1)

        # Aggregate categorical counts
        for col in categorical_cols:
            if col not in categorical_counts:
                categorical_counts[col] = chunk[col].value_counts()
            else:
                categorical_counts[col] = categorical_counts[col].add(chunk[col].value_counts(), fill_value=0)

    # --- Plotting ---
    print("\nGenerating plots for trade data...")
    
    # Numerical plots
    for col, stats in numerical_stats.items():
        plt.figure(figsize=(10, 6))
        stats_df = stats.to_frame().T
        sns.barplot(data=stats_df)
        plt.title(f'Summary Statistics for {col}')
        plt.xticks(rotation=45)
        plt.savefig(f'eda_plots/trade_data_{col}_summary.png')
        plt.close()
        
    # Categorical plots
    for col, counts in categorical_counts.items():
        top_10 = counts.nlargest(10)
        plt.figure(figsize=(12, 8))
        sns.barplot(x=top_10.values, y=top_10.index)
        plt.title(f'Top 10 Categories for {col}')
        plt.xlabel('Count')
        plt.savefig(f'eda_plots/trade_data_{col}_barplot.png')
        plt.close()

def eda_tariff_data(file_path):
    """Performs EDA on the tariff data Excel file."""
    print(f"\n--- EDA for {file_path} ---")
    
    try:
        df = pd.read_excel(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        return
        
    print("--- Data Overview ---")
    print(df.head())
    print("\n--- Data Info ---")
    df.info()
    print("\n--- Summary Statistics ---")
    print(df.describe())
    
    # Missing value analysis
    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title('Missing Values Heatmap')
    plt.savefig('eda_plots/tariff_data_missing_values.png')
    plt.close()
    
    # Numerical plots
    numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
    for col in numerical_cols:
        plt.figure(figsize=(10, 6))
        sns.histplot(df[col].dropna(), bins=20, kde=True)
        plt.title(f'Distribution of {col}')
        plt.savefig(f'eda_plots/tariff_data_{col}_hist.png')
        plt.close()
        
    # Categorical plots
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in categorical_cols:
        if df[col].nunique() > 0:
            top_10 = df[col].value_counts().nlargest(10)
            plt.figure(figsize=(12, 8))
            sns.barplot(x=top_10.values, y=top_10.index)
            plt.title(f'Top 10 Categories for {col}')
            plt.xlabel('Count')
            plt.savefig(f'eda_plots/tariff_data_{col}_barplot.png')
            plt.close()

if __name__ == '__main__':
    # To run this script, you might need to install the following libraries:
    # pip install pandas matplotlib seaborn openpyxl
    
    eda_trade_data('Trade_data_union.csv')
    eda_tariff_data('tariff_database_2025.xlsx')
    
    print("\nEDA plots have been saved to the 'eda_plots' directory.")