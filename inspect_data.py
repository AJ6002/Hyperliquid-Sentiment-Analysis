import pandas as pd
import os

# Use absolute path to avoid issues with emojis in CWD
base_path = r"c:\Users\aksha\Desktop\✳️Apps\PremieAi"

def inspect_file(filename):
    filepath = os.path.join(base_path, filename)
    print(f"--- Inspecting {filename} ---")
    try:
        # Load a sample first to check columns
        df_head = pd.read_csv(filepath, nrows=5)
        print("Columns:", df_head.columns.tolist())
        
        # Load full to get shape and stats
        df = pd.read_csv(filepath)
        print(f"Shape: {df.shape}")
        print("Missing values:\n", df.isnull().sum())
        print("Duplicates:", df.duplicated().sum())
        print("First 5 rows:\n", df.head())
    except Exception as e:
        print(f"Error reading {filename}: {e}")
    print("\n")

inspect_file("fear_greed_index.csv")
inspect_file("historical_data.csv")
print("Done")
