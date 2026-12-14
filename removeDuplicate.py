import pandas as pd

# 1. Load the dataset
file_path = 'smartphones.csv'
df = pd.read_csv(file_path)

# 2. Check how many rows before
print(f"Original rows: {len(df)}")

# 3. Remove duplicates
# subset=None means it considers all columns. 
# You can specify subset=['Brand', 'Model'] if you only want to check those.
df_clean = df.drop_duplicates()

# 4. Check how many rows after
print(f"Rows after cleaning: {len(df_clean)}")
print(f"Removed {len(df) - len(df_clean)} duplicates")

# 5. Save back to CSV (index=False prevents adding a new number column)
df_clean.to_csv(file_path, index=False)
print("File updated successfully!")