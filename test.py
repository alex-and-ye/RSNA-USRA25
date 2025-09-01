import pandas as pd

# Load the CSV file
df = pd.read_csv("train_undersampling.csv")

# Count rows by cancer status
cancer_0 = (df['cancer'] == 0).sum()
cancer_1 = (df['cancer'] == 1).sum()
total_rows = len(df)

print(f"Cancer = 0: {cancer_0}")
print(f"Cancer = 1: {cancer_1}")
print(f"Total rows: {total_rows}")