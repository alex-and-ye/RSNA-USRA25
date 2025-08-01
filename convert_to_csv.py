import pandas as pd

# Load Excel sheet
df = pd.read_excel('Radiology-manual-annotations.xlsx', sheet_name='all')

# Clean the 'Type' column
df['Type'] = df['Type'].astype(str).str.strip().str.upper()

# Print unique values for confirmation
print("Unique Type values:", df['Type'].unique())

# Filter for rows where Type is DM only
filtered_df = df[df['Type'] == 'DM']

# Save filtered data to CSV
filtered_df.to_csv('DM.csv', index=False)

print(f"Saved {len(filtered_df)} DM rows to DM.csv")
