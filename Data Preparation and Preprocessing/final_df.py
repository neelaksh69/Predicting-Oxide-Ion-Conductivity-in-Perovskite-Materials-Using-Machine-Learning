import pandas as pd


df = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')

df_final = df[['Compound Name', 'ln(sigma)']].copy()
df_final.to_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_dataset.csv', index=False)