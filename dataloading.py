import pandas as pd
print(pd.__version__)

kinase_df = pd.read_csv("data/kinase_protein_data.tsv.gz", sep="\t", compression="gzip")
nonkinase_df = pd.read_csv("data/nonkinase_protein_data.tsv.gz", sep="\t", compression="gzip")

print("Kinase shape:", kinase_df.shape)
print("Non-kinase shape:", nonkinase_df.shape)

print("\nColumns:", kinase_df.columns)
print("\nFirst row:\n", kinase_df.head())

non_kinase_sample = nonkinase_df.sample(n=len(kinase_df), random_state=42)

df = pd.concat([kinase_df, non_kinase_sample], ignore_index=True)
