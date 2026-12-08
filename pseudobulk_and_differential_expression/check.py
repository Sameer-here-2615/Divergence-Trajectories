
import pandas as pd
import os

path = r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories\Data\GSE100382_RNAseq_gene_expression.txt.gz"

print("File exists:", os.path.exists(path))

df = pd.read_csv(path, sep="\t", compression="gzip")

print("Shape:", df.shape)
print(df.head())
print("Columns:", df.columns.tolist())
