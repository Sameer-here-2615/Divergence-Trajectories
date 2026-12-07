

import numpy as np
import pandas as pd

path = r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories\Data\GSE100382_RNAseq_gene_expression.txt.gz"

# Load the expression matrix
df = pd.read_csv(path, sep="\t", compression="gzip")
expr = df.set_index("GENE")

print("Matrix shape:", expr.shape)
print("\nMissing values:", expr.isna().sum().sum())
print("Negative values:", (expr < 0).sum().sum())

print("\nExpression summary:")
print(expr.stack().describe())

# Check replicate correlations
groups = {
    "N": ["N", "N2", "N3"],
    "T": ["T", "T2", "T3"],
    "L": ["L", "L2", "L3"],
    "TL": ["TL", "TL2", "TL3"],
    "IFN_N": ["IFN_N", "IFN_N2", "IFN_N3"],
    "IFN_T": ["IFN_T", "IFN_T2", "IFN_T3"],
    "IFN_L": ["IFN_L", "IFN_L2", "IFN_L3"],
    "IFN_TL": ["IFN_TL", "IFN_TL2", "IFN_TL3"]
}

print("\nReplicate correlations:")
for group, samples in groups.items():
    corr = expr[samples].corr().to_numpy()
    upper = corr[np.triu_indices(3, k=1)]
    print(group, np.round(upper, 3))


expr = df.set_index("GENE")

print("Expression quantiles:")
print(expr.stack().quantile(
    [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]
))

print("\nFirst 10 values:")
print(expr.iloc[:10, :6])

print("\nGenes with zero values:", (expr == 0).sum().sum())
print("Total expression values:", expr.size)

import gzip

path = r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories\Data\GSE100382_RNAseq_gene_expression.txt.gz"

with gzip.open(path, "rt") as f:
    for _ in range(5):
        print(f.readline().rstrip())
