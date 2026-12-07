
from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
file_path = folder / "GSE100382_RNAseq_gene_expression.txt.gz"

if not file_path.exists():
    raise FileNotFoundError(f"Cannot find: {file_path}")

df = pd.read_csv(file_path, sep="\t", compression="gzip")

print("=== DATASET SHAPE ===")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n=== COLUMN NAMES ===")
print(df.columns.tolist())

print("\n=== FIRST FIVE ROWS ===")
print(df.head().to_string())

print("\n=== DATA TYPES ===")
print(df.dtypes.value_counts())

# Assume the first column contains gene identifiers.
values = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")

print("\n=== EXPRESSION VALUE CHECK ===")
print("Numeric values:", values.count().sum())
print("Missing values:", values.isna().sum().sum())
print("Minimum:", values.min().min())
print("Maximum:", values.max().max())
print("Any negative values:", (values < 0).any().any())
print("Fractional values present:", 
      ((values % 1).abs() > 1e-8).any().any())

print("\n=== SAMPLE NAMES ===")
for column in df.columns[1:]:
    print(column)
