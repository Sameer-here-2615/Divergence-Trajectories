
import os
import pandas as pd

BASE = (
    r"C:\Users\ssame\OneDrive\Documents\IISER"
    r"\Anvesha\Divergence Trajectories"
)

EXPR_PATH = os.path.join(BASE, "expr_matrix_qc_filtered.parquet")
META_PATH = os.path.join(BASE, "cell_meta_qc_filtered.csv")
OUT_DIR = os.path.join(BASE, "pseudobulk")

os.makedirs(OUT_DIR, exist_ok=True)

print("Loading metadata...")
meta = pd.read_csv(META_PATH, index_col=0)
meta.index = meta.index.astype(str)

print("Loading expression matrix...")
expr = pd.read_parquet(EXPR_PATH)

# Confirm all cells have matching metadata.
missing = expr.columns.difference(meta.index)
if len(missing):
    raise ValueError(
        f"{len(missing)} expression cells are missing from metadata."
    )

# Reorder metadata to match expression columns exactly.
meta = meta.loc[expr.columns]

if not meta.index.equals(expr.columns):
    raise ValueError("Cell IDs are not aligned.")

group_cols = ["donor", "timepoint_h", "pathogen"]

# Aggregate cell counts within each biological sample group.
groups = meta.groupby(
    group_cols, observed=True, sort=True
).indices

profiles = {}
records = []

for key, positions in groups.items():
    sample_id = "|".join(map(str, key))
    profiles[sample_id] = expr.iloc[:, positions].sum(axis=1)

    records.append({
        "sample_id": sample_id,
        "donor": key[0],
        "timepoint_h": key[1],
        "pathogen": key[2],
        "n_cells": len(positions),
    })

pseudobulk = pd.DataFrame(profiles, index=expr.index)
pseudobulk.index.name = "gene_id"

sample_meta = pd.DataFrame(records).set_index("sample_id")

counts_path = os.path.join(
    OUT_DIR, "pseudobulk_counts.csv.gz"
)
meta_path = os.path.join(
    OUT_DIR, "pseudobulk_metadata.csv"
)

pseudobulk.to_csv(counts_path, compression="gzip")
sample_meta.to_csv(meta_path)

print("\nPSEUDOBULK COMPLETE")
print("Genes:", pseudobulk.shape[0])
print("Profiles:", pseudobulk.shape[1])
print("\nProfiles by pathogen:")
print(sample_meta["pathogen"].value_counts().to_string())

print("\nProfiles by donor and time point:")
print(
    sample_meta.reset_index()
    .groupby(["donor", "timepoint_h"])
    .size()
    .to_string()
)

print("\nCells per profile:")
print(sample_meta["n_cells"].describe().to_string())

print("\nSaved files:")
print(counts_path)
print(meta_path)
