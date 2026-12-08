
import pandas as pd
import numpy as np
from pathlib import Path

base = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")

expr = pd.read_parquet(base / "expr_matrix_qc_filtered.parquet")
meta = pd.read_csv(base / "cell_meta_qc_filtered.csv")

print("Expression matrix shape:", expr.shape)
print("Metadata shape:", meta.shape)
print("Metadata columns:", meta.columns.tolist())

# Expression must have one row per cell.
# If cells are columns instead, transpose.
if expr.shape[0] != len(meta):
    if expr.shape[1] == len(meta):
        expr = expr.T
    else:
        raise ValueError("Expression and metadata dimensions do not match.")

# The metadata and expression matrix must use the same cell order.
# This assumes their rows were preserved in the same order during export.
meta = meta.reset_index(drop=True)
expr = expr.reset_index(drop=True)

qc = meta.copy()
qc["total_counts"] = expr.sum(axis=1).to_numpy()
qc["detected_genes"] = (expr > 0).sum(axis=1).to_numpy()

print("\n=== MEDIAN COUNTS PER CELL BY CONDITION ===")
print(
    qc.groupby(["timepoint_h", "pathogen"])[
        ["total_counts", "detected_genes"]
    ].agg(["count", "median", "mean"]).round(1).to_string()
)

print("\n=== UNEXPOSED BY DONOR AND TIMEPOINT ===")
print(
    qc[qc["pathogen"].eq("Unexposed")]
    .groupby(["donor", "timepoint_h"])[
        ["total_counts", "detected_genes"]
    ].agg(["count", "median", "mean"]).round(1).to_string()
)

print("\n=== DONOR A, 4H BY CONDITION ===")
subset = qc[
    qc["donor"].eq("A") & (qc["timepoint_h"] == 4)
]
print(
    subset.groupby("pathogen")[
        ["total_counts", "detected_genes"]
    ].agg(["count", "median", "mean"]).round(1).to_string()
)
