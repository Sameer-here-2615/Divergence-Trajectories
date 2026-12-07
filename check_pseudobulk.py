
import os
import pandas as pd

BASE = (
    r"C:\Users\ssame\OneDrive\Documents\IISER"
    r"\Anvesha\Divergence Trajectories"
)
PB_DIR = os.path.join(BASE, "pseudobulk")

counts_path = os.path.join(PB_DIR, "pseudobulk_counts.csv.gz")
meta_path = os.path.join(PB_DIR, "pseudobulk_metadata.csv")

print("Loading pseudobulk data...")
counts = pd.read_csv(counts_path, index_col=0)
meta = pd.read_csv(meta_path, index_col=0)

# Ensure metadata and count columns correspond.
missing = counts.columns.difference(meta.index)
extra = meta.index.difference(counts.columns)

if len(missing) or len(extra):
    raise ValueError(
        f"Mismatch: {len(missing)} missing metadata entries, "
        f"{len(extra)} extra metadata entries."
    )

meta = meta.loc[counts.columns]

# Check whether counts are non-negative integers.
print("\n=== BASIC VALIDATION ===")
print("Genes:", counts.shape[0])
print("Pseudobulk profiles:", counts.shape[1])
print("All values non-negative:", (counts >= 0).all().all())
print("All values integer-valued:", (counts % 1 == 0).all().all())
print("Missing values:", int(counts.isna().sum().sum()))

# Library size = total counts per pseudobulk profile.
qc = meta.copy()
qc["total_counts"] = counts.sum(axis=0)
qc["detected_genes"] = (counts > 0).sum(axis=0)

print("\n=== LIBRARY SIZE SUMMARY ===")
print(
    qc[["n_cells", "total_counts", "detected_genes"]]
    .describe()
    .round(2)
    .to_string()
)

print("\n=== PROFILE-LEVEL QC ===")
print(
    qc[["donor", "timepoint_h", "pathogen", "n_cells",
        "total_counts", "detected_genes"]]
    .sort_values("total_counts")
    .to_string()
)

print("\n=== MEDIAN TOTAL COUNTS BY PATHOGEN ===")
print(
    qc.groupby("pathogen")["total_counts"]
    .median()
    .sort_values()
    .round(0)
    .to_string()
)

out_path = os.path.join(PB_DIR, "pseudobulk_qc.csv")
qc.to_csv(out_path)

print("\nQC report saved to:", out_path)
