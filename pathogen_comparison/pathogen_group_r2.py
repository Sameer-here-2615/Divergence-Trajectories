
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------
BASE_DIR = Path(
    r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories"
)

PCA_FILE = BASE_DIR / "pca_coordinates.parquet"
META_FILE = BASE_DIR / "cell_meta_qc_filtered.csv"

OUTPUT_CSV = BASE_DIR / "pathogen_group_r2.csv"
OUTPUT_PLOT = BASE_DIR / "pathogen_group_r2.png"

GROUP_COLUMN = "pathogen"
PC_COUNTS = [10, 20, 30, 40, 50]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
print("Loading PCA coordinates...")
pca = pd.read_parquet(PCA_FILE)

print("Loading cell metadata...")
meta = pd.read_csv(META_FILE)

# Identify PCA component columns.
pc_columns = [
    col for col in pca.columns
    if str(col).upper().startswith("PC")
    and str(col)[2:].isdigit()
]

pc_columns = sorted(
    pc_columns,
    key=lambda col: int(str(col)[2:])
)


if not pc_columns:
    raise ValueError("No PC columns found in pca_coordinates.parquet.")

if GROUP_COLUMN not in meta.columns:
    raise ValueError("Missing metadata column: " + str(GROUP_COLUMN))

if len(pca) != len(meta):
    raise ValueError(
        "Row mismatch: PCA has " + str(len(pca)) +
        " cells, metadata has " + str(len(meta)) + " cells."
    )

if meta[GROUP_COLUMN].isna().any():
    raise ValueError("Missing pathogen labels detected.")

# IMPORTANT:
# This script assumes PCA rows and metadata rows refer
# to the same cells in the same order.
# Verify this against the original pipeline before running.

max_pc = max(PC_COUNTS)


if len(pc_columns) < max_pc:
    raise ValueError(
        "Need " + str(max_pc) +
        " PCs, found " + str(len(pc_columns)) + "."
    )

X = pca[pc_columns[:max_pc]].to_numpy(dtype=float)
groups = meta[GROUP_COLUMN].to_numpy()

if not np.isfinite(X).all():
    raise ValueError("PCA coordinates contain NaN or infinity.")


print("\nCells per pathogen:")
print("Cells:", len(X))
print("Available PCs:", len(pc_columns))
print(meta[GROUP_COLUMN].value_counts())


# --------------------------------------------------
# CALCULATE GROUP R-SQUARED
# --------------------------------------------------
# R² = between-group sum of squares / total sum of squares
#
# The multivariate calculation uses squared Euclidean
# distances in the first k PCA dimensions.

grand_mean = X.mean(axis=0)
total_ss_per_pc = ((X - grand_mean) ** 2).sum(axis=0)

# Calculate between-group SS separately for every PC.
between_ss_per_pc = np.zeros(max_pc)

for group in np.unique(groups):
    mask = groups == group
    group_scores = X[mask]

    group_mean = group_scores.mean(axis=0)
    group_size = mask.sum()

    between_ss_per_pc += (
        group_size * (group_mean - grand_mean) ** 2
    )

results = []

for k in range(1, max_pc + 1):
    total_ss = total_ss_per_pc[:k].sum()
    between_ss = between_ss_per_pc[:k].sum()

    r2 = between_ss / total_ss if total_ss > 0 else np.nan

    results.append({
        "n_pcs": k,
        "between_group_ss": between_ss,
        "total_ss": total_ss,
        "pathogen_group_r2": r2,
        "pathogen_group_r2_percent": 100 * r2
    })

results_df = pd.DataFrame(results)

# Save results for every PC count.
results_df.to_csv(OUTPUT_CSV, index=False)


# --------------------------------------------------
# REPORT SELECTED PC COUNTS
# --------------------------------------------------
print("\nPATHOGEN-GROUP R² RESULTS")
print("=" * 65)

selected = results_df[
    results_df["n_pcs"].isin(PC_COUNTS)
]

for _, row in selected.iterrows():
    print(
        f'{int(row["n_pcs"]):2d} PCs: '
        f'{row["pathogen_group_r2_percent"]:.2f}%'
    )

print(f"\nSaved results: {OUTPUT_CSV}")


# --------------------------------------------------
# PLOT R² AGAINST NUMBER OF PCs
# --------------------------------------------------
plt.figure(figsize=(9, 5))

plt.plot(
    results_df["n_pcs"],
    results_df["pathogen_group_r2_percent"],
    marker="o"
)

for k in PC_COUNTS:
    row = results_df.loc[results_df["n_pcs"] == k].iloc[0]
    plt.annotate(
        f"{row['pathogen_group_r2_percent']:.2f}%",
        (k, row["pathogen_group_r2_percent"]),
        xytext=(5, 7),
        textcoords="offset points"
    )

plt.xlabel("Number of principal components")
plt.ylabel("Pathogen-group R² (%)")
plt.title("Pathogen-associated variance across PCA dimensions")
plt.xticks(range(0, max_pc + 1, 5))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_PLOT, dpi=300)
plt.show()

print(f"Saved plot: {OUTPUT_PLOT}")
print("\nAnalysis complete.")
