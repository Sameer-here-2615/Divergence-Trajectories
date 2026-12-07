
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# --------------------------------------------------
# Paths and settings
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "inter_pathogen_core_residual"
OUT.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = OUT / "inter_pathogen_gene_effect_matrix.csv"
SPLIT_FILE = OUT / "refined_split_threshold_0.5.csv"

THRESHOLD = 0.5
PATHOGENS = [
    "E_faecalis",
    "GBS",
    "Listeria",
    "Salmonella",
    "Shigella",
    "S_aureus",
]

# --------------------------------------------------
# Load and validate data
# --------------------------------------------------
if not MATRIX_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find {MATRIX_FILE}\n"
        "Check that the inter-pathogen matrix is in the expected folder."
    )

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find {SPLIT_FILE}\n"
        "Run refine_inter_pathogen_split.py first."
    )

matrix = pd.read_csv(MATRIX_FILE)
split = pd.read_csv(SPLIT_FILE)

print("Matrix columns:", matrix.columns.tolist())
print("Split columns:", split.columns.tolist())

# Find the gene identifier column
def find_gene_column(df):
    candidates = ["symbol", "gene", "gene_symbol", "Gene", "gene_id"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not identify the gene column. "
        f"Available columns: {df.columns.tolist()}"
    )

matrix_gene = find_gene_column(matrix)
split_gene = find_gene_column(split)

# Find the category column
category_candidates = [
    "category", "classification", "response_category",
    "refined_category", "split_category"
]
category_col = next(
    (c for c in category_candidates if c in split.columns), None
)

if category_col is None:
    raise ValueError(
        "Could not identify the category column in the split file. "
        f"Available columns: {split.columns.tolist()}"
    )

missing = [p for p in PATHOGENS if p not in matrix.columns]
if missing:
    raise ValueError(
        f"Missing pathogen columns: {missing}\n"
        f"Available columns: {matrix.columns.tolist()}"
    )

# One row per gene; numeric pathogen effect sizes
matrix = matrix[[matrix_gene] + PATHOGENS].copy()
for pathogen in PATHOGENS:
    matrix[pathogen] = pd.to_numeric(
        matrix[pathogen], errors="coerce"
    )

matrix = matrix.dropna(subset=PATHOGENS)
matrix = matrix.drop_duplicates(subset=matrix_gene)

split = split[[split_gene, category_col]].drop_duplicates(
    subset=split_gene
)
split = split.rename(
    columns={split_gene: matrix_gene, category_col: "category"}
)

data = matrix.merge(split, on=matrix_gene, how="left")
data["category"] = data["category"].fillna("unclassified")

print("\nGenes in matrix:", len(matrix))
print("Genes matched to categories:", data["category"].ne("unclassified").sum())
print("\nCategory counts:")
print(data["category"].value_counts().to_string())

# --------------------------------------------------
# Define the three gene sets
# --------------------------------------------------
effects = data[PATHOGENS]

# All genes with at least one effect reaching the threshold
all_mask = effects.abs().ge(THRESHOLD).any(axis=1)

core_categories = [
    "consistent_core_up",
    "consistent_core_down",
]
core_mask = data["category"].isin(core_categories)

residual_categories = [
    "subset_response_1to2_pathogens",
    "mixed_residual_no_3_pathogen_core",
    "core_up_with_opposing_pathogen",
    "core_down_with_opposing_pathogen",
]
residual_mask = data["category"].isin(residual_categories)

gene_sets = {
    "all_responses": data.loc[all_mask],
    "shared_core": data.loc[core_mask],
    "residual_responses": data.loc[residual_mask],
}

# --------------------------------------------------
# Build and save a host-response similarity tree
# --------------------------------------------------
def build_tree(frame, name):
    n_genes = len(frame)
    print(f"\n{name}: {n_genes} genes")

    if n_genes < 10:
        print("Too few genes for a reliable tree; skipping.")
        return None

    # Rows = genes; columns = pathogens.
    # Correlation is calculated between pathogen effect profiles.
    profiles = frame[PATHOGENS]
    corr = profiles.corr(method="spearman")

    # Save pairwise pathogen correlations
    corr_file = OUT / f"{name}_spearman_correlations.csv"
    corr.to_csv(corr_file)

    # Correlation distance: 0 = identical; 1 = uncorrelated;
    # 2 = perfectly negatively correlated.
    distance = (1 - corr).clip(lower=0, upper=2)
    distance_array = distance.to_numpy(copy=True)
    np.fill_diagonal(distance_array, 0)

    # Guard against missing or invalid distances
    if distance.isna().any().any():
        raise ValueError(
            f"Missing correlations in {name}. "
            "Check for constant or invalid pathogen profiles."
        )

    condensed = squareform(distance_array, checks=True)
    tree = linkage(condensed, method="average")

    fig, ax = plt.subplots(figsize=(10, 6))
    dendrogram(
        tree,
        labels=PATHOGENS,
        leaf_rotation=35,
        leaf_font_size=10,
        ax=ax,
    )

    ax.set_title(
        f"{name.replace('_', ' ').title()}\n"
        f"Host transcriptional-response similarity "
        f"({n_genes:,} genes)"
    )
    ax.set_ylabel("Average-linkage distance (1 − Spearman ρ)")
    ax.set_xlabel("Bacterial pathogen")
    fig.tight_layout()

    png_file = OUT / f"{name}_dendrogram.png"
    fig.savefig(png_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", png_file.name)
    print("Saved:", corr_file.name)
    print("\nPairwise Spearman correlations:")
    print(corr.round(3).to_string())

    return {
        "tree": tree,
        "correlation": corr,
        "genes": n_genes,
    }

results = {}
for name, frame in gene_sets.items():
    results[name] = build_tree(frame, name)

print("\nFinished.")
print("Output folder:", OUT)
