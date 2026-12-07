from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")
SOURCE = BASE / "stress_dataset_gse100382" / "infection_stress_comparison" / "infection_stress_gene_level_effects.csv"
OUT = BASE / "inter_pathogen_core_residual"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
MIN_PATHOGENS = 3

df = pd.read_csv(SOURCE)
df = df[["symbol", "infection", "infection_effect"]].dropna()
df = df.drop_duplicates(["symbol", "infection"])

# Pivot into one row per gene and one column per pathogen.
wide = df.pivot(index="symbol", columns="infection", values="infection_effect")

pathogens = [
    "E_faecalis", "GBS", "Listeria",
    "Salmonella", "Shigella", "S_aureus"
]
pathogens = [p for p in pathogens if p in wide.columns]
wide = wide[pathogens]

# Count meaningful positive and negative effects across pathogens.
up = wide >= THRESHOLD
down = wide <= -THRESHOLD
meaningful = up | down

wide["n_up_pathogens"] = up.sum(axis=1)
wide["n_down_pathogens"] = down.sum(axis=1)
wide["n_responding_pathogens"] = meaningful.sum(axis=1)
wide["n_pathogens_measured"] = wide[pathogens].notna().sum(axis=1)

core_up = wide["n_up_pathogens"] >= MIN_PATHOGENS
core_down = wide["n_down_pathogens"] >= MIN_PATHOGENS
mixed = (
    (wide["n_up_pathogens"] >= 1) &
    (wide["n_down_pathogens"] >= 1)
)
subset = (
    (wide["n_responding_pathogens"] >= 1) &
    (wide["n_responding_pathogens"] < MIN_PATHOGENS) &
    ~mixed
)
weak = wide["n_responding_pathogens"] == 0

wide["classification"] = np.select(
    [core_up, core_down, mixed, subset, weak],
    [
        "core_up_ge3_pathogens",
        "core_down_ge3_pathogens",
        "mixed_direction_residual",
        "subset_response_1to2_pathogens",
        "weak_at_threshold"
    ],
    default="other_or_unclassified"
)

# Save full matrix and core/residual gene lists.
wide.reset_index().to_csv(OUT / "inter_pathogen_gene_effect_matrix.csv", index=False)

for category in wide["classification"].unique():
    genes = wide.index[wide["classification"] == category]
    pd.Series(genes, name="symbol").to_csv(
        OUT / f"{category}.csv", index=False
    )

# Per-pathogen overview of up/down responses.
overview = pd.DataFrame({
    "pathogen": pathogens,
    "genes_up_effect_ge_threshold": [(wide[p] >= THRESHOLD).sum() for p in pathogens],
    "genes_down_effect_le_minus_threshold": [(wide[p] <= -THRESHOLD).sum() for p in pathogens],
    "threshold": THRESHOLD,
})
overview.to_csv(OUT / "per_pathogen_response_counts.csv", index=False)

counts = wide["classification"].value_counts().rename_axis("classification").reset_index(name="gene_count")
counts["percent_of_genes"] = 100 * counts["gene_count"] / len(wide)
counts.to_csv(OUT / "inter_pathogen_category_counts.csv", index=False)

# Threshold sensitivity: does the shared core persist at other cutoffs?
sensitivity = []
for threshold in [0.25, 0.5, 1.0]:
    u = wide[pathogens] >= threshold
    d = wide[pathogens] <= -threshold
    sensitivity.append({
        "effect_threshold": threshold,
        "core_up_genes_ge3_pathogens": int((u.sum(axis=1) >= MIN_PATHOGENS).sum()),
        "core_down_genes_ge3_pathogens": int((d.sum(axis=1) >= MIN_PATHOGENS).sum()),
        "genes_with_mixed_directions": int(((u.sum(axis=1) >= 1) & (d.sum(axis=1) >= 1)).sum()),
    })
pd.DataFrame(sensitivity).to_csv(OUT / "threshold_sensitivity.csv", index=False)

print("Pathogens:", pathogens)
print("Genes in matrix:", len(wide))
print("\nCategory counts:")
print(counts.to_string(index=False))
print("\nPer-pathogen response counts:")
print(overview.to_string(index=False))
print("\nThreshold sensitivity:")
print(pd.DataFrame(sensitivity).to_string(index=False))
print("\nOutputs saved to:", OUT)
print("\nCaution: these categories use effect sizes only, not per-gene significance.")
