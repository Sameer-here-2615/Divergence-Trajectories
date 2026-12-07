from pathlib import Path
import pandas as pd
import numpy as np

out = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories\inter_pathogen_core_residual")
source = out / "inter_pathogen_gene_effect_matrix.csv"
df = pd.read_csv(source).set_index("symbol")

pathogens = [
    "E_faecalis", "GBS", "Listeria",
    "Salmonella", "Shigella", "S_aureus"
]
pathogens = [p for p in pathogens if p in df.columns]
effects = df[pathogens]

for threshold in [0.25, 0.5, 1.0]:
    up = effects >= threshold
    down = effects <= -threshold
    n_up = up.sum(axis=1)
    n_down = down.sum(axis=1)
    n_any = (up | down).sum(axis=1)

    categories = np.select(
        [
            (n_up >= 3) & (n_down == 0),
            (n_down >= 3) & (n_up == 0),
            (n_up >= 3) & (n_down >= 1),
            (n_down >= 3) & (n_up >= 1),
            (n_up >= 1) & (n_down >= 1),
            (n_any >= 1) & (n_any <= 2),
            n_any == 0,
        ],
        [
            "consistent_core_up",
            "consistent_core_down",
            "core_up_with_opposing_pathogen",
            "core_down_with_opposing_pathogen",
            "mixed_residual_no_3_pathogen_core",
            "subset_response_1to2_pathogens",
            "weak_at_threshold",
        ],
        default="unclassified",
    )

    result = pd.DataFrame({
        "symbol": effects.index,
        "n_up_pathogens": n_up.values,
        "n_down_pathogens": n_down.values,
        "n_responding_pathogens": n_any.values,
        "classification": categories,
    })

    result.to_csv(out / f"refined_split_threshold_{threshold}.csv", index=False)

    counts = result["classification"].value_counts().rename_axis(
        "classification"
    ).reset_index(name="gene_count")
    counts["percent"] = 100 * counts["gene_count"] / len(result)
    counts.insert(0, "threshold", threshold)
    counts.to_csv(
        out / f"refined_counts_threshold_{threshold}.csv",
        index=False
    )

    print(f"\n=== Threshold {threshold} ===")
    print(counts.to_string(index=False))

print("\nSaved refined classifications and counts to:", out)
