import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).resolve().parent
input_file = root / "shared_vs_specific" / "robustness_correlations.csv"
output_file = root / "shared_vs_specific" / "infection_stress_correlation_heatmap.png"

df = pd.read_csv(input_file)
df = df[df["variant"] == "all"].copy()
df["rho"] = pd.to_numeric(df["rho"], errors="coerce")

matrix = df.pivot(index="pathogen", columns="stress", values="rho")

pathogen_order = [
    "E_faecalis", "GBS", "Listeria",
    "Salmonella", "Shigella", "S_aureus"
]
stress_order = ["LPS", "IFNa_LPS", "TNF", "IFNa"]

matrix = matrix.reindex(index=pathogen_order, columns=stress_order)

fig, ax = plt.subplots(figsize=(8, 5.5))
im = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(["LPS", "IFNα + LPS", "TNF", "IFNα"])
ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels([
    "E. faecalis", "GBS", "Listeria",
    "Salmonella", "Shigella", "S. aureus"
])

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix.iloc[i, j]
        if pd.notna(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="black", fontsize=10)

ax.set_title(
    "Infection–inflammation response agreement",
    pad=14
)
ax.set_xlabel("Non-infectious stimulation")
ax.set_ylabel("Bacterial infection")
cbar = fig.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label("Spearman correlation (ρ)")

fig.tight_layout()
fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved heatmap: {output_file}")
print("\nCorrelation matrix:")
print(matrix.round(3).to_string())
