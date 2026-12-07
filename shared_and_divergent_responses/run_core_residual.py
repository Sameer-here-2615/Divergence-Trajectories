from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")
SOURCE = BASE / "stress_dataset_gse100382" / "infection_stress_comparison" / "infection_stress_gene_level_effects.csv"
OUT = BASE / "core_residual_split"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5

df = pd.read_csv(SOURCE)
required = {
    "symbol", "infection_effect", "stress_effect",
    "infection", "inflammatory_treatment"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df.dropna(subset=[
    "symbol", "infection_effect", "stress_effect",
    "infection", "inflammatory_treatment"
]).copy()

# Check that each gene occurs only once per infection-treatment pair.
duplicates = df.duplicated(
    subset=["symbol", "infection", "inflammatory_treatment"]
)
if duplicates.any():
    print(f"Warning: {duplicates.sum()} duplicate gene/pair rows found.")
    df = df.drop_duplicates(
        subset=["symbol", "infection", "inflammatory_treatment"],
        keep="first"
    )

ie = df["infection_effect"]
se = df["stress_effect"]
i_large = ie.abs() >= THRESHOLD
s_large = se.abs() >= THRESHOLD
same_direction = np.sign(ie) == np.sign(se)

conditions = [
    i_large & s_large & same_direction,
    i_large & s_large & ~same_direction,
    i_large & ~s_large,
    ~i_large & s_large,
]
labels = [
    "core_same_direction",
    "opposing_residual",
    "infection_dominant_residual",
    "treatment_dominant",
]

df["classification"] = np.select(
    conditions, labels, default="weak_in_both"
)

df["threshold"] = THRESHOLD
df["infection_direction"] = np.where(
    ie >= THRESHOLD, "up",
    np.where(ie <= -THRESHOLD, "down", "weak")
)
df["treatment_direction"] = np.where(
    se >= THRESHOLD, "up",
    np.where(se <= -THRESHOLD, "down", "weak")
)

# Save gene-level classifications.
gene_file = OUT / "gene_level_core_residual_classifications.csv"
df.to_csv(gene_file, index=False)

# Counts and percentages for every infection-treatment pair.
summary = (
    df.groupby(
        ["infection", "inflammatory_treatment", "classification"]
    )
    .size()
    .unstack(fill_value=0)
)

all_categories = [
    "core_same_direction",
    "opposing_residual",
    "infection_dominant_residual",
    "treatment_dominant",
    "weak_in_both",
]
for category in all_categories:
    if category not in summary.columns:
        summary[category] = 0

summary = summary[all_categories].reset_index()
summary["total_genes"] = summary[all_categories].sum(axis=1)

for category in all_categories:
    summary[category + "_percent"] = (
        100 * summary[category] / summary["total_genes"]
    )

summary.to_csv(OUT / "core_residual_summary.csv", index=False)

# A compact table showing same-direction core percentage.
core_table = summary.pivot(
    index="infection",
    columns="inflammatory_treatment",
    values="core_same_direction_percent"
)
core_table.to_csv(OUT / "core_percent_by_infection_and_treatment.csv")

# Heatmap: percentage of genes classified as same-direction core.
plot_data = core_table.sort_index()
fig_width = max(9, 1.2 * len(plot_data.columns))
fig_height = max(4, 0.65 * len(plot_data.index) + 2)
fig, ax = plt.subplots(figsize=(fig_width, fig_height))

image = ax.imshow(
    plot_data.to_numpy(dtype=float),
    aspect="auto",
    vmin=0,
    vmax=100,
    cmap="viridis"
)
ax.set_xticks(range(len(plot_data.columns)))
ax.set_xticklabels(plot_data.columns, rotation=45, ha="right")
ax.set_yticks(range(len(plot_data.index)))
ax.set_yticklabels(plot_data.index)
ax.set_title("Same-direction core: percentage of genes (effect threshold = 0.5)")
ax.set_xlabel("Inflammatory treatment")
ax.set_ylabel("Bacterial infection")

for r in range(plot_data.shape[0]):
    for c in range(plot_data.shape[1]):
        value = plot_data.iloc[r, c]
        if pd.notna(value):
            ax.text(c, r, f"{value:.1f}", ha="center", va="center",
                    color="white" if value < 55 else "black", fontsize=8)

fig.colorbar(image, ax=ax, label="Core genes (%)")
fig.tight_layout()
fig.savefig(OUT / "core_percentage_heatmap.png", dpi=300)
plt.close(fig)

# Stacked bar chart of classification percentages for each pair.
plot_summary = summary.copy()
plot_summary["pair"] = (
    plot_summary["infection"] + " | " +
    plot_summary["inflammatory_treatment"]
)
percent_cols = [c + "_percent" for c in all_categories]

fig, ax = plt.subplots(figsize=(15, 7))
bottom = np.zeros(len(plot_summary))
for category, col in zip(all_categories, percent_cols):
    values = plot_summary[col].to_numpy()
    ax.bar(plot_summary["pair"], values, bottom=bottom, label=category)
    bottom += values

ax.set_ylabel("Genes (%)")
ax.set_ylim(0, 100)
ax.set_title("Core–residual composition by infection and treatment")
ax.tick_params(axis="x", labelrotation=90)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "core_residual_composition.png", dpi=300)
plt.close(fig)

print("\nAnalysis complete.")
print(f"Input rows analysed: {len(df):,}")
print(f"Unique infections: {df['infection'].nunique()}")
print(f"Unique treatments: {df['inflammatory_treatment'].nunique()}")
print(f"Output folder: {OUT}")
print("\nCore percentage by infection and treatment:")
print(core_table.round(1).to_string())
print("\nSummary saved to:", OUT / "core_residual_summary.csv")
