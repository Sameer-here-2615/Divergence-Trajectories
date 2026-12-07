"""
Create a publication/poster-ready bar chart of significant DE genes per pathogen.

Data: 4-hour human macrophage pseudobulk analysis.
Significance threshold: adjusted p-value < 0.05 and |log2 fold change| >= 1.

Run:
    pip install matplotlib
    python plot_significant_genes.py

Output:
    significant_genes_per_pathogen.png
"""

import matplotlib.pyplot as plt

# Final counts from the project's 4-hour differential-expression results.
pathogens = [
    "Shigella flexneri",
    "Listeria monocytogenes",
    "Salmonella enterica",
    "Group B Streptococcus (GBS)",
    "Enterococcus faecalis",
    "Staphylococcus aureus",
]
significant_genes = [2183, 1446, 1183, 1163, 923, 638]

# Wide layout and large text make the figure readable on a printed poster.
fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.bar(
    pathogens,
    significant_genes,
    width=0.68,
    edgecolor="black",
    linewidth=0.7,
)

ax.set_title(
    "Number of Significant Differentially Expressed Genes per Pathogen",
    fontsize=17,
    weight="bold",
    pad=18,
)
ax.set_ylabel("Number of significant genes", fontsize=13, labelpad=10)
ax.set_xlabel("Bacterial pathogen", fontsize=13, labelpad=12)

ax.set_ylim(0, max(significant_genes) * 1.16)
ax.tick_params(axis="x", labelsize=10, rotation=22)
ax.tick_params(axis="y", labelsize=11)
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
ax.set_axisbelow(True)

# Print the exact count above each bar.
for bar, value in zip(bars, significant_genes):
    ax.annotate(
        f"{value:,}",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12,
        weight="bold",
    )

fig.text(
    0.5,
    0.015,
    "4 h pseudobulk analysis | padj < 0.05 and |log2FC| ≥ 1",
    ha="center",
    fontsize=10,
)

plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(
    "significant_genes_per_pathogen.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()

print("Saved: significant_genes_per_pathogen.png")
