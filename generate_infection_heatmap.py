
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Your actual project folder
DATA_DIR = Path(
    r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha"
    r"\Divergence Trajectories\pseudobulk"
)

OUT_FILE = DATA_DIR / "infection_response_heatmap.png"

FILES = {
    "E. faecalis": "Enterococcus_faecalis_vs_Unexposed.csv",
    "GBS": "GBS_vs_Unexposed.csv",
    "Listeria": "Listeria_monocytogenes_vs_Unexposed.csv",
    "Salmonella": "Salmonella_enterica_vs_Unexposed.csv",
    "Shigella": "Shigella_flexneri_vs_Unexposed.csv",
    "S. aureus": "Staphylococcus_aureus_vs_Unexposed.csv",
}

def find_col(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None

results = {}
significant_genes = set()

for pathogen, filename in FILES.items():
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    print(f"\n{filename}")
    print("Columns:", list(df.columns))

    gene_col = find_col(
        df, ["gene_symbol", "symbol", "gene_name", "gene", "Gene"]
    )
    lfc_col = find_col(
        df, ["log2FoldChange", "log2fc", "log2_fc", "logFC"]
    )
    padj_col = find_col(
        df, ["padj", "adjusted_p_value", "FDR", "adj_p_value"]
    )

    # Many exported differential-expression tables store gene IDs
    # in the first unnamed column.
    if gene_col is None:
        first_col = df.columns[0]
        if str(first_col).lower().startswith("unnamed"):
            gene_col = first_col

    if gene_col is None or lfc_col is None:
        raise ValueError(
            f"Could not identify gene and fold-change columns in {filename}. "
            f"Please share the printed column names."
        )

    df[lfc_col] = pd.to_numeric(df[lfc_col], errors="coerce")
    df = df.dropna(subset=[gene_col, lfc_col]).copy()
    df[gene_col] = df[gene_col].astype(str)

    # If a gene occurs more than once, retain its most significant row.
    if padj_col is not None:
        df[padj_col] = pd.to_numeric(df[padj_col], errors="coerce")
        df["_rank"] = df[padj_col].fillna(float("inf"))
        df = df.sort_values("_rank").drop_duplicates(gene_col)
        significant_genes.update(
            df.loc[df[padj_col] < 0.05, gene_col].tolist()
        )
    else:
        df = df.drop_duplicates(gene_col)

    results[pathogen] = df.set_index(gene_col)[lfc_col]

# Combine all six comparisons by gene.
matrix = pd.DataFrame(results)
matrix = matrix.replace([float("inf"), -float("inf")], float("nan"))

# Prefer genes significant in at least one pathogen.
# Their fold changes are shown across all pathogens where measured.
if significant_genes:
    candidates = matrix.loc[
        matrix.index.intersection(significant_genes)
    ]
else:
    candidates = matrix

ranking = candidates.abs().mean(axis=1, skipna=True).dropna()
top_genes = ranking.nlargest(30).index
heatmap_data = matrix.loc[top_genes]

if heatmap_data.empty:
    raise ValueError("No usable genes found. Check the CSV column names.")

sns.set_theme(style="white", font_scale=0.9)

fig, ax = plt.subplots(figsize=(11, 10))

sns.heatmap(
    heatmap_data,
    cmap="vlag",
    center=0,
    vmin=-3,
    vmax=3,
    mask=heatmap_data.isna(),
    linewidths=0.25,
    linecolor="white",
    cbar_kws={
        "label": "log2 fold change vs unexposed control"
    },
    ax=ax,
)

ax.set_title(
    "Infection-Associated Gene Expression Across Six Pathogens",
    fontsize=15,
    pad=15,
)
ax.set_xlabel("Bacterial pathogen", fontsize=12)
ax.set_ylabel("Selected genes", fontsize=11)
ax.tick_params(axis="x", rotation=30)
ax.tick_params(axis="y", labelsize=7)

plt.tight_layout()
fig.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nHEATMAP CREATED")
print("Saved to:", OUT_FILE)
print("Genes displayed:", len(heatmap_data))
print("Pathogens displayed:", len(heatmap_data.columns))
