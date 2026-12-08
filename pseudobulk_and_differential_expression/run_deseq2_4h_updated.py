
from pathlib import Path
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE = Path(__file__).resolve().parent
COUNTS_FILE = BASE / "pseudobulk_counts_4h.csv.gz"
META_FILE = BASE / "pseudobulk_metadata_4h.csv"
OUT_DIR = BASE / "deseq2_results_4h_filtered"
OUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# Load data
# --------------------------------------------------
counts = pd.read_csv(COUNTS_FILE, index_col=0)
metadata = pd.read_csv(META_FILE, index_col=0)

print("Original counts shape:", counts.shape)
print("Metadata shape:", metadata.shape)

if not counts.columns.is_unique or not metadata.index.is_unique:
    raise ValueError("Duplicate sample IDs detected.")

if set(counts.columns) != set(metadata.index):
    raise ValueError("Count and metadata sample IDs do not match.")

metadata = metadata.loc[counts.columns].copy()
counts = counts.T

# --------------------------------------------------
# Validate counts and metadata
# --------------------------------------------------
required = {"donor", "pathogen"}
if not required.issubset(metadata.columns):
    raise ValueError(f"Missing metadata columns: {required - set(metadata.columns)}")

if (counts.to_numpy() < 0).any():
    raise ValueError("Negative counts detected.")

if not (counts.to_numpy() == counts.to_numpy().astype("int64")).all():
    raise ValueError("Counts must be integers.")

counts = counts.astype("int64")
metadata["donor"] = metadata["donor"].astype(str)
metadata["pathogen"] = metadata["pathogen"].astype(str)

if metadata["pathogen"].nunique() != 7:
    raise ValueError("Expected seven conditions.")

if metadata.groupby("donor")["pathogen"].nunique().min() != 7:
    raise ValueError("At least one donor is missing a condition.")

print("\nSamples:", len(metadata))
print("Donors:", metadata["donor"].nunique())
print("\nSamples per condition:")
print(metadata["pathogen"].value_counts().sort_index())

# --------------------------------------------------
# Filter weakly expressed genes
# Keep genes with >=10 counts in >=10 samples
# --------------------------------------------------
print("\nGenes before filtering:", counts.shape[1])

keep = (counts >= 10).sum(axis=0) >= 10
counts = counts.loc[:, keep].copy()

print("Genes after filtering:", counts.shape[1])

# --------------------------------------------------
# Fit donor-adjusted model
# --------------------------------------------------
dds = DeseqDataSet(
    counts=counts,
    metadata=metadata,
    design="~ donor + pathogen",
    refit_cooks=True,
    n_cpus=4,
)

dds.deseq2()

# Save normalized counts
normalized = pd.DataFrame(
    dds.layers["normed_counts"],
    index=counts.index,
    columns=counts.columns,
)
normalized.to_csv(
    OUT_DIR / "normalized_counts.csv.gz",
    compression="gzip",
)

# --------------------------------------------------
# Differential expression: each pathogen vs Unexposed
# --------------------------------------------------
conditions = sorted(metadata["pathogen"].unique())

if "Unexposed" not in conditions:
    raise ValueError(f"Unexposed missing. Found: {conditions}")

summary = []

for condition in conditions:
    if condition == "Unexposed":
        continue

    print(f"\nAnalyzing {condition} vs Unexposed")

    stats = DeseqStats(
        dds,
        contrast=["pathogen", condition, "Unexposed"],
        n_cpus=4,
    )
    stats.summary()

    result = stats.results_df.copy()
    result.index.name = "gene_id"

    safe_name = condition.replace("/", "_").replace(" ", "_")
    result.to_csv(OUT_DIR / f"{safe_name}_vs_Unexposed.csv")

    significant = (
        (result["padj"] < 0.05)
        & (result["log2FoldChange"].abs() >= 1)
    )

    n_sig = int(significant.sum())
    n_up = int(
        (
            significant
            & (result["log2FoldChange"] >= 1)
        ).sum()
    )
    n_down = int(
        (
            significant
            & (result["log2FoldChange"] <= -1)
        ).sum()
    )

    summary.append({
        "pathogen": condition,
        "genes_tested": len(result),
        "significant_FDR05_abs_log2FC_ge1": n_sig,
        "upregulated": n_up,
        "downregulated": n_down,
    })

    print("Significant genes:", n_sig)
    print("Upregulated:", n_up)
    print("Downregulated:", n_down)

# Save summary table
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT_DIR / "significant_gene_summary.csv", index=False)

print("\n=== FINAL SUMMARY ===")
print(summary_df.to_string(index=False))
print("\nResults saved to:", OUT_DIR)
