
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
OUT_DIR = BASE / "deseq2_results_4h"
OUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# Load counts and metadata
# --------------------------------------------------
counts = pd.read_csv(COUNTS_FILE, index_col=0)
metadata = pd.read_csv(META_FILE, index_col=0)

print("Counts shape:", counts.shape)
print("Metadata shape:", metadata.shape)
print("Metadata columns:", metadata.columns.tolist())

# Counts should have genes as rows and samples as columns.
# PyDESeq2 expects samples as rows and genes as columns.
# Align metadata to the count matrix sample IDs.
if not counts.columns.is_unique:
    raise ValueError("Duplicate sample IDs in counts columns.")

if not metadata.index.is_unique:
    raise ValueError("Duplicate sample IDs in metadata index.")

missing_metadata = counts.columns.difference(metadata.index)
missing_counts = metadata.index.difference(counts.columns)

if len(missing_metadata) or len(missing_counts):
    raise ValueError(
        f"Sample mismatch.\n"
        f"Missing metadata for: {missing_metadata.tolist()}\n"
        f"Missing counts for: {missing_counts.tolist()}"
    )

metadata = metadata.loc[counts.columns].copy()
counts = counts.T

# --------------------------------------------------
# Validate count data and design
# --------------------------------------------------
if (counts.to_numpy() < 0).any():
    raise ValueError("Negative counts found.")

if not (counts.to_numpy() == counts.to_numpy().astype("int64")).all():
    raise ValueError("Counts are not integers.")

required = {"donor", "pathogen"}
if not required.issubset(metadata.columns):
    raise ValueError(
        f"Metadata must contain {required}. "
        f"Found: {metadata.columns.tolist()}"
    )

metadata["donor"] = metadata["donor"].astype(str)
metadata["pathogen"] = metadata["pathogen"].astype(str)

if metadata["pathogen"].nunique() != 7:
    raise ValueError(
        "Expected seven conditions in the 4-hour subset. "
        f"Found: {metadata['pathogen'].value_counts().to_dict()}"
    )

if metadata.groupby("donor")["pathogen"].nunique().min() != 7:
    raise ValueError("At least one donor is missing a condition.")

# Remove genes with zero counts in every sample.
counts = counts.loc[:, counts.sum(axis=0) > 0]

# PyDESeq2 expects integer count values.
counts = counts.astype("int64")

print("\nSamples:", counts.shape[0])
print("Genes retained:", counts.shape[1])
print("\nConditions:")
print(metadata["pathogen"].value_counts())
print("\nDonors:", metadata["donor"].nunique())

# --------------------------------------------------
# Fit the donor-adjusted model
# --------------------------------------------------
dds = DeseqDataSet(
    counts=counts,
    metadata=metadata,
    design="~ donor + pathogen",
    refit_cooks=True,
    n_cpus=4,
)

dds.deseq2()

# Save normalized counts for downstream inspection.
normalized = pd.DataFrame(
    dds.layers["normed_counts"],
    index=counts.index,
    columns=counts.columns,
)
normalized.to_csv(OUT_DIR / "normalized_counts.csv.gz", compression="gzip")

# --------------------------------------------------
# Compare each pathogen against Unexposed
# --------------------------------------------------
conditions = sorted(metadata["pathogen"].unique())
if "Unexposed" not in conditions:
    raise ValueError(
        f"'Unexposed' not found. Conditions: {conditions}"
    )

for condition in conditions:
    if condition == "Unexposed":
        continue

    print(f"\nAnalyzing: {condition} vs Unexposed")

    stats = DeseqStats(
        dds,
        contrast=["pathogen", condition, "Unexposed"],
        n_cpus=4,
    )
    stats.summary()

    result = stats.results_df.copy()
    result.index.name = "gene"
    result = result.sort_values("padj", na_position="last")

    safe_name = condition.replace("/", "_").replace(" ", "_")
    out_file = OUT_DIR / f"{safe_name}_vs_Unexposed.csv"
    result.to_csv(out_file)

    n_sig = (
        (result["padj"] < 0.05)
        & (result["log2FoldChange"].abs() >= 1)
    ).sum()

    print("Saved:", out_file.name)
    print("Genes with padj < 0.05 and |log2FC| >= 1:", int(n_sig))

print("\nAll six comparisons completed.")
print("Results folder:", OUT_DIR)
