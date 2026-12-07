
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE = Path(
    r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories"
)

EXPR_FILE = BASE / "expr_matrix_qc_filtered.parquet"
META_FILE = BASE / "cell_meta_qc_filtered.csv"
MAP_FILE = (
    BASE / "stress_dataset_gse100382"
    / "infection_stress_comparison"
    / "ensembl_to_symbol_mapping.csv"
)

# New output names: existing files are not overwritten.
CELL_OUT = BASE / "qc_mito_ribo_audit_v2.csv"
SUMMARY_OUT = BASE / "qc_mito_ribo_summary_v2.csv"

CHUNK_SIZE = 250

for path in (EXPR_FILE, META_FILE, MAP_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

for path in (CELL_OUT, SUMMARY_OUT):
    if path.exists():
        raise FileExistsError(
            f"{path.name} already exists. Rename the output "
            "paths in this script before running; nothing was overwritten."
        )

# --------------------------------------------------
# Read metadata and gene-symbol mapping
# --------------------------------------------------
meta = pd.read_csv(META_FILE).reset_index(drop=True)
mapping = pd.read_csv(MAP_FILE)

required_mapping_cols = {"ensembl", "symbol"}
if not required_mapping_cols.issubset(mapping.columns):
    raise ValueError(
        f"Mapping file must contain {required_mapping_cols}. "
        f"Found: {mapping.columns.tolist()}"
    )

mapping["ensembl"] = (
    mapping["ensembl"].astype(str).str.replace(r"\.\d+$", "", regex=True)
)
mapping["symbol"] = mapping["symbol"].astype(str).str.upper()

# --------------------------------------------------
# Inspect the Parquet structure
# --------------------------------------------------
parquet = pq.ParquetFile(EXPR_FILE)
schema_names = parquet.schema.names

index_candidates = [
    name for name in schema_names
    if name == "__index_level_0__"
]

if not index_candidates:
    raise ValueError(
        "Could not find the expected Ensembl-ID index column "
        "'__index_level_0__'. Stop here and inspect the Parquet schema."
    )

index_col = index_candidates[0]
cell_columns = [name for name in schema_names if name != index_col]

print("Parquet dimensions:", parquet.metadata.num_rows, "genes x",
      len(cell_columns), "cell columns")
print("Metadata rows:", len(meta))
print("Metadata columns:", meta.columns.tolist())

if len(cell_columns) != len(meta):
    raise ValueError(
        "Number of expression-matrix cell columns does not match "
        "metadata rows. No QC calculations were performed."
    )

# --------------------------------------------------
# Read gene IDs and map them to symbols
# --------------------------------------------------
first_block = pd.read_parquet(
    EXPR_FILE, columns=[cell_columns[0]]
)
gene_ids = pd.Index(first_block.index).astype(str)
gene_ids_clean = gene_ids.str.replace(r"\.\d+$", "", regex=True)

if len(gene_ids_clean) != parquet.metadata.num_rows:
    raise ValueError("Gene-ID count does not match matrix row count.")

symbols = pd.Series(gene_ids_clean, index=gene_ids_clean).map(
    mapping.drop_duplicates("ensembl").set_index("ensembl")["symbol"]
)

# Mitochondrial and ribosomal gene definitions.
mito_mask = symbols.str.startswith("MT-", na=False).to_numpy()
ribo_mask = symbols.str.startswith(("RPL", "RPS"), na=False).to_numpy()

print("Genes matched to symbols:", int(symbols.notna().sum()))
print("Mitochondrial genes detected:", int(mito_mask.sum()))
print("Ribosomal genes detected:", int(ribo_mask.sum()))

if mito_mask.sum() == 0:
    raise ValueError("No mitochondrial genes identified; stop and check mapping.")
if ribo_mask.sum() == 0:
    raise ValueError("No ribosomal genes identified; stop and check mapping.")

# --------------------------------------------------
# Calculate per-cell QC in chunks
# Matrix orientation: genes in rows, cells in columns.
# --------------------------------------------------
results = []

for start in range(0, len(cell_columns), CHUNK_SIZE):
    cols = cell_columns[start:start + CHUNK_SIZE]
    block = pd.read_parquet(EXPR_FILE, columns=cols)

    if not block.index.astype(str).equals(pd.Index(gene_ids).astype(str)):
        raise ValueError("Gene order changed between chunks.")

    values = block.to_numpy(dtype=np.float64, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("Expression matrix contains NaN or infinite values.")
    if (values < 0).any():
        raise ValueError(
            "Negative expression values detected. These metrics require "
            "a suitable nonnegative expression matrix."
        )

    total = values.sum(axis=0)
    detected = (values > 0).sum(axis=0)
    mito = values[mito_mask, :].sum(axis=0)
    ribo = values[ribo_mask, :].sum(axis=0)

    mito_pct = np.divide(
        mito * 100, total, out=np.zeros_like(mito), where=total > 0
    )
    ribo_pct = np.divide(
        ribo * 100, total, out=np.zeros_like(ribo), where=total > 0
    )

    results.append(pd.DataFrame({
        "cell_column": cols,
        "total_counts": total,
        "detected_genes": detected,
        "mitochondrial_pct": mito_pct,
        "ribosomal_pct": ribo_pct,
    }))

    print(f"Processed {min(start + len(cols), len(cell_columns))}"
          f" / {len(cell_columns)} cells")

qc = pd.concat(results, ignore_index=True)

# Metadata order must correspond to expression-column order.
qc = pd.concat([meta, qc], axis=1)

qc.to_csv(CELL_OUT, index=False)

# --------------------------------------------------
# Summary by timepoint and condition
# --------------------------------------------------
group_cols = ["timepoint_h", "pathogen"]

summary = (
    qc.groupby(group_cols, dropna=False)
    .agg(
        cells=("cell_column", "size"),
        median_counts=("total_counts", "median"),
        median_detected_genes=("detected_genes", "median"),
        median_mito_pct=("mitochondrial_pct", "median"),
        median_ribo_pct=("ribosomal_pct", "median"),
        mean_mito_pct=("mitochondrial_pct", "mean"),
        mean_ribo_pct=("ribosomal_pct", "mean"),
    )
    .reset_index()
)

summary.to_csv(SUMMARY_OUT, index=False)

print("\n=== QC SUMMARY ===")
print(summary.round(3).to_string(index=False))
print("\nSaved cell-level results:", CELL_OUT)
print("Saved summary:", SUMMARY_OUT)
print(
    "\nIMPORTANT: percentages reflect the values stored in the matrix. "
    "Confirm that these are raw or otherwise suitable nonnegative counts "
    "before interpreting them as standard QC percentages."
)
