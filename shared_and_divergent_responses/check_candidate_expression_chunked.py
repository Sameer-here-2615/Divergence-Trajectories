
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(".")
EXPR = ROOT / "expr_matrix_qc_filtered.parquet"
META = ROOT / "cell_meta_qc_filtered.csv"
MAPPING = (
    ROOT / "stress_dataset_gse100382"
    / "infection_stress_comparison"
    / "ensembl_to_symbol_mapping.csv"
)

CANDIDATES = [
    "ACOT4", "CD2", "CD247", "CD3D",
    "CYB5D1", "GABBR1", "GZMA", "TUT1"
]
BATCH_SIZE = 250

print("Loading metadata and gene mapping...")
meta = pd.read_csv(META).set_index("H1")
mapping = pd.read_csv(MAPPING)

# Normalize Ensembl IDs in case they have version suffixes.
mapping["ensembl_clean"] = (
    mapping["ensembl"].astype(str).str.split(".").str[0]
)
mapping["symbol"] = mapping["symbol"].astype(str)

symbol_to_ids = {
    symbol: set(group["ensembl_clean"])
    for symbol, group in mapping.groupby("symbol")
}

parquet = pq.ParquetFile(EXPR)
fields = parquet.schema.names
cell_columns = [
    name for name in fields if name != "__index_level_0__"
]

# Match matrix cells to metadata.
cells = [c for c in cell_columns if c in meta.index]
if not cells:
    raise RuntimeError(
        "No cell IDs matched. Check the H1 metadata IDs "
        "against the Parquet column names."
    )

print("Matched cells:", len(cells), "of", len(cell_columns))

# Find Ensembl IDs for the eight symbols.
candidate_ids = {}
for symbol in CANDIDATES:
    ids = symbol_to_ids.get(symbol, set())
    candidate_ids[symbol] = ids

print("\nCandidate mapping:")
for symbol, ids in candidate_ids.items():
    print(symbol, "->", sorted(ids) if ids else "NOT FOUND")

wanted_ids = set().union(*candidate_ids.values())
found_ids = set()

results = []

print("\nReading cell columns in batches...")
for start in range(0, len(cells), BATCH_SIZE):
    batch = cells[start:start + BATCH_SIZE]
    table = parquet.read(columns=batch + ["__index_level_0__"])
    df = table.to_pandas()
    df = df.set_index("__index_level_0__")
    df.index = df.index.astype(str).str.split(".").str[0]

    available_ids = wanted_ids.intersection(df.index)
    found_ids.update(available_ids)

    if available_ids:
        # Only retain candidate-gene rows from this batch.
        sub = df.loc[df.index.isin(available_ids), batch]

        for symbol, ids in candidate_ids.items():
            gene_rows = [g for g in ids if g in sub.index]
            if not gene_rows:
                continue

            # If multiple Ensembl IDs map to a symbol, report each
            # separately so they are not silently combined.
            for gene_id in gene_rows:
                values = pd.to_numeric(
                    sub.loc[gene_id], errors="coerce"
                )
                values.index.name = "H1"
                joined = pd.DataFrame(
                    {"expression": values}
                ).join(meta[["pathogen", "timepoint_h"]], how="inner")

                stats = joined.groupby(
                    ["pathogen", "timepoint_h"],
                    dropna=False
                )["expression"].agg(
                    cells="count",
                    mean_expression="mean",
                    expressing_cells=lambda x: (x > 0).sum(),
                    fraction_expressing=lambda x: (x > 0).mean()
                ).reset_index()

                stats["symbol"] = symbol
                stats["ensembl"] = gene_id
                results.append(stats)

    del table, df
    if start % (BATCH_SIZE * 10) == 0:
        print(f"Processed {min(start + BATCH_SIZE, len(cells))}"
              f" / {len(cells)} cells")

if not results:
    raise RuntimeError(
        "No candidate genes were extracted. Check the gene mapping "
        "and Ensembl IDs before proceeding."
    )

output = pd.concat(results, ignore_index=True)
output.to_csv("candidate_gene_cell_expression_summary.csv", index=False)

print("\nGenes found in matrix:")
for symbol, ids in candidate_ids.items():
    found = sorted(ids.intersection(found_ids))
    print(symbol, "->", found if found else "NOT FOUND IN MATRIX")

print("\nSaved: candidate_gene_cell_expression_summary.csv")
print(output.head(20).to_string(index=False))
