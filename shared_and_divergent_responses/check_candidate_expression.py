from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXPR = ROOT / "expr_matrix_qc_filtered.parquet"
META = ROOT / "cell_meta_qc_filtered.csv"

genes = [
    "ACOT4", "CD2", "CD247", "CD3D",
    "CYB5D1", "GABBR1", "GZMA", "TUT1"
]

meta = pd.read_csv(META)
meta = meta.rename(columns={meta.columns[0]: "cell_id"})
meta["cell_id"] = meta["cell_id"].astype(str)

expr = pd.read_parquet(EXPR)
expr.index = expr.index.astype(str)
expr.columns = expr.columns.astype(str)

print("Expression matrix shape:", expr.shape)
print("Metadata rows:", len(meta))
print("Example expression row names:", expr.index[:5].tolist())

present = [g for g in genes if g in expr.index]

if not present:
    print("\nCandidate gene symbols were not found in the expression matrix.")
    print("The rows may use Ensembl IDs. We will need to map them first.")
    raise SystemExit

print("Candidate genes found:", present)

meta = meta.set_index("cell_id").reindex(expr.columns)
meta["pathogen"] = meta["pathogen"].fillna("Unknown")

records = []
for pathogen, cell_ids in meta.groupby("pathogen", sort=True).groups.items():
    cell_ids = list(cell_ids)
    block = expr.loc[present, cell_ids]

    for gene in present:
        values = pd.to_numeric(block.loc[gene], errors="coerce").dropna()
        records.append({
            "pathogen": pathogen,
            "gene": gene,
            "cells": len(values),
            "pct_nonzero": round(100 * (values > 0).mean(), 2),
            "mean_expression": round(values.mean(), 4)
        })

out = pd.DataFrame(records)
dest = ROOT / "candidate_expression_by_pathogen.csv"
out.to_csv(dest, index=False)

print("\nExpression by pathogen:")
print(out.to_string(index=False))
print("\nSaved results to:", dest)
