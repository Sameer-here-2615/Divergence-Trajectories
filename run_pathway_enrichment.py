
from pathlib import Path
import requests
import pandas as pd
import time

# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "inter_pathogen_core_residual"
OUT = FOLDER / "pathway_enrichment"
OUT.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = FOLDER / "inter_pathogen_gene_effect_matrix.csv"
SPLIT_FILE = FOLDER / "refined_split_threshold_0.5.csv"

API_URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"

# --------------------------------------------------
# Load files
# --------------------------------------------------
matrix = pd.read_csv(MATRIX_FILE)
split = pd.read_csv(SPLIT_FILE)

for df, filename in [(matrix, MATRIX_FILE), (split, SPLIT_FILE)]:
    if "symbol" not in df.columns:
        raise ValueError(f"'symbol' column missing in {filename.name}")

if "classification" not in split.columns:
    raise ValueError("No 'classification' column in split file.")

# Use the full set of genes available in the analysis
background = sorted(
    set(matrix["symbol"].dropna().astype(str).str.strip())
    - {""}
)

# Use the classifications already calculated at threshold 0.5
split["symbol"] = split["symbol"].astype(str).str.strip()

core_up = sorted(set(split.loc[
    split["classification"] == "consistent_core_up", "symbol"
]) & set(background))

core_down = sorted(set(split.loc[
    split["classification"] == "consistent_core_down", "symbol"
]) & set(background))

residual_categories = [
    "subset_response_1to2_pathogens",
    "mixed_residual_no_3_pathogen_core",
    "core_up_with_opposing_pathogen",
    "core_down_with_opposing_pathogen",
]

residual = sorted(set(split.loc[
    split["classification"].isin(residual_categories), "symbol"
]) & set(background))

gene_sets = {
    "shared_core_up": core_up,
    "shared_core_down": core_down,
    "residual_responses": residual,
}

print("Background genes:", len(background))
for name, genes in gene_sets.items():
    print(f"{name}: {len(genes)} genes")

# --------------------------------------------------
# Run g:Profiler enrichment
# --------------------------------------------------
sources = ["GO:BP", "REAC", "KEGG"]

def run_enrichment(name, genes):
    if len(genes) < 5:
        print(f"Skipping {name}: too few genes.")
        return

    
    payload = {
        "organism": "hsapiens",
        "query": genes,
        "sources": sources,
        "user_threshold": 0.05,
        "significance_threshold_method": "g_SCS",
        "domain_scope": "custom",
        "background": background,
        "all_results": False,
        "ordered": False,
        "no_evidences": False,
    }


    print(f"\nQuerying g:Profiler for {name}...")

    response = requests.post(
        API_URL,
        json=payload,
        timeout=120,
    )
    if not response.ok:
        print("Server response:", response.text)
        response.raise_for_status()
    result = response.json()

    rows = result.get("result", [])
    output_file = OUT / f"{name}_enrichment.csv"

    if not rows:
        pd.DataFrame().to_csv(output_file, index=False)
        print("No significant terms returned.")
        print("Saved empty result:", output_file.name)
        return

    df = pd.DataFrame(rows)

    # Make the most useful columns easier to inspect
    preferred = [
        "source", "native", "name", "p_value",
        "term_size", "query_size", "intersection_size",
        "precision", "recall", "intersection"
    ]
    columns = [c for c in preferred if c in df.columns]
    df = df[columns + [c for c in df.columns if c not in columns]]

    df.to_csv(output_file, index=False)
    print(f"Significant terms: {len(df)}")
    print("Saved:", output_file.name)

    if "p_value" in df.columns:
        print("\nTop 15 terms:")
        display_cols = [
            c for c in
            ["source", "name", "p_value", "intersection_size", "intersection"]
            if c in df.columns
        ]
        print(df.sort_values("p_value")[display_cols].head(15).to_string(index=False))

for i, (name, genes) in enumerate(gene_sets.items()):
    try:
        run_enrichment(name, genes)
    except Exception as e:
        print(f"\nERROR for {name}: {e}")
        print("Check your internet connection and try this group again.")
    if i < len(gene_sets) - 1:
        time.sleep(2)

print("\nFinished. Results folder:")
print(OUT)
