
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import mygene

ROOT = Path(__file__).resolve().parent.parent
INFECTION_DIR = ROOT / "pseudobulk" / "deseq2_results_4h_filtered"
STRESS_DIR = Path(__file__).resolve().parent / "stress_response_results"
OUT_DIR = Path(__file__).resolve().parent / "infection_stress_comparison"
OUT_DIR.mkdir(exist_ok=True)

infection_files = {
    "E_faecalis": "Enterococcus_faecalis_vs_Unexposed.csv",
    "GBS": "GBS_vs_Unexposed.csv",
    "Listeria": "Listeria_monocytogenes_vs_Unexposed.csv",
    "Salmonella": "Salmonella_enterica_vs_Unexposed.csv",
    "Shigella": "Shigella_flexneri_vs_Unexposed.csv",
    "S_aureus": "Staphylococcus_aureus_vs_Unexposed.csv",
}

stress_files = {
    "TNF": "TNF_vs_control.csv",
    "LPS": "LPS_vs_control.csv",
    "TNF_LPS": "TNF_LPS_vs_control.csv",
    "IFNa": "IFNa_vs_control.csv",
    "IFNa_LPS": "IFNa_LPS_vs_control.csv",
    "IFNa_TNF": "IFNa_TNF_vs_control.csv",
    "IFNa_TNF_LPS": "IFNa_TNF_LPS_vs_control.csv",
}


def load_infection(path):
    df = pd.read_csv(path)

    # PyDESeq2 output may store gene IDs in an unnamed first column.
    possible = [
        c for c in df.columns
        if str(c).lower() in {"gene", "gene_id", "ensg", "unnamed: 0"}
    ]
    gene_col = possible[0] if possible else df.columns[0]

    if "log2FoldChange" not in df.columns:
        raise ValueError(
            f"Cannot find log2FoldChange in {path.name}. "
            f"Columns: {df.columns.tolist()}"
        )

    result = pd.DataFrame({
        "ensembl": df[gene_col].astype(str).str.split(".").str[0],
        "infection_effect": pd.to_numeric(
            df["log2FoldChange"], errors="coerce"
        )
    })

    result = result.dropna()
    result = result[
        result["ensembl"].str.startswith("ENSG")
    ].copy()

    return result


def load_stress(path):
    df = pd.read_csv(path)

    required = {"gene", "mean_log2_difference"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Unexpected columns in {path.name}: {df.columns.tolist()}"
        )

    result = pd.DataFrame({
        "symbol": df["gene"].astype(str).str.upper().str.strip(),
        "stress_effect": pd.to_numeric(
            df["mean_log2_difference"], errors="coerce"
        )
    })

    result = result.dropna()
    result = result[result["symbol"] != ""]
    result = result[result["symbol"] != "NAN"]

    # If a symbol occurs more than once, retain the largest absolute effect.
    result["abs_effect"] = result["stress_effect"].abs()
    result = (
        result.sort_values("abs_effect")
        .drop_duplicates("symbol", keep="last")
        .drop(columns="abs_effect")
    )

    return result


# Load infection result files
infection_data = {
    name: load_infection(INFECTION_DIR / filename)
    for name, filename in infection_files.items()
}

# Map Ensembl gene IDs to human gene symbols.
all_ids = sorted(set(
    gene_id
    for df in infection_data.values()
    for gene_id in df["ensembl"]
))

print(f"Mapping {len(all_ids)} unique Ensembl IDs to gene symbols...")
mg = mygene.MyGeneInfo()
mapping = mg.querymany(
    all_ids,
    scopes="ensembl.gene",
    fields="symbol",
    species="human",
    as_dataframe=True,
    verbose=False
)

mapping = mapping.reset_index()

# The query column contains the original Ensembl ID.
mapping = mapping.rename(columns={"query": "ensembl"})
mapping["symbol"] = mapping["symbol"].astype("string")
mapping = mapping.dropna(subset=["symbol"])
mapping["symbol"] = mapping["symbol"].str.upper().str.strip()
mapping = mapping[
    (mapping["symbol"] != "") &
    (mapping["symbol"] != "NAN")
]

mapping = mapping[["ensembl", "symbol"]].drop_duplicates()
mapping.to_csv(OUT_DIR / "ensembl_to_symbol_mapping.csv", index=False)

# Build infection effects using mapped symbols.
infection_symbols = {}
for name, df in infection_data.items():
    merged = df.merge(mapping, on="ensembl", how="inner")
    merged = merged.dropna(subset=["infection_effect"])

    # Avoid double-counting symbols mapped from multiple Ensembl IDs.
    merged["abs_effect"] = merged["infection_effect"].abs()
    merged = (
        merged.sort_values("abs_effect")
        .drop_duplicates("symbol", keep="last")
        .drop(columns="abs_effect")
    )

    infection_symbols[name] = merged[["symbol", "infection_effect"]]

# Load inflammatory response effects.
stress_data = {
    name: load_stress(STRESS_DIR / filename)
    for name, filename in stress_files.items()
}

comparison_rows = []
detail_tables = []

for infection_name, infection_df in infection_symbols.items():
    for stress_name, stress_df in stress_data.items():
        joined = infection_df.merge(stress_df, on="symbol", how="inner")
        joined = joined.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["infection_effect", "stress_effect"]
        )

        if len(joined) < 20:
            print(
                f"WARNING: Only {len(joined)} shared genes for "
                f"{infection_name} vs {stress_name}"
            )
            continue

        rho, p_value = spearmanr(
            joined["infection_effect"],
            joined["stress_effect"]
        )

        # Direction agreement across all shared genes.
        same_direction = (
            np.sign(joined["infection_effect"]) ==
            np.sign(joined["stress_effect"])
        )

        # Also evaluate genes with nontrivial effects in both datasets.
        meaningful = (
            (joined["infection_effect"].abs() >= 0.5) &
            (joined["stress_effect"].abs() >= 0.5)
        )

        if meaningful.sum() > 0:
            meaningful_agreement = (
                np.sign(joined.loc[meaningful, "infection_effect"]) ==
                np.sign(joined.loc[meaningful, "stress_effect"])
            ).mean() * 100
        else:
            meaningful_agreement = np.nan

        comparison_rows.append({
            "infection": infection_name,
            "inflammatory_treatment": stress_name,
            "shared_genes": len(joined),
            "spearman_rho": rho,
            "correlation_p_value": p_value,
            "direction_agreement_percent": same_direction.mean() * 100,
            "genes_with_abs_effect_ge_0.5_in_both": int(meaningful.sum()),
            "direction_agreement_meaningful_percent": meaningful_agreement
        })

        joined["infection"] = infection_name
        joined["inflammatory_treatment"] = stress_name
        detail_tables.append(joined)

summary = pd.DataFrame(comparison_rows)
summary.to_csv(OUT_DIR / "infection_stress_comparison_summary.csv", index=False)

if detail_tables:
    pd.concat(detail_tables, ignore_index=True).to_csv(
        OUT_DIR / "infection_stress_gene_level_effects.csv",
        index=False
    )

print("\n=== INFECTION VS INFLAMMATORY RESPONSE ===")
if not summary.empty:
    print(
        summary.sort_values(
            "spearman_rho", ascending=False
        ).to_string(index=False)
    )
else:
    print("No comparisons completed. Check gene IDs and input columns.")

print(f"\nMapped Ensembl IDs: {mapping['ensembl'].nunique()}")
print(f"Results saved to: {OUT_DIR}")
