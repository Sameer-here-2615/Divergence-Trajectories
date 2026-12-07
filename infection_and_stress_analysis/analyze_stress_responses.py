
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

BASE = Path(__file__).resolve().parent
INPUT = BASE / "GSE100382_RNAseq_gene_expression.txt.gz"
OUT = BASE / "stress_response_results"
OUT.mkdir(exist_ok=True)

# Load expression matrix
df = pd.read_csv(INPUT, sep="\t", compression="gzip")
df = df.set_index("GENE")

# Convert to numeric and log-transform.
# These are processed expression estimates, not raw counts.
expr = df.apply(pd.to_numeric, errors="coerce")
if expr.isna().any().any():
    raise ValueError("Missing or non-numeric expression values found.")
if (expr < 0).any().any():
    raise ValueError("Negative expression values found.")

log_expr = np.log2(expr + 1)

# Each treatment compared with the untreated N replicates.
groups = {
    "TNF": ["T", "T2", "T3"],
    "LPS": ["L", "L2", "L3"],
    "TNF_LPS": ["TL", "TL2", "TL3"],
    "IFNa": ["IFN_N", "IFN_N2", "IFN_N3"],
    "IFNa_LPS": ["IFN_L", "IFN_L2", "IFN_L3"],
    "IFNa_TNF": ["IFN_T", "IFN_T2", "IFN_T3"],
    "IFNa_TNF_LPS": ["IFN_TL", "IFN_TL2", "IFN_TL3"],
}

control_cols = ["N", "N2", "N3"]
control = log_expr[control_cols]

def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.isfinite(p)

    pv = p[valid]
    if len(pv) == 0:
        return result

    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    restored = np.empty(n)
    restored[order] = adjusted
    result[valid] = restored
    return result

summary = []

for condition, samples in groups.items():
    treatment = log_expr[samples]

    # Difference in mean log2(expression + 1).
    # This is an exploratory effect size, not a raw-count DESeq2 LFC.
    effect = treatment.mean(axis=1) - control.mean(axis=1)

    _, p_values = ttest_ind(
        treatment.to_numpy(),
        control.to_numpy(),
        axis=1,
        equal_var=False
    )

    result = pd.DataFrame({
        "gene": log_expr.index,
        "mean_log2_difference": effect.to_numpy(),
        "p_value": p_values
    })

    result["padj"] = benjamini_hochberg(result["p_value"])
    result["direction"] = np.where(
        result["mean_log2_difference"] > 0, "up", "down"
    )

    result = result.sort_values("padj", na_position="last")
    result.to_csv(
        OUT / f"{condition}_vs_control.csv",
        index=False
    )

    significant = (
        (result["padj"] < 0.05)
        & (result["mean_log2_difference"].abs() >= 1)
    )

    summary.append({
        "condition": condition,
        "genes_tested": len(result),
        "FDR_significant_and_abs_effect_ge_1": int(significant.sum()),
        "up": int((
            significant & (result["mean_log2_difference"] > 0)
        ).sum()),
        "down": int((
            significant & (result["mean_log2_difference"] < 0)
        ).sum())
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT / "stress_response_summary.csv", index=False)

print("\n=== STRESS RESPONSE SUMMARY ===")
print(summary_df.to_string(index=False))
print(f"\nResults saved to: {OUT}")


