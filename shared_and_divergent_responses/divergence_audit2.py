from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")
PB = BASE / "pseudobulk"
ST = BASE / "stress_dataset_gse100382"

print("=== 1. DESIGN: donor x timepoint ===")
meta = pd.read_csv(PB / "pseudobulk_metadata.csv", index_col=0)
print(pd.crosstab(meta["donor"], meta["timepoint_h"]))
print("Donors with BOTH timepoints:", int((meta.groupby("donor")["timepoint_h"].nunique() > 1).sum()))

print("\n=== 2. STRESS DATA DIAGNOSTICS ===")
raw = pd.read_csv(ST / "GSE100382_RNAseq_gene_expression.txt.gz", sep="\t",
                  compression="gzip", index_col="GENE")
raw = raw.groupby(level=0).mean()
v = raw.to_numpy(float)
nz = v[v > 0]
print("shape:", raw.shape, "| min nonzero:", nz.min(), "| share zeros:", round((v == 0).mean(), 3),
      "| share equal to min nonzero:", round((v == nz.min()).mean(), 3))
groups = {
    "TNF": ["T", "T2", "T3"], "LPS": ["L", "L2", "L3"], "TNF_LPS": ["TL", "TL2", "TL3"],
    "IFNa": ["IFN_N", "IFN_N2", "IFN_N3"], "IFNa_LPS": ["IFN_L", "IFN_L2", "IFN_L3"],
    "IFNa_TNF": ["IFN_T", "IFN_T2", "IFN_T3"], "IFNa_TNF_LPS": ["IFN_TL", "IFN_TL2", "IFN_TL3"],
}
ctrl = ["N", "N2", "N3"]
for cond, cols in groups.items():
    res = pd.read_csv(ST / "stress_response_results" / f"{cond}_vs_control.csv").drop_duplicates("gene").set_index("gene")
    mt = raw.loc[res.index, cols].mean(axis=1)
    mc = raw.loc[res.index, ctrl].mean(axis=1)
    sig = (res["padj"] < 0.05) & (res["mean_log2_difference"].abs() >= 1)
    low = np.maximum(mt, mc) < 1
    print(f"{cond:13s} sig={int(sig.sum()):5d} | sig with both group means <1: {int((sig & low).sum()):5d} "
          f"| p==0 rows: {int((res['p_value'] == 0).sum()):5d} | p==0 with |effect|<1: "
          f"{int(((res['p_value'] == 0) & (res['mean_log2_difference'].abs() < 1)).sum()):5d}")

print("\n=== 3. RIBO / MITO FRACTION PER PSEUDOBULK PROFILE ===")
pb = pd.read_csv(PB / "pseudobulk_counts.csv.gz", index_col=0)
mp = pd.read_csv(ST / "infection_stress_comparison" / "ensembl_to_symbol_mapping.csv")
mp = mp.drop_duplicates("ensembl").set_index("ensembl")["symbol"]
ids = pd.Series(pb.index.astype(str), index=pb.index).str.split(".").str[0]
sym = ids.map(mp).fillna("")
mito = sym.str.startswith(("MT-", "MTRNR"))
ribo = sym.str.startswith(("RPL", "RPS"))
print("genes mapped:", int((sym != "").sum()), "of", len(sym), "| mito genes:", int(mito.sum()), "| ribo genes:", int(ribo.sum()))
tot = pb.sum()
frac = pd.DataFrame({"mito_frac": pb[mito.values].sum() / tot, "ribo_frac": pb[ribo.values].sum() / tot})
print(frac.describe().round(3).to_string())
print(frac.loc[[c for c in frac.index if c.startswith("A|4|")]].round(3).to_string())

print("\n=== 4. DONOR-ADJUSTED VARIANCE PARTITION (4h, top 2000 variable genes) ===")
norm = pd.read_csv(PB / "deseq2_results_4h_filtered" / "normalized_counts.csv.gz", index_col=0)
m4 = pd.read_csv(PB / "pseudobulk_metadata_4h.csv", index_col=0).loc[norm.index]
L = np.log2(norm + 1)

def partition(L, m, label):
    top = L.var(axis=0).sort_values(ascending=False).index[:2000]
    X = L[top].to_numpy(float)
    X = X - X.mean(axis=0)
    tot = (X ** 2).sum()
    d = m["donor"].to_numpy()
    p = m["pathogen"].to_numpy()
    ss_d = sum((d == k).sum() * (X[d == k].mean(axis=0) ** 2).sum() for k in np.unique(d))
    ss_p_unadj = sum((p == k).sum() * (X[p == k].mean(axis=0) ** 2).sum() for k in np.unique(p))
    R = X.copy()
    for k in np.unique(d):
        R[d == k] -= X[d == k].mean(axis=0)
    ss_p = sum((p == k).sum() * (R[p == k].mean(axis=0) ** 2).sum() for k in np.unique(p))
    print(f"{label}: n={len(m)} donors={m['donor'].nunique()} | donor {100*ss_d/tot:.1f}% | "
          f"pathogen (unadjusted) {100*ss_p_unadj/tot:.1f}% | pathogen (after donor) {100*ss_p/tot:.1f}% | "
          f"residual {100*(tot-ss_d-ss_p)/tot:.1f}%")

partition(L, m4, "all donors      ")
keep = m4["donor"] != "A"
partition(L[keep.values], m4[keep], "without donor A  ")
print("\nDone.")
