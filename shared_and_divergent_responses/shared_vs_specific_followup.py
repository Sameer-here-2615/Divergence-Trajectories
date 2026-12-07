from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

BASE = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")
INF_DIR = BASE / "pseudobulk" / "deseq2_results_4h_filtered"
ST = BASE / "stress_dataset_gse100382"
ST_DIR = ST / "stress_response_results"
MAP = ST / "infection_stress_comparison" / "ensembl_to_symbol_mapping.csv"
OUT = BASE / "shared_vs_specific"
(OUT / "gene_lists").mkdir(parents=True, exist_ok=True)

MIN_EXPR, TOPN = 1.0, 500
INF_FILES = {
    "E_faecalis": "Enterococcus_faecalis_vs_Unexposed.csv", "GBS": "GBS_vs_Unexposed.csv",
    "Listeria": "Listeria_monocytogenes_vs_Unexposed.csv", "Salmonella": "Salmonella_enterica_vs_Unexposed.csv",
    "Shigella": "Shigella_flexneri_vs_Unexposed.csv", "S_aureus": "Staphylococcus_aureus_vs_Unexposed.csv",
}
G = {
    "CTRL": ["N", "N2", "N3"], "TNF": ["T", "T2", "T3"], "LPS": ["L", "L2", "L3"],
    "TNF_LPS": ["TL", "TL2", "TL3"], "IFNa": ["IFN_N", "IFN_N2", "IFN_N3"],
    "IFNa_LPS": ["IFN_L", "IFN_L2", "IFN_L3"], "IFNa_TNF": ["IFN_T", "IFN_T2", "IFN_T3"],
    "IFNa_TNF_LPS": ["IFN_TL", "IFN_TL2", "IFN_TL3"],
}
CONDS = [c for c in G if c != "CTRL"]

raw = pd.read_csv(ST / "GSE100382_RNAseq_gene_expression.txt.gz", sep="\t", compression="gzip", index_col="GENE")
raw.index = raw.index.astype(str).str.upper().str.strip()
raw = raw.groupby(level=0).mean()
gm = pd.DataFrame({k: raw[v].mean(axis=1) for k, v in G.items()})
maxmean = gm.max(axis=1)

eff, padj = {}, {}
for c in CONDS:
    d = pd.read_csv(ST_DIR / f"{c}_vs_control.csv")
    d["gene"] = d["gene"].astype(str).str.upper().str.strip()
    d["abs"] = d["mean_log2_difference"].abs()
    d = d.sort_values("abs").drop_duplicates("gene", keep="last").set_index("gene")
    eff[c], padj[c] = d["mean_log2_difference"], d["padj"]
eff, padj = pd.DataFrame(eff), pd.DataFrame(padj)
stress_sig = ((padj < 0.05) & (eff.abs() >= 1)).fillna(False).astype(bool)

mp = pd.read_csv(MAP).drop_duplicates("ensembl").set_index("ensembl")["symbol"]

def load_inf(f):
    d = pd.read_csv(INF_DIR / f)
    d["symbol"] = d.iloc[:, 0].astype(str).str.split(".").str[0].map(mp)
    d = d.dropna(subset=["symbol", "log2FoldChange"]).copy()
    d["symbol"] = d["symbol"].astype(str).str.upper().str.strip()
    d["abs"] = d["log2FoldChange"].abs()
    return d.sort_values("abs").drop_duplicates("symbol", keep="last").set_index("symbol")

inf = {k: load_inf(f) for k, f in INF_FILES.items()}

print("=== A. WHAT 'not_measurable' REALLY CONTAINS (significant genes) ===")
rows, cand_sets = [], {}
for name, d in inf.items():
    sig = d[(d["padj"] < 0.05) & (d["log2FoldChange"].abs() >= 1)].copy()
    present = sig.index.isin(raw.index)
    mm = maxmean.reindex(sig.index)
    sig["stress_state"] = np.where(~present, "absent_from_stress_annotation",
                          np.where(mm < MIN_EXPR, "silent_in_all_stress", "expressed_in_stress"))
    sig["direction"] = np.where(sig["log2FoldChange"] > 0, "up", "down")
    for (s, dr), n in sig.groupby(["stress_state", "direction"]).size().items():
        rows.append({"pathogen": name, "stress_state": s, "direction": dr, "n": n})
    cand = sig[(sig["stress_state"] == "silent_in_all_stress") & (sig["direction"] == "up") & (sig["baseMean"] >= 50)]
    cand = cand.sort_values("log2FoldChange", ascending=False)
    cand[["log2FoldChange", "baseMean", "padj"]].to_csv(OUT / f"silent_in_stress_up_{name}.csv")
    cand_sets[name] = set(cand.index)
    if len(cand) >= 5:
        (OUT / "gene_lists" / f"SILENT_{name}_up.txt").write_text("\n".join(cand.index))
tab = pd.DataFrame(rows).pivot_table(index="pathogen", columns=["stress_state", "direction"], values="n", aggfunc="sum", fill_value=0)
print(tab.to_string())
from collections import Counter
cnt = Counter(g for s in cand_sets.values() for g in s)
core = sorted(g for g, n in cnt.items() if n >= 3)
print("\nInfection-induced (baseMean>=50) genes silent in ALL stress conditions, in >=3 pathogens:", len(core))
if len(core) >= 5:
    (OUT / "gene_lists" / "CORE_silent_in_stress_up_ge3.txt").write_text("\n".join(core))
print(core[:40])

print("\n=== B. BASELINE: is 'shared' enriched beyond chance? (measurable genes, any stress contrast, any direction) ===")
for name, d in inf.items():
    t = d[d.index.isin(raw.index)]
    t = t[maxmean.reindex(t.index) >= MIN_EXPR]
    isinf = ((t["padj"] < 0.05) & (t["log2FoldChange"].abs() >= 1)).to_numpy()
    isst = stress_sig.reindex(t.index).fillna(False).astype(bool).any(axis=1).to_numpy()
    a, b, c, e = (isinf & isst).sum(), (isinf & ~isst).sum(), (~isinf & isst).sum(), (~isinf & ~isst).sum()
    orr, p = fisher_exact([[a, b], [c, e]])
    print(f"{name:11s} P(stress-sig | infection-sig)={a/(a+b):.2f}  P(stress-sig | not)={c/(c+e):.2f}  OR={orr:.1f}  p={p:.1e}")

print(f"\n=== C. MATCHED-SIZE COMPARISON: top {TOPN} measurable genes by |log2FC|, fraction same-direction stress-significant ===")
for name, d in inf.items():
    sig = d[(d["padj"] < 0.05) & (d["log2FoldChange"].abs() >= 1)]
    sig = sig[sig.index.isin(raw.index)]
    sig = sig[maxmean.reindex(sig.index) >= MIN_EXPR]
    top = sig.loc[sig["abs"].sort_values(ascending=False).index[:TOPN]]
    E = eff.reindex(top.index).to_numpy()
    S = stress_sig.reindex(top.index).fillna(False).to_numpy(bool)
    same = (S & (np.sign(E) == np.sign(top["log2FoldChange"].to_numpy())[:, None])).any(axis=1)
    print(f"{name:11s} n={len(top):3d}  shared fraction={same.mean():.2f}")

print("\n=== D. HEAT-SHOCK GENES: infection log2FC | max stress group mean | stress effects ===")
HS = ["HSPA1A", "HSPA1B", "HSPA6", "DNAJB1", "HSPH1", "HSPB1", "HSP90AA1"]
for g in HS:
    inf_vals = {k: (round(d.loc[g, "log2FoldChange"], 2) if g in d.index else None) for k, d in inf.items()}
    st = eff.loc[g].round(2).to_dict() if g in eff.index else "absent from stress file"
    mx = round(float(maxmean.get(g, np.nan)), 2)
    print(g, "| infection:", inf_vals, "| stress max mean:", mx, "| stress:", st)
print("\nDone. Outputs in:", OUT)
