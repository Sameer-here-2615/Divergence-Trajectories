from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(r"C:\Users\ssame\OneDrive\Documents\IISER\Anvesha\Divergence Trajectories")
INF_DIR = BASE / "pseudobulk" / "deseq2_results_4h_filtered"
ST = BASE / "stress_dataset_gse100382"
ST_DIR = ST / "stress_response_results"
MAP = ST / "infection_stress_comparison" / "ensembl_to_symbol_mapping.csv"
OUT = BASE / "shared_vs_specific"
(OUT / "gene_lists").mkdir(parents=True, exist_ok=True)

PADJ, LFC_SIG = 0.05, 1.0
STRESS_NULL = 0.5      # |effect| below this in all 7 stress contrasts = "not responsive"
MIN_EXPR = 1.0         # gene must reach this mean in some stress group to be "measurable"

INF_FILES = {
    "E_faecalis": "Enterococcus_faecalis_vs_Unexposed.csv",
    "GBS": "GBS_vs_Unexposed.csv",
    "Listeria": "Listeria_monocytogenes_vs_Unexposed.csv",
    "Salmonella": "Salmonella_enterica_vs_Unexposed.csv",
    "Shigella": "Shigella_flexneri_vs_Unexposed.csv",
    "S_aureus": "Staphylococcus_aureus_vs_Unexposed.csv",
}
STRESS_GROUPS = {
    "CTRL": ["N", "N2", "N3"],
    "TNF": ["T", "T2", "T3"], "LPS": ["L", "L2", "L3"], "TNF_LPS": ["TL", "TL2", "TL3"],
    "IFNa": ["IFN_N", "IFN_N2", "IFN_N3"], "IFNa_LPS": ["IFN_L", "IFN_L2", "IFN_L3"],
    "IFNa_TNF": ["IFN_T", "IFN_T2", "IFN_T3"], "IFNa_TNF_LPS": ["IFN_TL", "IFN_TL2", "IFN_TL3"],
}
CONDS = [c for c in STRESS_GROUPS if c != "CTRL"]

# ---------------- stress data ----------------
raw = pd.read_csv(ST / "GSE100382_RNAseq_gene_expression.txt.gz", sep="\t",
                  compression="gzip", index_col="GENE")
raw.index = raw.index.astype(str).str.upper().str.strip()
raw = raw.groupby(level=0).mean()
gmeans = pd.DataFrame({k: raw[v].mean(axis=1) for k, v in STRESS_GROUPS.items()})
expressed = gmeans.max(axis=1) >= MIN_EXPR

eff, padj = {}, {}
for c in CONDS:
    d = pd.read_csv(ST_DIR / f"{c}_vs_control.csv")
    d["gene"] = d["gene"].astype(str).str.upper().str.strip()
    d["abs"] = d["mean_log2_difference"].abs()
    d = d.sort_values("abs").drop_duplicates("gene", keep="last").set_index("gene")
    eff[c], padj[c] = d["mean_log2_difference"], d["padj"]
eff, padj = pd.DataFrame(eff), pd.DataFrame(padj)
stress_sig = (padj < PADJ) & (eff.abs() >= LFC_SIG)
print("Stress genes:", len(eff), "| measurable (expressed):", int(expressed.sum()))

# ---------------- infection data ----------------
mp = pd.read_csv(MAP).drop_duplicates("ensembl").set_index("ensembl")["symbol"]

def load_inf(fname):
    d = pd.read_csv(INF_DIR / fname)
    d["ensembl"] = d.iloc[:, 0].astype(str).str.split(".").str[0]
    d["symbol"] = d["ensembl"].map(mp)
    d = d.dropna(subset=["symbol", "log2FoldChange"]).copy()
    d["symbol"] = d["symbol"].astype(str).str.upper().str.strip()
    d["abs"] = d["log2FoldChange"].abs()
    return d.sort_values("abs").drop_duplicates("symbol", keep="last").set_index("symbol")

inf = {k: load_inf(f) for k, f in INF_FILES.items()}

# ---------------- 1. classify infection-significant genes ----------------
rows, cats_by_gene = [], {}
for name, d in inf.items():
    sub = d[(d["padj"] < PADJ) & (d["log2FoldChange"].abs() >= LFC_SIG)].copy()
    E = eff.reindex(sub.index)
    S = stress_sig.reindex(sub.index).fillna(False).to_numpy(bool)
    sgn = np.sign(sub["log2FoldChange"].to_numpy())[:, None]
    same = (S & (np.sign(E.to_numpy()) == sgn)).any(axis=1)
    anysig = S.any(axis=1)
    nullm = (E.abs() < STRESS_NULL).all(axis=1).to_numpy()
    meas = expressed.reindex(sub.index).fillna(False).astype(bool).to_numpy()
    sub["category"] = np.where(~meas, "not_measurable",
                      np.where(same, "shared_same_direction",
                      np.where(anysig, "stress_opposite_only",
                      np.where(nullm, "infection_specific", "intermediate"))))
    sub["direction"] = np.where(sub["log2FoldChange"] > 0, "up", "down")
    sub[["log2FoldChange", "baseMean", "padj", "category", "direction"]].to_csv(OUT / f"genes_{name}.csv")
    for g, cat in sub["category"].items():
        cats_by_gene.setdefault(g, {})[name] = cat
    for (cat, dr), n in sub.groupby(["category", "direction"]).size().items():
        rows.append({"pathogen": name, "category": cat, "direction": dr, "n_genes": n})
    for cat in ["shared_same_direction", "infection_specific"]:
        for dr in ["up", "down"]:
            genes = sub[(sub["category"] == cat) & (sub["direction"] == dr)].index
            if len(genes) >= 5:
                (OUT / "gene_lists" / f"{name}_{cat}_{dr}.txt").write_text("\n".join(genes))

counts = pd.DataFrame(rows)
tab = counts.pivot_table(index="pathogen", columns="category", values="n_genes", aggfunc="sum", fill_value=0)
tab["total_sig"] = tab.sum(axis=1)
print("\n=== INFECTION-SIGNIFICANT GENES BY CATEGORY ===")
print(tab.to_string())
print("\nFraction of MEASURABLE significant genes that are infection-specific:")
meas_tot = tab.drop(columns=["total_sig", "not_measurable"], errors="ignore").sum(axis=1)
print((tab.get("infection_specific", 0) / meas_tot).round(3).to_string())
counts.to_csv(OUT / "category_counts_by_pathogen_direction.csv", index=False)

# recurrent core lists (>= 3 of 6 pathogens, same category, upregulated)
for cat in ["shared_same_direction", "infection_specific"]:
    core = [g for g, v in cats_by_gene.items() if sum(c == cat for c in v.values()) >= 3]
    print(f"Genes called {cat} in >=3 pathogens: {len(core)}")
    if len(core) >= 5:
        (OUT / "gene_lists" / f"CORE_{cat}_ge3pathogens.txt").write_text("\n".join(sorted(core)))

# ---------------- 2. Shigella robustness ----------------
print("\n=== SPEARMAN rho: infection LFC vs stress effect (3 variants) ===")
rob = []
for name, d in inf.items():
    for c in ["LPS", "IFNa_LPS", "TNF", "IFNa"]:
        j = d[["log2FoldChange", "baseMean"]].join(eff[c].rename("s"), how="inner").dropna()
        j = j[expressed.reindex(j.index).fillna(False).astype(bool)]
        variants = {
            "all": j,
            "baseMean>=100": j[j["baseMean"] >= 100],
            "stress-responsive": j[stress_sig[c].reindex(j.index).fillna(False).astype(bool)],
        }
        for vname, jj in variants.items():
            rho = spearmanr(jj["log2FoldChange"], jj["s"])[0] if len(jj) > 20 else np.nan
            rob.append({"pathogen": name, "stress": c, "variant": vname, "n": len(jj), "rho": rho})
rob = pd.DataFrame(rob)
rob.to_csv(OUT / "robustness_correlations.csv", index=False)
print(rob.pivot_table(index=["stress", "variant"], columns="pathogen", values="rho").round(2).to_string())

# ---------------- 3. illustrative program check (AUTHOR-CURATED, verify before use) ----------------
PROGRAMS = {
    "interferon_stimulated": "ISG15 IFIT1 IFIT2 IFIT3 MX1 MX2 OAS1 OAS2 OAS3 OASL RSAD2 IFI6 IFI44 IFI44L IFITM1 IFITM3 STAT1 STAT2 IRF7 IRF9 CXCL10 DDX58 IFIH1 USP18 HERC5 BST2 XAF1 GBP1 GBP2 GBP4 GBP5".split(),
    "NFkB_inflammatory": "IL1B IL6 CXCL8 CCL3 CCL4 CCL20 CXCL1 CXCL2 CXCL3 TNF NFKBIA NFKB1 NFKB2 RELB TNFAIP3 PTGS2 ICAM1 IER3 BIRC3".split(),
    "heat_shock": "HSPA1A HSPA1B HSPA6 DNAJB1 HSPH1 HSPB1 HSP90AA1".split(),
    "oxidative_stress": "HMOX1 NQO1 SOD2 TXN TXNRD1 GCLM GCLC SLC7A11 SQSTM1 FTH1 FTL".split(),
    "cell_death_stress": "BCL2A1 BAX BBC3 PMAIP1 CASP1 CASP4 CASP7 GSDMD FAS TNFRSF10B DDIT3 ATF3".split(),
}
prog_rows = []
for name, d in inf.items():
    sig = d[(d["padj"] < PADJ) & (d["log2FoldChange"].abs() >= LFC_SIG)]
    cat = pd.Series(
        {g: cats_by_gene.get(g, {}).get(name) for g in sig.index})
    for p, genes in PROGRAMS.items():
        present = [g for g in genes if g in d.index]
        hit = [g for g in present if g in sig.index]
        prog_rows.append({
            "pathogen": name, "program": p, "genes_in_list_tested": len(present),
            "significant": len(hit),
            "shared": sum(cat.get(g) == "shared_same_direction" for g in hit),
            "infection_specific": sum(cat.get(g) == "infection_specific" for g in hit),
        })
prog = pd.DataFrame(prog_rows)
prog.to_csv(OUT / "illustrative_program_table.csv", index=False)
print("\n=== ILLUSTRATIVE PROGRAM TABLE (curated lists; verify against MSigDB) ===")
print(prog.to_string(index=False))
print("\nDone. Outputs in:", OUT)
