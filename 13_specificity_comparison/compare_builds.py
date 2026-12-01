#!/usr/bin/env python
"""
Compare two Part A builds of the multiplex, by default:
  A = pseudobulk          cell-type-SPECIFIC + reliably expressed layers (canonical)
  B = pseudobulk_nonspec  reliably expressed layers, no specificity filter

Questions:
  1. Layers   - how big are they, and how similar are cell types to each other
                (Jaccard on genes AND on PPI edges)?
  2. Ranking  - how much does the MultiXrank gene ranking change?
  3. Module   - which genes are shared / only in A / only in B, and where do they sit
                (which cell types, seeds or not)?
  4. Meaning  - are B-only genes broadly expressed rather than cell-type markers?
                Were they missing from A's layers, or just ranked lower?
                Optional Enrichr enrichment of each gene group (--enrichment, needs internet).

Paths come from run_env.sh via compare_builds.sh, so they always match what Part A wrote.

Outputs (in --output-dir):
  summary.txt
  layer_sizes.csv, layer_jaccard_<build>.csv, layer_edge_jaccard_<build>.csv,
  fig_layer_sizes.png, fig_layer_jaccard.png, fig_layer_edge_jaccard.png
  criterion_sweep.csv  layer size / node + edge Jaccard for a range of specificity criteria
  rwr_rank_comparison.csv, topk_overlap.csv, fig_rwr_ranks.png, fig_topk_overlap.png
  module_genes_compared.csv, module_composition.csv, seeds_in_modules.csv,
  fig_module_composition.png, fig_gene_specificity.png, fig_missing_vs_ranked.png
  enrichment/enrichr_<group>.csv  (with --enrichment)
"""
import argparse
import itertools
import json
import pickle
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference categorical palette, slots 1-3 in fixed order; text stays in ink colors.
C_A, C_B, C_SHARED = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 150,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 9, "legend.frameon": False,
})


def norm_ct(s):
    return str(s).replace("/", "_")


GENE_ID = {}  # gene -> int, shared by both builds so edge ids are comparable


def _gid(genes):
    return np.array([GENE_ID.setdefault(g, len(GENE_ID)) for g in genes], dtype=np.int64)


def edge_ids(u_genes, v_genes):
    """Undirected gene-pair ids (int64), unique, self-pairs dropped."""
    u, v = _gid(u_genes), _gid(v_genes)
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    keep = lo != hi
    return np.unique(lo[keep] * (1 << 31) + hi[keep])


def load_layer_edges(wdir, neurons):
    """Final per-layer PPI edges (after step 1 LCC / step 3b namespacing), as gene-pair ids."""
    out = {}
    for ct in neurons:
        f = os.path.join(wdir, "multiplex", ct, "ppi_layer.tsv")
        if not os.path.exists(f):
            continue
        e = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1], dtype=str)
        strip = lambda col: col.str.split("::", n=1).str[-1]
        out[ct] = edge_ids(strip(e[0]), strip(e[1]))
    return out


def load_module_edges(module_dir):
    """Module edges two ways: exact namespaced node pairs, and collapsed to gene pairs
    (identity edges between copies of the same gene in different layers drop out)."""
    G = pickle.load(open(os.path.join(module_dir, "module_graph.pkl"), "rb"))
    exact = {tuple(sorted(e)) for e in G.edges()}
    gene = lambda n: n.split("::", 1)[-1]
    pairs = {tuple(sorted((gene(u), gene(v)))) for u, v in G.edges() if gene(u) != gene(v)}
    return exact, pairs


def load_build(name, layers, wdir, mxr, module, neurons):
    print(f"Loading build {name}")
    for p in (layers, wdir, mxr, module):
        if not os.path.isdir(p):
            sys.exit(f"ERROR: {p} not found -- has Part A finished for BUILD={name}?")
    b = {"name": name}
    st = pd.read_csv(os.path.join(layers, "layer_statistics.csv"))
    st["cell_type"] = st["cell_type"].map(norm_ct)
    b["layer_stats"] = st[st["cell_type"].isin(neurons)].set_index("cell_type")
    gs = json.load(open(os.path.join(wdir, "celltype_gene_sets.json")))
    b["gene_sets"] = {norm_ct(k): set(v) for k, v in gs.items() if norm_ct(k) in neurons}
    r = pd.read_csv(os.path.join(mxr, "gene_rwr_scores.csv"))
    r["rank"] = r["rwr_score"].rank(ascending=False, method="min")
    b["rwr"] = r.set_index("gene")
    m = pd.read_csv(os.path.join(module, "disease_module.csv"))
    b["module"] = m
    b["module_genes"] = set(m["gene"])
    excl = os.path.join(wdir, "seeds", "excluded_seeds.txt")
    b["excluded_seeds"] = open(excl).read().split() if os.path.exists(excl) else []
    b["layer_edges"] = load_layer_edges(wdir, neurons)
    b["module_edges_exact"], b["module_edges_gene"] = load_module_edges(module)
    return b


def jaccard_matrix(gene_sets, order):
    J = pd.DataFrame(index=order, columns=order, dtype=float)
    for a in order:
        for c in order:
            s, t = gene_sets.get(a, set()), gene_sets.get(c, set())
            J.loc[a, c] = len(s & t) / len(s | t) if (s | t) else np.nan
    return J


def edge_jaccard_matrix(edge_sets, order):
    J = pd.DataFrame(index=order, columns=order, dtype=float)
    for i, a in enumerate(order):
        J.loc[a, a] = 1.0 if len(edge_sets.get(a, ())) else np.nan
        for c in order[i + 1:]:
            s, t = edge_sets.get(a), edge_sets.get(c)
            if s is None or t is None:
                continue
            inter = len(np.intersect1d(s, t, assume_unique=True))
            union = len(s) + len(t) - inter
            J.loc[a, c] = J.loc[c, a] = inter / union if union else np.nan
    return J


def jac(s, t):
    return len(s & t) / len(s | t) if (s | t) else np.nan


def criterion_sweep(expr_csv, ppi_pkl, neurons):
    """Layer size and cell-type similarity (node AND within-layer PPI edge Jaccard) for a
    range of specificity criteria, all on top of the expression/detection/reproducibility
    filter already in expr_csv. Layers are the PPI-induced subgraphs on each cell type's genes,
    before step 1's largest-component filter; bipartite (between-layer) edges are not included."""
    G = pickle.load(open(ppi_pkl, "rb"))
    gid = {g: i for i, g in enumerate(G.nodes())}
    N = len(gid)
    d = pd.read_csv(expr_csv)
    d["cell_type"] = d["cell_type"].map(norm_ct)
    d["gene"] = d["gene"].astype(str).str.upper()
    d = d[d["cell_type"].isin(neurons) & d["gene"].isin(gid)]
    lfc, fdr = d["marker_log2FC"], d["marker_FDR"]
    sig = fdr < 0.05
    schemes = [
        ("None: all reliably expressed", pd.Series(True, index=d.index)),
        ("Not depleted: drop log2FC < -0.25 & FDR < 0.05", ~((lfc < -0.25) & sig)),
        ("Not depleted, stricter: drop log2FC < 0 & FDR < 0.05", ~((lfc < 0) & sig)),
        ("Enriched: log2FC > 0, FDR < 0.05", (lfc > 0) & sig),
        ("Canonical: log2FC > 0.25, FDR < 0.05", (lfc > 0.25) & sig),
        ("log2FC > 0.5, FDR < 0.05", (lfc > 0.5) & sig),
        ("log2FC > 1, FDR < 0.05", (lfc > 1) & sig),
    ]
    rows = []
    for name, mask in schemes:
        sets = {c: set(g["gene"]) for c, g in d[mask.fillna(False)].groupby("cell_type")}
        edges = {}
        for c, genes in sets.items():
            e = np.array([(gid[u], gid[v]) for u, v in G.subgraph(genes).edges()], dtype=np.int64).reshape(-1, 2)
            edges[c] = np.unique(e.min(1) * N + e.max(1))
        node_j = [jac(a, b) for a, b in itertools.combinations(sets.values(), 2)]
        edge_j = []
        for a, b in itertools.combinations(edges.values(), 2):
            i = len(np.intersect1d(a, b, assume_unique=True)); u = len(a) + len(b) - i
            edge_j.append(i / u if u else np.nan)
        sizes = [len(v) for v in sets.values()]
        rows.append({"criterion": name, "median_genes_per_layer": int(np.median(sizes)),
                     "smallest_layer": min(sizes), "node_jaccard_mean": np.nanmean(node_j),
                     "edge_jaccard_mean": np.nanmean(edge_j),
                     "layer_edges": sum(len(e) for e in edges.values())})
    return pd.DataFrame(rows)


def offdiag_mean(J):
    v = J.values.copy()
    np.fill_diagonal(v, np.nan)
    return np.nanmean(v)


def expression_annotation(expr_csv, neurons, lfc, fdr):
    d = pd.read_csv(expr_csv)
    d["cell_type"] = d["cell_type"].map(norm_ct)
    d["gene"] = d["gene"].astype(str).str.upper()
    d = d[d["cell_type"].isin(neurons)]
    d["is_specific"] = (d["marker_log2FC"] > lfc) & (d["marker_FDR"] < fdr)
    g = d.groupby("gene")
    ann = pd.DataFrame({
        "n_ct_expressed": g.size(),
        "n_ct_specific": g["is_specific"].sum(),
        "max_marker_log2FC": g["marker_log2FC"].max(),
        "mean_cpm": g["mean_cpm"].mean(),
        "mean_frac_blocks_expressed": g["frac_blocks_expressed"].mean(),
    })
    return ann


def run_enrichment(groups, background, outdir):
    try:
        import gseapy as gp
    except ImportError:
        print("  gseapy not installed; skipping enrichment")
        return
    os.makedirs(outdir, exist_ok=True)
    libs = ["GO_Biological_Process_2023", "GO_Molecular_Function_2023",
            "GO_Cellular_Component_2023", "KEGG_2021_Human", "Reactome_2022"]
    for name, genes in groups.items():
        if len(genes) < 5:
            print(f"  {name}: {len(genes)} genes, skipping enrichment")
            continue
        try:
            res = gp.enrichr(gene_list=sorted(genes), gene_sets=libs, organism="human",
                             background=sorted(background), outdir=None).results
            res = res.sort_values("Adjusted P-value")
            res.to_csv(os.path.join(outdir, f"enrichr_{name}.csv"), index=False)
            n_sig = (res["Adjusted P-value"] < 0.05).sum()
            print(f"  {name}: {len(genes)} genes, {n_sig} terms with adj. p < 0.05")
        except Exception as e:  # network errors etc. must not kill the rest of the analysis
            print(f"  {name}: enrichment failed ({e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("a", "b"):
        ap.add_argument(f"--{x}-name", required=True)
        ap.add_argument(f"--{x}-layers", required=True, help="BUILD_LAYERS")
        ap.add_argument(f"--{x}-wdir", required=True, help="BUILD_WDIR")
        ap.add_argument(f"--{x}-mxr", required=True, help="BUILD_MXR")
        ap.add_argument(f"--{x}-module", required=True, help="BUILD_MODULE")
    ap.add_argument("--expressed-csv", default="00_inputs/hdrg_expressed_pseudobulk.csv")
    ap.add_argument("--neurons-csv", default="neurons_only.csv")
    ap.add_argument("--seed-csv", default="00_inputs/seed_genes.csv")
    ap.add_argument("--ppi", default="00_inputs/ppi_network.pkl", help="for the criterion sweep")
    ap.add_argument("--marker-log2fc", type=float, default=0.25, help="as in the specific build")
    ap.add_argument("--marker-fdr", type=float, default=0.05)
    ap.add_argument("--output-dir", default="13_specificity_comparison/results")
    ap.add_argument("--enrichment", action="store_true", help="Enrichr on gene groups (needs internet)")
    a = ap.parse_args()
    out = a.output_dir
    os.makedirs(out, exist_ok=True)

    neurons = sorted(pd.read_csv(a.neurons_csv)["Cell Type"].map(norm_ct))
    A = load_build(a.a_name, a.a_layers, a.a_wdir, a.a_mxr, a.a_module, neurons)
    B = load_build(a.b_name, a.b_layers, a.b_wdir, a.b_mxr, a.b_module, neurons)
    # neurons_only.csv also lists a generic "neuron" row with no layer; keep only real layers
    neurons = [c for c in neurons if c in A["gene_sets"] or c in B["gene_sets"]]
    nA, nB = A["name"], B["name"]
    seeds = set(pd.read_csv(a.seed_csv)["gene"].astype(str).str.upper())
    ann = expression_annotation(a.expressed_csv, neurons, a.marker_log2fc, a.marker_fdr)
    lines = [f"Build comparison: A = {nA}   vs   B = {nB}", "=" * 70]

    # ------------------------------------------------------------------ 0. criterion sweep
    print("Specificity criterion sweep ...")
    sw = criterion_sweep(a.expressed_csv, a.ppi, neurons)
    sw.to_csv(os.path.join(out, "criterion_sweep.csv"), index=False)
    lines += ["", "0. SPECIFICITY CRITERION SWEEP",
              "  Each criterion is added on top of expression, detection and reproducibility.",
              "  Jaccard = mean over cell-type pairs; edges = PPI edges within each layer",
              "  (not between-layer edges), genes restricted to the PPI, before step 1's LCC filter.",
              "",
              sw.to_string(index=False, formatters={
                  "node_jaccard_mean": "{:.2f}".format, "edge_jaccard_mean": "{:.3f}".format,
                  "layer_edges": "{:,}".format, "median_genes_per_layer": "{:,}".format,
                  "smallest_layer": "{:,}".format})]

    # ------------------------------------------------------------------ 1. layers
    rows = []
    for ct in neurons:
        r = {"cell_type": ct}
        for X in (A, B):
            st = X["layer_stats"]
            r[f"genes_{X['name']}"] = st.loc[ct, "n_nodes_in_layer"] if ct in st.index else np.nan
            r[f"edges_{X['name']}"] = st.loc[ct, "n_edges_in_layer"] if ct in st.index else np.nan
            r[f"genes_after_lcc_{X['name']}"] = len(X["gene_sets"].get(ct, ()))
        sa, sb = A["gene_sets"].get(ct, set()), B["gene_sets"].get(ct, set())
        r["frac_A_genes_in_B"] = len(sa & sb) / len(sa) if sa else np.nan
        ea, eb = A["layer_edges"].get(ct), B["layer_edges"].get(ct)
        r[f"final_edges_{nA}"] = len(ea) if ea is not None else np.nan
        r[f"final_edges_{nB}"] = len(eb) if eb is not None else np.nan
        if ea is not None and eb is not None and len(ea):
            inter = len(np.intersect1d(ea, eb, assume_unique=True))
            r["frac_A_edges_in_B"] = inter / len(ea)
            r["edge_jaccard_A_vs_B"] = inter / (len(ea) + len(eb) - inter)
        rows.append(r)
    ls = pd.DataFrame(rows)
    ls.to_csv(os.path.join(out, "layer_sizes.csv"), index=False)

    JA, JB = jaccard_matrix(A["gene_sets"], neurons), jaccard_matrix(B["gene_sets"], neurons)
    JA.to_csv(os.path.join(out, f"layer_jaccard_{nA}.csv"))
    JB.to_csv(os.path.join(out, f"layer_jaccard_{nB}.csv"))
    lines += ["", f"1. LAYERS ({len(neurons)} neuron types)",
              f"  median genes per layer   {nA}: {ls[f'genes_{nA}'].median():.0f}   "
              f"{nB}: {ls[f'genes_{nB}'].median():.0f}",
              f"  total layer edges        {nA}: {ls[f'edges_{nA}'].sum():,.0f}   "
              f"{nB}: {ls[f'edges_{nB}'].sum():,.0f}",
              f"  mean Jaccard between cell types (how alike layers are)   "
              f"{nA}: {offdiag_mean(JA):.3f}   {nB}: {offdiag_mean(JB):.3f}",
              f"  median fraction of A-layer genes also in the B layer: {ls['frac_A_genes_in_B'].median():.3f}"]
    print("Edge Jaccard between cell types ...")
    EA, EB = edge_jaccard_matrix(A["layer_edges"], neurons), edge_jaccard_matrix(B["layer_edges"], neurons)
    EA.to_csv(os.path.join(out, f"layer_edge_jaccard_{nA}.csv"))
    EB.to_csv(os.path.join(out, f"layer_edge_jaccard_{nB}.csv"))
    lines += [f"  mean EDGE Jaccard between cell types (how alike layer wiring is)   "
              f"{nA}: {offdiag_mean(EA):.3f}   {nB}: {offdiag_mean(EB):.3f}",
              f"  median fraction of A-layer edges also in the B layer: {ls['frac_A_edges_in_B'].median():.3f}",
              f"  median edge Jaccard of the same cell type, A vs B: {ls['edge_jaccard_A_vs_B'].median():.3f}"]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(neurons)); w = 0.38
    ax.bar(x - w / 2 - 0.01, ls[f"genes_{nA}"], w, color=C_A, label=nA)
    ax.bar(x + w / 2 + 0.01, ls[f"genes_{nB}"], w, color=C_B, label=nB)
    ax.set_xticks(x, neurons, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("genes in layer"); ax.grid(axis="x", visible=False)
    ax.set_title("Layer size per neuron type", loc="left")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_layer_sizes.png")); plt.close(fig)

    for (MA, MB), what, fname in (((JA, JB), "genes", "fig_layer_jaccard.png"),
                                  ((EA, EB), "PPI edges", "fig_layer_edge_jaccard.png")):
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.8))
        for axi, (J, n) in zip(axs, ((MA, nA), (MB, nB))):
            im = axi.imshow(J.values.astype(float), cmap="Blues", vmin=0, vmax=1)
            axi.set_xticks(range(len(neurons)), neurons, rotation=90, fontsize=6)
            axi.set_yticks(range(len(neurons)), neurons, fontsize=6)
            axi.grid(False)
            axi.set_title(f"{n}  (mean off-diagonal {offdiag_mean(J):.2f})", loc="left")
        fig.colorbar(im, ax=axs, shrink=0.7, label=f"Jaccard similarity of layer {what}")
        fig.savefig(os.path.join(out, fname), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ 2. ranking
    rk = A["rwr"][["rwr_score", "rank"]].join(B["rwr"][["rwr_score", "rank"]], how="outer",
                                              lsuffix=f"_{nA}", rsuffix=f"_{nB}")
    rk["rank_shift_B_minus_A"] = rk[f"rank_{nB}"] - rk[f"rank_{nA}"]
    rk.sort_values(f"rank_{nA}").to_csv(os.path.join(out, "rwr_rank_comparison.csv"))
    both = rk.dropna()
    rho = stats.spearmanr(both[f"rwr_score_{nA}"], both[f"rwr_score_{nB}"]).statistic
    topk = []
    for k in (25, 50, 100, 200, 500, 1000, 2000, 5000):
        ta = set(rk.nsmallest(k, f"rank_{nA}").index); tb = set(rk.nsmallest(k, f"rank_{nB}").index)
        topk.append({"k": k, "overlap": len(ta & tb), "frac": len(ta & tb) / k})
    topk = pd.DataFrame(topk)
    topk.to_csv(os.path.join(out, "topk_overlap.csv"), index=False)
    lines += ["", "2. MULTIXRANK GENE RANKING (aggregated, max over cell types)",
              f"  genes scored in both: {len(both):,}   Spearman rho: {rho:.3f}",
              "  top-k overlap: " + ", ".join(f"k={r.k}: {r.frac:.2f}" for r in topk.itertuples())]

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(topk["k"], topk["frac"], color=C_A, lw=2, marker="o", ms=5)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("top k genes"); ax.set_ylabel(f"fraction shared")
    ax.set_title(f"Top-k overlap of MultiXrank ranking, {nA} vs {nB}", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_topk_overlap.png")); plt.close(fig)

    # ------------------------------------------------------------------ 3. module
    gA, gB = A["module_genes"], B["module_genes"]
    groups = {"shared": gA & gB, f"only_{nA}": gA - gB, f"only_{nB}": gB - gA}
    cat_color = {"shared": C_SHARED, f"only_{nA}": C_A, f"only_{nB}": C_B}
    universe = sorted(gA | gB)
    g = pd.DataFrame(index=pd.Index(universe, name="gene"))
    g["group"] = ["shared" if x in gA and x in gB else (f"only_{nA}" if x in gA else f"only_{nB}")
                  for x in universe]
    g["is_seed"] = g.index.isin(seeds)
    for X in (A, B):
        n = X["name"]
        m = X["module"]
        cts = m[m["cell_type"] != "global_ppi"].groupby("gene")["cell_type"]
        g[f"in_module_{n}"] = g.index.isin(X["module_genes"])
        g[f"n_ct_in_module_{n}"] = cts.nunique().reindex(g.index).fillna(0).astype(int)
        g[f"cell_types_in_module_{n}"] = cts.apply(lambda s: ";".join(sorted(set(s)))).reindex(g.index)
        g[f"only_via_global_ppi_{n}"] = g[f"in_module_{n}"] & (g[f"n_ct_in_module_{n}"] == 0)
        g[f"n_layers_containing_{n}"] = [sum(x in s for s in X["gene_sets"].values()) for x in universe]
        g[f"rank_{n}"] = X["rwr"]["rank"].reindex(g.index)
    g = g.join(ann, how="left")
    g[["n_ct_expressed", "n_ct_specific"]] = g[["n_ct_expressed", "n_ct_specific"]].fillna(0).astype(int)
    # Why is a B-only gene missing from A: absent from every A layer, or present but ranked too low?
    g["why_missing_from_A"] = np.where(
        g["group"] != f"only_{nB}", "",
        np.where(g[f"n_layers_containing_{nA}"] == 0, "not in any A layer", "in A layers, ranked lower"))
    g["why_missing_from_B"] = np.where(
        g["group"] != f"only_{nA}", "",
        np.where(g[f"n_layers_containing_{nB}"] == 0, "not in any B layer", "in B layers, ranked lower"))
    g.sort_values(["group", f"rank_{nB}"]).to_csv(os.path.join(out, "module_genes_compared.csv"))

    comp = pd.DataFrame({X["name"]: X["module"]["cell_type"].value_counts() for X in (A, B)}).fillna(0).astype(int)
    comp = comp.reindex(neurons + [c for c in comp.index if c not in neurons])
    comp.to_csv(os.path.join(out, "module_composition.csv"))

    seed_rows = []
    for X in (A, B):
        m = X["module"]
        seed_rows.append({"build": X["name"], "seed_genes_input": len(seeds),
                          "seed_genes_in_module": len(seeds & X["module_genes"]),
                          "seed_nodes_in_module": int(m["is_seed"].sum()),
                          "excluded_seed_nodes_step5": len(X["excluded_seeds"]),
                          "module_nodes": len(m), "module_genes": len(X["module_genes"]),
                          "module_cell_types": m.loc[m.cell_type != "global_ppi", "cell_type"].nunique()})
    sd = pd.DataFrame(seed_rows)
    sd.to_csv(os.path.join(out, "seeds_in_modules.csv"), index=False)

    jac_genes = jac(gA, gB)
    mjE = jac(A["module_edges_exact"], B["module_edges_exact"])
    mjG = jac(A["module_edges_gene"], B["module_edges_gene"])
    lines += ["", "3. DISEASE MODULE",
              sd.to_string(index=False),
              f"  module genes: shared {len(groups['shared'])}, only {nA} {len(groups[f'only_{nA}'])}, "
              f"only {nB} {len(groups[f'only_{nB}'])}   (Jaccard {jac_genes:.3f})",
              f"  module edges, cell-type nodes ({nA} {len(A['module_edges_exact']):,}, {nB} {len(B['module_edges_exact']):,}): "
              f"Jaccard {mjE:.3f}",
              f"  module edges collapsed to gene pairs ({nA} {len(A['module_edges_gene']):,}, "
              f"{nB} {len(B['module_edges_gene']):,}, shared {len(A['module_edges_gene'] & B['module_edges_gene']):,}): "
              f"Jaccard {mjG:.3f}"]
    for k, v in groups.items():
        sub = g[g.group == k]
        lines.append(f"  {k:28s} n={len(v):5d}  seeds={int(sub.is_seed.sum()):4d}  "
                     f"median n_ct_specific={sub.n_ct_specific.median():.0f}  "
                     f"median n_ct_expressed={sub.n_ct_expressed.median():.0f}  "
                     f"median mean_cpm={sub.mean_cpm.median():.1f}")
    for col in ("why_missing_from_A", "why_missing_from_B"):
        vc = g.loc[g[col] != "", col].value_counts()
        if len(vc):
            lines.append(f"  {col}: " + ", ".join(f"{i} = {n}" for i, n in vc.items()))
    gp_n = lambda n: int(comp.loc["global_ppi", n]) if "global_ppi" in comp.index else 0
    lines.append(f"  module nodes in global_ppi: {nA} {gp_n(nA)}, {nB} {gp_n(nB)}")

    # composition figure: share of each build's cell-type nodes per neuron type
    cn = comp.loc[[c for c in neurons if c in comp.index]]
    frac = cn / cn.sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(frac))
    ax.bar(x - w / 2 - 0.01, frac[nA], w, color=C_A, label=nA)
    ax.bar(x + w / 2 + 0.01, frac[nB], w, color=C_B, label=nB)
    ax.set_xticks(x, frac.index, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("share of module's cell-type nodes"); ax.grid(axis="x", visible=False)
    ax.set_title("Which neuron types the module lives in (global_ppi nodes left out)", loc="left")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_module_composition.png")); plt.close(fig)

    # ------------------------------------------------------------------ 4. meaning
    order = list(groups)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for axi, col, lab in zip(axs, ("n_ct_specific", "n_ct_expressed", "mean_cpm"),
                             ("neuron types where gene is a marker", "neuron types expressing gene",
                              "mean CPM across expressing types (log)")):
        data = [g.loc[g.group == k, col].dropna().values for k in order]
        bp = axi.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                         medianprops={"color": INK, "lw": 1.5})
        for patch, k in zip(bp["boxes"], order):
            patch.set_facecolor(cat_color[k]); patch.set_alpha(0.85); patch.set_edgecolor(INK2)
        axi.set_xticks(range(1, len(order) + 1), [f"{k}\n(n={len(groups[k])})" for k in order], fontsize=7)
        axi.set_title(lab, loc="left", fontsize=8.5); axi.grid(axis="x", visible=False)
        if col == "mean_cpm":
            axi.set_yscale("log")
    fig.suptitle("Are module genes cell-type markers or broadly expressed?", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_gene_specificity.png")); plt.close(fig)

    # rank-vs-rank scatter of module genes, colored by group
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for k in order:
        sub = g[g.group == k]
        ax.scatter(sub[f"rank_{nA}"], sub[f"rank_{nB}"], s=10, color=cat_color[k], alpha=0.7,
                   edgecolors="#fcfcfb", linewidths=0.4, label=f"{k} (n={len(sub)})")
    lim = [1, max(g[f"rank_{nA}"].max(), g[f"rank_{nB}"].max()) * 1.2]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"MultiXrank rank in {nA}"); ax.set_ylabel(f"MultiXrank rank in {nB}")
    ax.set_title(f"Module genes (Spearman over all genes {rho:.2f})", loc="left", fontsize=9)
    ax.legend(loc="lower right", fontsize=7, frameon=True, facecolor="#fcfcfb", edgecolor=GRID)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_rwr_ranks.png")); plt.close(fig)

    # why missing: stacked counts for each "only" group
    why = []
    for k, col in ((f"only_{nB}", "why_missing_from_A"), (f"only_{nA}", "why_missing_from_B")):
        vc = g.loc[g.group == k, col].value_counts()
        for reason, n in vc.items():
            why.append((k, "absent from other build's layers" if reason.startswith("not") else "present, ranked lower", n))
    if why:
        wd = pd.DataFrame(why, columns=["group", "reason", "n"]).pivot(index="group", columns="reason", values="n").fillna(0)
        fig, ax = plt.subplots(figsize=(6, 3))
        left = np.zeros(len(wd))
        # neutral greys: blue/orange already mean build A/B in the other figures
        for reason, colr in zip(wd.columns, (INK2, "#b5b4ae")):
            ax.barh(wd.index, wd[reason], left=left, color=colr, label=reason, height=0.5,
                    edgecolor="#fcfcfb", linewidth=2)
            left += wd[reason].values
        ax.set_xlabel("genes"); ax.grid(axis="y", visible=False)
        ax.set_title("Why a gene is in one module but not the other", loc="left", fontsize=9)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2, fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_missing_vs_ranked.png")); plt.close(fig)

    if a.enrichment:
        # background = every gene MultiXrank could rank in either build (global_ppi spans the PPI)
        bg = set(A["rwr"].index) | set(B["rwr"].index)
        print("Enrichment (Enrichr, background = all ranked genes)")
        run_enrichment({**groups, f"module_{nA}": gA, f"module_{nB}": gB}, bg,
                       os.path.join(out, "enrichment"))
        lines += ["", "4. ENRICHMENT: see enrichment/enrichr_<group>.csv"]

    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
