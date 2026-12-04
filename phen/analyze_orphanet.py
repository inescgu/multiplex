#!/usr/bin/env python3
"""
analyze_orphanet.py -- Orphanet rare-disease enrichment of the multiplex HiDeF clusters,
run locally from Orphadata's curated gene-disease file (no Enrichr, no internet).

Input
-----
Orphadata "Genes associated with rare diseases" (en_product6.xml, CC BY 4.0,
https://sciences.orphadata.com/genes/), path in pipeline_config.ORPHANET_PRODUCT6_FILE.
Unlike Enrichr's Orphanet_Augmented_2021, these gene sets are NOT augmented with
co-expressed genes: each disorder keeps only the genes Orphanet curates for it.

Which associations count (one gene set per disorder):
    kept      Disease-causing germline mutation(s) in  (+ loss / gain of function)
              Disease-causing somatic mutation(s) in
              Major susceptibility factor in
              Role in the phenotype of
              Modifying germline mutation in
    dropped   Candidate gene tested in, Biomarker tested in, Part of a fusion gene in
    status    only 'Assessed' associations

Test
----
Hypergeometric test of every cluster (persistence >= cfg.PERSISTENCE_THRESHOLD, from
the current .nodes file) against every disorder. Background = the genes in the
multiplex network (de-namespaced supra-graph), and each disorder's gene set is cut
to those genes (disorders with no network gene are dropped). Benjamini-Hochberg
(cfg.MULTIPLE_TESTING_METHOD) over the FULL family of cluster x disorder pairs; the
zero-overlap pairs (p = 1) count toward the family size. Same design as the OMIM
phenotypic-series analysis.

Output
------
output/<PPI_SOURCE>/orphanet_enrichr_analysis_hidef_from_comparison/orphanet_enrichr_*.csv
The 'orphanet_enrichr' folder/file prefix is kept so the combiner, facets, cluster
table and plots pick this up unchanged; the results no longer come from Enrichr.
(The previous Enrichr run is kept in that folder under enrichr_augmented_20261203/.)

Usage (from phen/):  python analyze_orphanet.py
"""
import os
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import pipeline_config as cfg
from common_utils import create_standardized_results, ensure_dir, save_results
from hidef_multiplex_adapter import MultiplexClusterLoaderMixin
from multiple_testing import adjust_pvalues, get_alpha, method_label

KEEP_TYPES = {
    "Disease-causing germline mutation(s) in",
    "Disease-causing germline mutation(s) (loss of function) in",
    "Disease-causing germline mutation(s) (gain of function) in",
    "Disease-causing somatic mutation(s) in",
    "Major susceptibility factor in",
    "Role in the phenotype of",
    "Modifying germline mutation in",
}
KEEP_STATUS = {"Assessed"}


def load_orphanet_gene_sets(xml_file, keep_types=KEEP_TYPES, keep_status=KEEP_STATUS):
    """Parse en_product6.xml -> {'<Name> ORPHA:<code>': set of HGNC symbols}."""
    root = ET.parse(xml_file).getroot()
    sets, n_assoc, n_kept = {}, 0, 0
    for d in root.iter("Disorder"):
        code, name = d.findtext("OrphaCode"), d.findtext("Name")
        genes = set()
        for a in d.iter("DisorderGeneAssociation"):
            n_assoc += 1
            if (a.findtext("DisorderGeneAssociationType/Name") in keep_types
                    and a.findtext("DisorderGeneAssociationStatus/Name") in keep_status):
                sym = a.findtext("Gene/Symbol")
                if sym:
                    genes.add(sym.strip().upper())
                    n_kept += 1
        if genes:
            sets[f"{name} ORPHA:{code}"] = genes
    print(f"  {xml_file}: {n_kept}/{n_assoc} associations kept -> {len(sets)} disorders with >= 1 gene")
    return sets


class OrphanetAnalyzer(MultiplexClusterLoaderMixin):
    def __init__(self, ppi_source=None, output_dir=None, xml_file=None, persistence_threshold=None):
        self.ppi_source = ppi_source or cfg.PPI_SOURCE
        self.output_dir = output_dir or cfg.OUTPUT_DIR
        self.xml_file = xml_file or cfg.ORPHANET_PRODUCT6_FILE
        self.persistence_threshold = persistence_threshold or cfg.PERSISTENCE_THRESHOLD
        self.cluster_type = "hidef_from_comparison"
        self.analysis_dir = os.path.join(self.output_dir, self.ppi_source,
                                         f"orphanet_enrichr_analysis_{self.cluster_type}")
        ensure_dir(self.analysis_dir)
        self.clusters = self.seed_genes = self.cluster_seed_mapping = None
        print(f"OrphanetAnalyzer: {self.xml_file}\n  -> {self.analysis_dir}\n"
              f"  multiple testing: {method_label()} (alpha={get_alpha()})")

    def load_universe(self):
        with open(cfg.SUPRA_GRAPH_PKL, "rb") as fh:
            g = pickle.load(fh)
        self.universe = {str(n).rsplit("::", 1)[-1].upper() for n in g.vs["name"]}
        raw = load_orphanet_gene_sets(self.xml_file)
        self.n_disorders_total = len(raw)
        self.term_sets = {t: gs & self.universe for t, gs in raw.items() if gs & self.universe}
        print(f"  universe: {len(self.universe)} network genes; "
              f"{len(self.term_sets)}/{len(raw)} disorders have >= 1 network gene")

    def analyze_enrichment(self):
        alpha = get_alpha()
        N = len(self.universe)
        terms = list(self.term_sets.items())
        rows = []
        for i, (cname, cgenes) in enumerate(self.clusters.items()):
            if i % 300 == 0:
                print(f"  cluster {i + 1}/{len(self.clusters)}")
            cset = {str(g).upper() for g in cgenes} & self.universe
            n = len(cset)
            if n == 0:
                continue
            seeds = self.cluster_seed_mapping[cname]
            for term, tset in terms:
                ov = cset & tset
                k = len(ov)
                if k == 0:
                    continue
                K = len(tset)
                p = hypergeom.sf(k - 1, N, K, n)
                fold = (k / n) / (K / N)
                r = create_standardized_results(
                    cluster_name=cname, cluster_genes=cgenes, cluster_seed_genes=seeds,
                    cluster_type=self.cluster_type, total_genes_analyzed=k,
                    percentage=k / len(cgenes) * 100,
                    mean_statistic=-np.log10(max(p, 1e-300)) * np.log2(k + 1),
                    p_value=p, adjusted_p_value=p, statistic_name="combined_score",
                    genes_in_expression_data=k)
                r.update(disease=term, genes_in_disease=K, overlap_count=k,
                         fold_enrichment=fold, overlapping_genes=";".join(sorted(ov)))
                rows.append(r)

        res = pd.DataFrame(rows)
        n_family = len(self.clusters) * len(terms)
        n_untested = max(n_family - len(res), 0)
        print(f"  {method_label()} over {n_family} cluster x disorder tests "
              f"({len(res)} with overlap, {n_untested} zero-overlap)")
        res["adjusted_p_value"] = adjust_pvalues(res["p_value"].values, n_untested=n_untested)
        self.n_family, self.n_tested = n_family, len(res)

        # gene level: every gene of a cluster inherits that cluster's top disorder (lowest p)
        top = res.sort_values(["p_value", "mean_combined_score"], ascending=[True, False]) \
                 .drop_duplicates("cluster_id").set_index("cluster_id")
        glev = []
        for cname, cgenes in self.clusters.items():
            if cname not in top.index:
                continue
            t = top.loc[cname]
            seeds = self.cluster_seed_mapping[cname]
            for g in cgenes:
                glev.append(dict(cluster_id=cname, gene=str(g).upper(), is_seed_gene=g in seeds,
                                 is_in_expression_data=True,
                                 cluster_combined_score=t["mean_combined_score"],
                                 cluster_fold_enrichment=t["fold_enrichment"],
                                 cluster_p_value=t["p_value"],
                                 cluster_adjusted_p_value=t["adjusted_p_value"],
                                 cluster_top_disease=t["disease"]))
        gdf = pd.DataFrame(glev)
        gdf["is_cluster_significant"] = gdf["cluster_adjusted_p_value"] < alpha
        print(f"  significant cluster x disorder pairs: {(res.adjusted_p_value < alpha).sum()}; "
              f"clusters whose top disorder is significant: {(top.adjusted_p_value < alpha).sum()}"
              f"/{len(top)}; genes in such clusters: {gdf.loc[gdf.is_cluster_significant, 'gene'].nunique()}")
        self.results, self.gene_results, self.top = res, gdf, top
        return res, gdf

    def write_report(self):
        alpha = get_alpha()
        sig = self.results[self.results.adjusted_p_value < alpha].sort_values("adjusted_p_value")
        with open(os.path.join(self.analysis_dir, "analysis_report.txt"), "w") as f:
            f.write("Orphanet Rare-Disease Enrichment (Orphadata en_product6.xml, local)\n")
            f.write("=" * 68 + "\n\n")
            f.write(f"PPI Source: {self.ppi_source}\nCluster Type: {self.cluster_type}\n")
            f.write(f"Orphadata file: {self.xml_file}\n")
            f.write(f"Associations kept: {sorted(KEEP_TYPES)}; status {sorted(KEEP_STATUS)}\n")
            f.write(f"Background: {len(self.universe)} multiplex network genes; "
                    f"{len(self.term_sets)}/{self.n_disorders_total} disorders with >= 1 network gene\n")
            f.write(f"Multiple testing: {method_label()}, alpha={alpha}, family = {self.n_family} "
                    f"cluster x disorder tests ({self.n_tested} with overlap)\n")
            f.write(f"Total clusters: {len(self.clusters)}\n\n")
            f.write(f"Significant cluster x disorder pairs: {len(sig)}\n")
            f.write(f"Clusters whose top disorder is significant: {(self.top.adjusted_p_value < alpha).sum()}\n\n")
            f.write("Top 25 significant pairs:\n")
            for _, r in sig.head(25).iterrows():
                f.write(f"  {r.cluster_id}: {r.disease}  q={r.adjusted_p_value:.2e}  "
                        f"overlap {r.overlap_count}/{r.cluster_size} ({r.overlapping_genes})\n")

    def run_analysis(self):
        if not self.load_hidef_clusters_multiplex():
            print("✗ Failed to load clusters")
            return False
        self.load_universe()
        res, gdf = self.analyze_enrichment()
        if res.empty:
            print("✗ No overlaps at all")
            return False
        save_results(res, gdf, self.analysis_dir, "orphanet_enrichr")
        self.write_report()
        print(f"✓ Orphanet results -> {self.analysis_dir}")
        return True


if __name__ == "__main__":
    import sys
    sys.exit(0 if OrphanetAnalyzer().run_analysis() else 1)
