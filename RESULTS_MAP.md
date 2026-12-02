# Where everything is (as of 1 Dec 2026)

All results use the PPI_builder network of 28 Oct 2026 (`00_inputs/ppi_network.pkl`).
Anything from the older network is in `archive/`.

## The three builds

The pipeline can build the cell-type layers three ways. `BUILD` in `run_env.sh` picks one
(`BUILD=pseudobulk_enriched bash submit_partA.sh`, same for Part B).

| Build | Genes in each layer | Folder names | Status |
|---|---|---|---|
| **specific** (`pseudobulk`, default) | marker log2FC > 0.25, FDR < 0.05 | no suffix: `08_spectral_analysis/` | complete, plus every extra analysis |
| **enriched** (`pseudobulk_enriched`) | marker log2FC > 0, FDR < 0.05 | `_enriched` suffix: `08_spectral_analysis_enriched/` | steps 2–12 only |
| **nonspec** (`pseudobulk_nonspec`) | expressed, no specificity filter | `_nonspec` suffix | steps 2–6 only (used by the step 13 comparison) |

Rule of thumb: **no suffix = specific**, `_enriched` = enriched.

## Steps 2–12, side by side

| Step | specific | enriched |
|---|---|---|
| 2 layers | `02_hdrg_multiplex/multiplex_2025hdrg_pseudobulk/` | `..._pseudobulk_enriched/` |
| 3–5 MultiXrank input | `04_multixrank_prep/multixrank_hetero_input_pseudobulk/` | `..._pseudobulk_enriched/` |
| 4 MultiXrank scores | `05_multixrank_results/multixrank_pseudo_results/` ¹ | `05_multixrank_results/multixrank_pseudobulk_enriched_results/` |
| 6 disease module | `06_disease_module/disease_module_output_pseudobulk/` | `..._pseudobulk_enriched/` |
| 6 exports | `06_disease_module/wwiznet_export/`, `datadivr/` | `wwiznet_export_enriched/`, `datadivr_enriched/` |
| 7 topology / interlayer | `07_analysis/topology_output/`, `interlayer_connectivity/` | `..._enriched/` |
| 7b layer LCC | `07b_layer_lcc_analysis/` | not run |
| 7d neighbours / seed profile | `07d_module_neighbors/`, `07d_seed_layer_profile/` | `..._enriched/` |
| 8 spectral | `08_spectral_analysis/` | `08_spectral_analysis_enriched/` |
| 9 Marchenko–Pastur | `09_marchenko_pastur/` | `09_marchenko_pastur_enriched/` |
| 10 validation nulls | `10_validation/` | `10_validation_enriched/` |
| 11 HiDeF | `11_hidef_module/` (clusters in `results_cpm/`) | `11_hidef_module_enriched/` |
| 12 hub removal | `12_hub_removal/` | `12_hub_removal_enriched/` |

¹ `multixrank_pseudo_results` is the specific build despite the odd name; it predates the build switch.

## Analyses run for the specific build only

| Analysis | Where | Note |
|---|---|---|
| Phenotype / proteomics / spatial enrichment | `phen/output/combined26_multiplex/`, `phen/plots/combined26_multiplex/` | "combined26" is a leftover label: this **is** the specific build on the new PPI (Nov 10) |
| HiDeF cluster-level null (11i) | `results/11i_null/nperms500_mx_20261111_0848/` (500 nulls) | `pilot_mx_20261110_1930/` is only the 3-null pilot |
| Multiplex vs single-layer | `11_hidef_module/results_cpm/compare_singlelayer/` | single layer = og_gene_set `ppi20261028` |

## Comparing builds (step 13)

| Folder | Compares |
|---|---|
| `13_specificity_comparison/results/` | specific vs **nonspec** |
| `13_specificity_comparison/results_enriched/` | specific vs **enriched** |

## Figures

| Folder | What |
|---|---|
| `deck_figure_scripts/deck_figures_pb/`, `deck_figure_scripts/deck_pb/` | **current** deck figures, specific build (Nov 23) |
| `presentation_figures/`, `presentation_figures_enriched/` | per-build presentation figures (Oct 21 – Nov 12) |
| `deck_figure_scripts/deck_figures/`, `deck_figure_scripts/figs/` | **old** (Oct 7–15, old PPI) |
