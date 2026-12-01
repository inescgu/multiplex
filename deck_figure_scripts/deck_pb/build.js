// Seminar deck rebuilt on the canonical pseudobulk build (log2FC > 0.25, FDR < 0.05).
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const IMG = path.join(__dirname, "img");
const ev = JSON.parse(fs.readFileSync(path.join(__dirname, "evidence48.json")));
const cross = fs.readFileSync(path.join(__dirname, "crosstype_by_gamma.csv"), "utf8")
  .trim().split("\n").slice(1).map(l => l.split(",").map(Number));

const BLUE = "0B4EA2", ORANGE = "E4572E", INK = "1F2A44", MUTED = "5B6577",
      CARD = "F0F4FB", GREY = "9AA5B8", LIGHT = "A9B9D6", WHITE = "FFFFFF";
const FONT = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5, as the original
pres.title = "Molecular Networks of Pain";
pres.author = "Ines Gerard-Ursin";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

const W = 13.333;
let n = 0;

function slide(title, notes, opts = {}) {
  const s = pres.addSlide();
  n += 1;
  s.background = { color: WHITE };
  if (title) {
    s.addText(title, { x: 0.45, y: 0.25, w: 12.4, h: opts.titleH || 1.25, fontFace: FONT, fontSize: opts.titleSize || 32,
      bold: true, color: BLUE, valign: "top", margin: 0, isTextBox: true, fit: "none" });
  }
  if (!opts.noNum) s.addText(String(n), { x: 12.3, y: 6.95, w: 0.6, h: 0.35, fontSize: 14, color: BLUE, align: "right", margin: 0, isTextBox: true });
  if (notes) s.addNotes(notes);
  return s;
}
function txt(s, text, x, y, w, h, o = {}) {
  s.addText(text, Object.assign({ x, y, w, h, fontFace: FONT, fontSize: 16, color: BLUE, valign: "top", margin: 0, isTextBox: true }, o));
}
function stat(s, big, label, x, y, w, o = {}) {
  txt(s, big, x, y, w, 0.75, { fontSize: o.bigSize || 40, bold: true, color: o.color || ORANGE });
  txt(s, label, x, y + 0.8, w, o.labelH || 0.9, { fontSize: o.labelSize || 14 });
}
function card(s, x, y, w, h) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: CARD }, line: { color: BLUE, width: 1 }, rectRadius: 0.08 });
}
function placeholder(s, x, y, w, h, what, orig) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "F6F7F9" }, line: { color: GREY, width: 1, dashType: "dash" } });
  txt(s, [{ text: what, options: { bold: true, breakLine: true } },
           { text: `Unchanged artwork: paste from the Oct 16 deck, slide ${orig}` }],
      x + 0.2, y + h / 2 - 0.4, w - 0.4, 0.8, { fontSize: 13, color: MUTED, align: "center", valign: "middle" });
}
function img(s, file, x, y, w, ratio) {
  s.addImage({ path: path.join(IMG, file), x, y, w, h: w / ratio });
}
function foot(s, text, y = 6.75) {
  txt(s, text, 0.45, y, 11.6, 0.5, { fontSize: 11, color: MUTED });
}
function numbered(s, items, x, y, w, h, size = 18) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: { type: "number" }, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontFace: FONT, fontSize: size, color: BLUE, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true });
}
const axisFont = { catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT, dataLabelFontFace: FONT, legendFontFace: FONT,
  catAxisLabelColor: INK, valAxisLabelColor: MUTED, dataLabelColor: INK, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  dataLabelFontSize: 11, valGridLine: { color: "E3E7EE", size: 0.5 }, catGridLine: { style: "none" } };

// ---------------------------------------------------------------- 1 title
{
  const s = slide(null, "Hello, my name is Ines, I'm a PhD student in the Menche group. This version of the seminar deck has every result rebuilt on the pseudobulk multiplex (log2FC > 0.25, FDR < 0.05; 18,429-gene PPI; consensus-filtered LIANA).", { noNum: true });
  s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: 9.6, y: 0, w: 3.733, h: 7.5, fill: { color: "EFEFF3" }, line: { color: "EFEFF3" }, flipH: true });
  txt(s, "Molecular Networks of Pain", 0.6, 2.7, 10.5, 1.0, { fontSize: 46, bold: true });
  txt(s, ["Ines Gerard-Ursin", "Ph.D. Student", "Menche Lab", "Started at CeMM: 16.09.2024", "Date: 16.10.2026 · results updated 23.11.2026"]
        .map((t, i, a) => ({ text: t, options: { breakLine: i < a.length - 1 } })), 0.6, 3.8, 8.5, 2.4, { fontSize: 22, color: "6E6478", paraSpaceAfter: 4 });
}

// ---------------------------------------------------------------- 2 overview
{
  const s = slide("Friday Seminar - Overview", "Since my last seminar, the Lancet paper from my Master's thesis has come out; I attended the European Pain School in Siena; and I was a top-ten contestant at Falling Walls Austria.");
  txt(s, "Why do we have Friday seminars?", 0.6, 1.3, 11, 0.4, { fontSize: 20, bold: true });
  numbered(s, ["To get feedback for my current and future computations/experiments", "To get faculty feedback for my seminar presentation style", "This is not a platform for praising past achievements"], 0.9, 1.85, 11.5, 1.4);
  txt(s, "Three things achieved since the program start:", 0.6, 3.6, 11, 0.4, { fontSize: 20, bold: true });
  numbered(s, ["Profiling vaccine attitudes and subsequent uptake in 1·1 million people in England: a nationwide cohort study. Matthew Whitaker, Joshua Elliott, Ines Gerard-Ursin, Graham S Cooke, Christl A Donnelly, Helen Ward, Paul Elliott, Marc Chadeau-Hyam. The Lancet. DOI: 10.1016/S0140-6736(25)01912-9",
    "Accepted to and attended the European Pain School in Siena 2026.", "Top 10 contestant at Falling Walls Austria."], 0.9, 4.15, 11.8, 2.6);
}

// ---------------------------------------------------------------- 3 burden
{
  const s = slide("Public health burden of chronic pain", "Chronic pain affects 10 to 40% of people, and only 5 to 10% recover in a given year, which puts it among the top ten drivers of disability worldwide. The main drug is still opioids. Chronic pain is pain lasting beyond three months, so to understand it, we start with acute pain.");
  s.addText(["10-40% global prevalence", "5-10% annual recovery rate", "Top 10 drivers of disability", "Top driver of opioid use, leading to addiction, overdose"]
    .map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
    { x: 0.6, y: 1.6, w: 6.2, h: 2.3, fontFace: FONT, fontSize: 20, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true });
  txt(s, "In order to understand chronic pain, we must look at its precursor.", 0.6, 4.1, 6.2, 0.9, { fontSize: 20 });
  txt(s, [{ text: "Burden of diseases with chronic pain", options: { bold: true, breakLine: true } }, { text: "Avg. DALYs per 100,000 people with chronic pain associated conditions 2021" }], 7.3, 1.4, 5.6, 1.0, { fontSize: 18 });
  placeholder(s, 7.3, 2.5, 5.6, 2.9, "World map of DALYs", 3);
  txt(s, "Chronic pain is any acute pain that lasts for more than three months, and chronic pain is not beneficial to survival.", 0.6, 5.6, 11.5, 0.8, { fontSize: 18 });
  foot(s, "Cao et al., Signal Transduct T (2024); Zimmer et al., Pain (2022); Cohen et al., Lancet (2021); Wylde et al., British Journal of Surgery (2017); Global Burden of Disease Collaborative Network, IHME (2024)", 6.55);
}

// ---------------------------------------------------------------- 4 axis
{
  const s = slide("Current understanding of the axis of pain", "A noxious stimulus triggers inflammatory mediators, which activate nerve fibers in the tissue. These fibers are the long arms of nociceptors, whose cell bodies sit in the dorsal root ganglia. Nearly every pain signal from the body passes through them, so the DRG is the first place a signal can be amplified or dampened. From there, the signal is relayed in the spinal cord and carried up to the brain. Glial cells interact throughout.");
  placeholder(s, 0.45, 1.4, 12.4, 4.9, "Pain-axis illustration with labels (stimulus → nerve fibres → DRG → spinal cord → brain)", 4);
  foot(s, "Jamieson et al., Pain (2014); Chen et al., Curr Rheumatol Rep (2019); Ma et al., J Integr Neurosci (2024); Dehghan et al., Front Mol Biosci (2024); Nasir et al., Neurosci Biobehav Rev (2025); Price et al., Nat Rev Neurosci (2018); Middleton et al., Nature (2025); Åkerblom et al., J Behav Med (2021); Perkins et al., Pain (2013)", 6.45);
}

// ---------------------------------------------------------------- 5 open questions
{
  const s = slide("Open questions run from components to applications", "We know a lot, but big questions remain. Components: a few hundred genes have causal evidence, but others likely take part. Processes: how they work together. Contexts: in which cell types they act. Applications: who develops chronic pain. Today covers the first three.");
  const cards = [["1", "Components", "Which genes?", "Some pain genes are known; others likely take part but remain untested.", "TODAY", "New candidate genes"],
    ["2", "Processes", "How do they work together?", "Signalling pathway integration; neuroinflammation and sensitization.", "TODAY", "Pain gene module and its clusters"],
    ["3", "Contexts", "In which neuron?", "Cell-type specificity, e.g. of sodium channels; the contradictory role of CGRP in acute pain.", "TODAY", "One network per DRG neuron type"],
    ["4", "Applications", "Who becomes chronic?", "No predictive biomarkers for chronification; opioids remain the main treatment.", "LATER", "Aims 2 and 3"]];
  cards.forEach((c, i) => {
    const x = 0.45 + i * 3.2;
    card(s, x, 1.55, 2.75, 4.9);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.8, w: 0.38, h: 0.38, fill: { color: BLUE }, line: { color: BLUE } });
    txt(s, c[0], x + 0.2, 1.8, 0.38, 0.38, { fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, c[1], x + 0.7, 1.8, 1.95, 0.4, { fontSize: 19, bold: true, valign: "middle" });
    txt(s, c[2], x + 0.2, 2.45, 2.4, 0.8, { fontSize: 19, bold: true, color: ORANGE });
    txt(s, c[3], x + 0.2, 3.3, 2.4, 1.6, { fontSize: 15 });
    txt(s, c[4], x + 0.2, 5.15, 2.4, 0.3, { fontSize: 12, bold: true, color: c[4] === "TODAY" ? ORANGE : GREY });
    txt(s, c[5], x + 0.2, 5.5, 2.4, 0.8, { fontSize: 15, bold: true });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.85, y: 3.85, w: 0.28, h: 0.3, fill: { color: ORANGE }, line: { color: ORANGE } });
  });
}

// ---------------------------------------------------------------- 6 project structure
{
  const s = slide("Project structure", "In the bigger picture, this is Aim 1: the map of pain genes, last time on one general network, today in cell-type networks. Aims 2 and 3 compare acute, chronic and insensitivity maps and test them in population data.");
  placeholder(s, 0.45, 1.35, 12.4, 5.3, "Aims 1–3 diagram (nonspecific / cell-specific axis, acute vs chronic vs insensitivity, population data)", 6);
}

// ---------------------------------------------------------------- 7 question
{
  const s = slide("The question for today", "Which pain genes act together, and in which sensory neuron types? Three steps: build one network per neuron type, find new candidate genes, and check whether last time's clusters hold up.");
  txt(s, "Which pain genes act together, and in which sensory neuron types?", 1.2, 2.0, 10.9, 1.6, { fontSize: 38, bold: true, align: "center", valign: "middle" });
  txt(s, "WHAT TO EXPECT", 0.6, 4.25, 4, 0.3, { fontSize: 13, bold: true, color: ORANGE });
  ["Build one network per DRG neuron type", "Find candidate genes that link known pain genes across neuron types", "Check whether pain gene clusters hold up within single neuron types"].forEach((t, i) => {
    const x = 0.6 + i * 4.15;
    card(s, x, 4.7, 3.85, 1.3);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 5.0, w: 0.38, h: 0.38, fill: { color: BLUE }, line: { color: BLUE } });
    txt(s, String(i + 1), x + 0.2, 5.0, 0.38, 0.38, { fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, t, x + 0.75, 4.85, 2.95, 1.05, { fontSize: 16, valign: "middle" });
  });
}

// ---------------------------------------------------------------- 8 single network recap
{
  const s = slide("Pain genes on the protein interaction network form a functionally coherent module with distinct clusters", "A reminder of where I left off: known pain genes on the protein interaction network, expanded by random walk with restart, gave one module of 1,128 genes, enriched for drug targets and pain phenotypes. Keep cluster 6 in mind: 75 genes, called C-LTMRs by the spatial data. The limitation: this treats the whole DRG as one cell. (Single-network results are unchanged; they do not depend on the multiplex rebuild.)");
  placeholder(s, 0.45, 1.6, 12.4, 4.2, "Single-network module and cluster enrichment lollipop (unchanged prior work)", 8);
  txt(s, "Random walk with restart expansion gives us a dense, robustly connected module of 1,128 genes, enriched for drug targets, pain drug targets and phenotypic pain genes.", 0.6, 5.9, 12, 0.6, { fontSize: 16 });
  txt(s, "But this models the pain genes as acting in a single cell.", 0.6, 6.5, 12, 0.4, { fontSize: 16, bold: true, color: ORANGE });
}

// ---------------------------------------------------------------- 9 overlay
{
  const s = slide("We overlay gold-standard pain genes on a nociceptor atlas", "Two datasets go in. The seeds are the 408 gold-standard pain genes from Zhao et al. 2024; 375 of them are on the new 18,429-gene interactome. The neurons come from the human DRG atlas: about 54,000 neurons from 126 donors, in 22 neuron types. NEW: a gene joins a neuron type's network only if it is reliably expressed there across donors (≥5 CPM and ≥10% of cells in ≥50% of donor blocks) AND specific to it: pseudobulk edgeR, paired by donor block, log2FC > 0.25 and FDR < 0.05 against all other neuron types combined. This replaces the cell-level Wilcoxon test, which treated cells, not donors, as replicates.", { titleH: 0.8, titleSize: 29 });
  const boxes = [["Pain Genes Database (PGD)", "Transgenic mouse phenotypes"], ["DOLORisk Priority Group", "Causal variants in neuropathic pain families"]];
  boxes.forEach((b, i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6 + i * 3.9, y: 1.2, w: 3.6, h: 1.05, fill: { color: CARD }, line: { color: BLUE, width: 1 } });
    txt(s, [{ text: b[0], options: { bold: true, breakLine: true } }, { text: b[1] }], 0.75 + i * 3.9, 1.27, 3.35, 0.95, { fontSize: 15 });
  });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 2.45, w: 7.5, h: 0.85, fill: { color: BLUE }, line: { color: BLUE } });
  txt(s, [{ text: "Zhao et al. 2024", options: { bold: true, breakLine: true } }, { text: "Compiled and scored the gold-standard set" }], 0.75, 2.5, 7.2, 0.75, { fontSize: 15, color: WHITE });
  stat(s, "408", "gold-standard genes", 1.6, 3.45, 2.5);
  txt(s, "→", 3.9, 3.55, 0.6, 0.6, { fontSize: 26 });
  stat(s, "375", "exist in our interactome (18,429 genes)", 4.6, 3.45, 3.5);
  stat(s, "53,596", "sensory neurons", 0.6, 4.95, 2.4);
  stat(s, "126", "donors", 3.1, 4.95, 1.6);
  stat(s, "22", "cell types", 4.8, 4.95, 1.6);
  card(s, 8.55, 1.2, 4.35, 4.25);
  txt(s, "How a gene enters a neuron type's network (NEW)", 8.75, 1.32, 4.0, 0.6, { fontSize: 15, bold: true, color: ORANGE });
  s.addText([
    { text: "Expressed: ≥ 5 CPM and in ≥ 10% of that type's cells, in ≥ 50% of donor blocks", options: { bullet: true, breakLine: true } },
    { text: "Specific: log2FC > 0.25 vs all other neuron types (pseudobulk edgeR, paired by donor block)", options: { bullet: true, breakLine: true } },
    { text: "Significant: FDR < 0.05", options: { bullet: true, breakLine: true } },
    { text: "Donors, not cells, are the replicates", options: { bullet: true } }],
    { x: 8.75, y: 1.95, w: 4.0, h: 3.4, fontFace: FONT, fontSize: 14, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true });
  placeholder(s, 8.55, 5.55, 4.35, 1.2, "Atlas panels (spine, sex, age, UMAP)", 9);
  foot(s, "Zhao et al., Bioinf Adv (2024); Bhuiyan et al., biorxiv (2025)", 6.85);
}

// ---------------------------------------------------------------- 10 multiplex
{
  const s = slide("We approximate the DRG as a heterogenous multiplex: one network per neuron type", "Each neuron is wrapped in glial cells; ideally we'd link neuron types through the glia. The glia atlas isn't published yet, so instead I build a heterogeneous multiplex: one network per neuron type, stacked, with three kinds of links. Within a neuron type, protein interactions. Between neuron types, predicted ligand–receptor signalling, now filtered by LIANA consensus score. And from each neuron type to the full interactome, the same gene, as a bridge for the walk.");
  card(s, 0.45, 1.6, 4.6, 4.6);
  txt(s, "What is a heterogeneous multiplex?", 0.65, 1.75, 4.2, 0.8, { fontSize: 20, bold: true });
  txt(s, "One network per neuron type, with different gene sets per neuron depending on what genes that type specifically expresses.", 0.65, 2.55, 4.2, 1.1, { fontSize: 15 });
  txt(s, "Three kinds of links", 0.65, 3.7, 4.2, 0.35, { fontSize: 15, bold: true, color: ORANGE });
  txt(s, [{ text: "Within a neuron type: ", options: { bold: true } }, { text: "protein interactions", options: { breakLine: true } },
           { text: "Between neuron types: ", options: { bold: true } }, { text: "ligand–receptor signalling (LIANA, consensus-filtered)", options: { breakLine: true } },
           { text: "Neuron type to full interactome: ", options: { bold: true } }, { text: "the same gene (identity), used as a connector" }], 0.65, 4.1, 4.2, 2.0, { fontSize: 14, paraSpaceAfter: 6 });
  placeholder(s, 5.3, 1.6, 7.6, 4.6, "Neurons / SGCs / DRG and interactome–neuron illustrations", 10);
  foot(s, "DRG = dorsal root ganglion, SGC = satellite glial cell. Hanani et al., Nature Reviews Neurosci (2020); Dimitrov et al., Nature Cell Bio (2024); Zhao et al., Nature Comms (2023); Wangzhao et al., Science Signaling (2021)", 6.45);
}

// ---------------------------------------------------------------- 11 layers
{
  const s = slide("22 dense neuron-type networks, one sparse bridge", "What the multiplex looks like once it's built. The full interactome, our bridge, is 12 to 16 times larger than a neuron-type network and about twice as sparse. With the specificity filter the layers are smaller than in October: A-fiber networks average 1,549 genes, C-fiber 1,157 (October: 1,843 and 2,323). A fibers are thick, insulated and fast: touch, body position and sharp pain. C fibers are thin, slow: burning pain, heat and itch. A- and C-fiber networks now have similar density (0.0041 vs 0.0038). Ligand–receptor wiring between fiber groups is still denser than within them.", { titleH: 0.8 });
  img(s, "fig12a_layer_scale.png", 0.45, 1.25, 7.3, 2.11);
  s.addText([
    { text: "The full interactome is 12–16× larger and about 2× sparser than a neuron-type network.", options: { bullet: true, breakLine: true } },
    { text: "A-fiber networks are larger than C-fiber networks (1,549 vs 1,157 genes on average); in October it was the reverse (1,843 vs 2,323).", options: { bullet: true, breakLine: true } },
    { text: "Density is now similar (0.0041 vs 0.0038); October: 0.0067 vs 0.0035.", options: { bullet: true } }],
    { x: 0.6, y: 4.95, w: 7.1, h: 1.8, fontFace: FONT, fontSize: 15, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 5, isTextBox: true });
  txt(s, "Cross-fiber wiring is denser than within-fiber wiring", 8.1, 1.25, 4.8, 0.4, { fontSize: 15, bold: true });
  img(s, "heatmap_fibertype_scored_density.png", 8.55, 1.75, 4.0, 0.986);
  txt(s, "Scored ligand–receptor edges per 10⁶ possible gene pairs: A–C 46.8, A–A 21.1, C–C 16.5.", 8.1, 5.9, 4.8, 0.6, { fontSize: 12, color: MUTED });
}

// ---------------------------------------------------------------- 12 LCC
{
  const s = slide("Pain genes beat chance in every neuron type", "First test, the same as last time but in every neuron type: do pain genes connect to each other more than chance? I measure the largest connected component of the pain genes and compare it to 1,000 random gene sets with the same connectivity. All 22 neuron types are significant. The ranking changed with the new layers: strongest now in C-NP.SST (z = 20.7), A-PEP.NTRK3/S100A16 (19.5) and Ab-LTMR.CCKAR; weakest in ATF3, C-PEP.TAC1/CACNG5, Ab-LTMR.NSG2 and A-Propr.PCDH8 (z ≈ 3). In October the touch and proprioceptor layers were the weakest; that pattern no longer holds.", { titleH: 0.8 });
  img(s, "fig_lcc_by_celltype.png", 0.6, 1.1, 5.85, 0.988);
  stat(s, "22 of 22", "neuron types: the pain genes' largest connected piece is bigger than in 1,000 degree-matched random sets (p < 0.05)", 7.0, 1.6, 5.6, { labelH: 1.0 });
  stat(s, "z = 21", "strongest: C-NP.SST, then A-PEP.NTRK3/S100A16 (19.5) and Ab-LTMR.CCKAR", 7.0, 3.3, 5.6);
  stat(s, "z ≈ 3", "weakest: ATF3, C-PEP.TAC1/CACNG5, Ab-LTMR.NSG2, A-Propr.PCDH8. Still significant.", 7.0, 5.0, 5.6);
}

// ---------------------------------------------------------------- 13 RWR
{
  const s = slide("To link pain genes across neuron types, the random walk can step through the full interactome", "Next, I look for genes that link the pain genes across neuron types, again with a random walk with restart. At each step, the walker either jumps back to a pain gene, moves within a neuron type, crosses to another through a signalling edge, or steps onto the interactome. Genes it visits often are close to many pain genes.");
  placeholder(s, 0.45, 1.6, 12.4, 4.6, "Random-walk illustration (layers C-NP.SST / A-LTMR.TAC3 / ATF3 / interactome)", 13);
  txt(s, "Restart probability = 0.7; equal transition probabilities across neuron types and edge types", 0.6, 6.3, 11, 0.4, { fontSize: 15 });
  foot(s, "Baptista et al., BMC Bioinf (2024)", 6.8);
}

// ---------------------------------------------------------------- 14 module
{
  const s = slide("Linking all pain genes yields a 2,992-gene module", "I add genes in order of their random-walk score until all the reachable pain genes are connected. That gives 2,992 unique genes, as 6,956 gene-in-neuron-type nodes: smaller than October's 4,203 genes, because each layer now holds only specific genes. Two things changed in the wiring. 37% of links now run between neuron types (October: 9%), mostly ligand–receptor edges. And 481 nodes now sit on the interactome bridge, so not every module gene is specific to a neuron type any more.", { titleH: 0.8 });
  stat(s, "2,992", "unique genes (6,956 gene-in-neuron-type nodes, out of 47,726 possible)", 0.6, 1.2, 5.6, { bigSize: 44 });
  stat(s, "28,521", "links (12,795 unique gene pairs, out of 448,634 possible)", 0.6, 2.75, 5.6, { bigSize: 44 });
  stat(s, "232", "unique seed genes reached, as 840 of 854 seed nodes", 0.6, 4.3, 5.6, { bigSize: 44 });
  card(s, 6.6, 1.25, 6.25, 2.55);
  txt(s, "Where the links run", 6.8, 1.35, 5.9, 0.4, { fontSize: 16, bold: true });
  s.addTable([
    [{ text: "Link type", options: { bold: true } }, { text: "Links", options: { bold: true, align: "right" } }, { text: "Share", options: { bold: true, align: "right" } }],
    ["Within a neuron type (PPI)", { text: "18,059", options: { align: "right" } }, { text: "63%", options: { align: "right" } }],
    ["Between types: ligand–receptor", { text: "8,847", options: { align: "right" } }, { text: "31%", options: { align: "right" } }],
    ["Between types: identity (same gene)", { text: "1,615", options: { align: "right" } }, { text: "6%", options: { align: "right" } }]],
    { x: 6.8, y: 1.8, w: 5.85, colW: [3.65, 1.2, 1.0], fontFace: FONT, fontSize: 13, color: BLUE, rowH: 0.36, border: { type: "none" }, margin: 0.03 });
  txt(s, "October: 91% within, 9% between, no identity links. 481 module nodes now sit on the interactome bridge.", 6.8, 3.25, 5.9, 0.5, { fontSize: 12, color: MUTED });
  placeholder(s, 6.6, 4.0, 6.25, 2.75, "Module render by neuron type (datadivr): needs re-rendering for the new module", 14);
}

// ---------------------------------------------------------------- 15 tiers
{
  const s = slide("356 of the 2,766 genes added by the random walk are specific to a neuron type", "That's almost 2,800 new genes, so I prioritise by two things. Specificity: is the gene among the most strongly enriched markers of its neuron type? And connectivity: is it a hub within that neuron type, or only on the general interactome? Tier A is both, A star gets its connectivity from the general interactome, and B is specific only. That leaves 356 candidates: 20 A, 43 A star, 293 B. Correction to the Nov 10 update: the walk also adds seed genes in neuron types where they were not seeded; 77 of the earlier 433 were such seed genes and are excluded here.", { titleH: 1.25 });
  txt(s, [{ text: "2,766 non-seed genes added by the walk → 356 candidates. ", options: { bold: true } },
           { text: "Tier C (610) are hubs without neuron-type specificity; F (1,726) are neither; E (74) sit only on the interactome. None are followed up." }], 0.6, 1.6, 5.6, 1.4, { fontSize: 14 });
  img(s, "fig17a_tier_breakdown.png", 0.45, 3.0, 5.9, 1.612);
  [["Tier A", "Specific gene, well connected where seeds are enriched", BLUE, "20"], ["Tier A*", "Specific gene, connected, interactome hub", BLUE, "43"], ["Tier B", "Specific gene, not well connected", ORANGE, "293"]].forEach((t, i) => {
    const y = 1.65 + i * 0.85;
    s.addShape(pres.shapes.RECTANGLE, { x: 6.7, y, w: 1.35, h: 0.6, fill: { color: t[2] }, line: { color: t[2] } });
    txt(s, t[0], 6.7, y, 1.35, 0.6, { fontSize: 17, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, `${t[3]} · ${t[1]}`, 8.2, y + 0.1, 4.7, 0.5, { fontSize: 14 });
  });
  card(s, 6.7, 4.35, 6.15, 2.35);
  s.addText([
    { text: "Specific expression: ", options: { bold: true } }, { text: "log2FC in the top 10% of that neuron type's markers (all markers already pass log2FC > 0.25, FDR < 0.05). Replaces October's 95th percentile + ≥30% more cells.", options: { breakLine: true } },
    { text: "Well connected: ", options: { bold: true } }, { text: "degree above the 90th percentile within that neuron type", options: { breakLine: true } },
    { text: "Interactome hub: ", options: { bold: true } }, { text: "degree above the 90th percentile on the full interactome", options: { breakLine: true } },
    { text: "Seed-enriched neuron type: ", options: { bold: true } }, { text: "seeds over-represented among its markers (Fisher, BH q < 0.05): 12 of 22 types" }],
    { x: 6.85, y: 4.45, w: 5.9, h: 2.2, fontFace: FONT, fontSize: 12, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 3, isTextBox: true });
}

// ---------------------------------------------------------------- 16 heatmap
{
  const s = slide("Candidates are scattered across subtypes", "Here are 30 of the 356, the top 30 by consistency score. Columns are genes, rows are neuron types, and the darker the cell, the higher the gene ranks among that type's markers. They spread across neuron types, and each has a cell-type address. Note the A-beta LTMR and proprioceptor block on the left: several candidates (SYT2, WFS1, NEFL, ATP1A1, KCNA2) are shared across the large-diameter types.", { titleH: 0.8 });
  img(s, "fig17b_candidate_heatmap.png", 0.6, 1.15, 12.1, 2.168);
  foot(s, "Top 30 of 356 candidates by consistency score (seed genes excluded). Grey = not among the layer's significantly expressed genes.", 6.85);
}

// ---------------------------------------------------------------- 17 evidence table
{
  const s = slide("48 of October's 82 candidates remain; 308 new ones are not yet literature-scored", "How much is known about the candidates? The October literature scoring carries over for the 48 genes that are still candidates; the other 34 dropped out under the stricter specificity filter, among them PLXND1, ALKAL2, KCND3 and SCN3B. Rows are the strongest experimental evidence for each gene, columns a separate PubMed co-mention check; orange means the two disagree. 27 of the 48 have never been tested for pain. The 308 new candidates still need the same PubMed and LLM pass.", { titleH: 1.25 });
  const nowA = new Set(["HPCA", "LY6H", "LITAF", "NTRK3", "SLC10A6", "CDH1", "FHL2", "HSD17B13", "CREB3L1", "RAMP3", "GPM6A", "SYT2"]);
  const rowsDef = [[4, "Causal in rodent"], [3, "Mechanism, no pain endpoint"], [2, "Correlative, pain/injury model"], [1, "Marker / expression only"], [0, "Never tested for pain"]];
  const colsDef = ["0", "3", "2", "1"];
  const hdr = [{ text: "Evidence tier", options: { bold: true, color: WHITE, fill: { color: BLUE } } },
    ...["No PubMed co-mention", "Weak terms only", "Abstract + pain term", "Title + pain term"].map(t => ({ text: t, options: { bold: true, color: WHITE, fill: { color: BLUE } } }))];
  const disagree = (t, c) => (t === 0 && (c === "1" || c === "2")) || (t >= 3 && (c === "3" || c === "0"));
  const body = rowsDef.map(([t, name]) => {
    const total = colsDef.reduce((a, c) => a + (ev[`${t}|${c}`] || []).length, 0);
    return [{ text: [{ text: `${t} `, options: { bold: true, color: t >= 4 ? ORANGE : BLUE } }, { text: name, options: { bold: true } }, { text: ` (n=${total})`, options: { color: MUTED } }] },
      ...colsDef.map(c => {
        const g = (ev[`${t}|${c}`] || []).map(x => x[0]);
        const runs = g.length ? g.map((x, i) => ({ text: x + (i < g.length - 1 ? "  " : ""), options: nowA.has(x) ? { bold: true, color: BLUE } : { color: INK } })) : [{ text: "–", options: { color: GREY } }];
        return { text: runs, options: disagree(t, c) && g.length ? { fill: { color: "FBE3DA" } } : {} };
      })];
  });
  s.addTable([hdr, ...body], { x: 0.45, y: 1.6, w: 12.4, colW: [2.9, 2.1, 2.5, 2.6, 2.3], fontFace: FONT, fontSize: 12, color: INK,
    border: { type: "solid", pt: 0.75, color: "C9D3E6" }, valign: "middle", margin: 0.06, rowH: [0.45, 0.6, 0.6, 0.6, 0.7, 1.15] });
  foot(s, "Bold blue = tier A / A* in the new build (12). Orange cell = evidence tier and PubMed signal disagree. Evidence tiers from October (14 read by hand, rest LLM-rated); see appendix.", 6.6);
}

// ---------------------------------------------------------------- 18 hidef
{
  const s = slide("We keep the clusters that persist across many zoom levels", "Last question: are clusters of pain genes specific to one neuron type, or shared? Clustering normally means choosing a resolution, so instead I cluster 200 times across 40 resolutions and keep the clusters that persist. Technically that's Leiden followed by HiDeF. Same recipe as October, run on the new module: 6,956 nodes and 28,521 links, of which 37% now run between neuron types.");
  const steps = [["Build one map", "6,956", "gene-in-neuron-type nodes and 28,521 links. Neuron types are joined by bridges (37% of links).", "Supra-graph of cell_type::gene nodes; protein interaction, ligand–receptor and identity edges."],
    ["Zoom through scales", "200", "pictures: 40 zoom levels, 5 repeats each, from a few big clusters to many small ones.", "Leiden, CPM quality function, γ = 8.3e-4 to 0.9, ω = 1."],
    ["Keep what persists", "0-200", "persistence = how many pictures a cluster appears in. Clusters nest: broad parents, specific children.", "HiDeF consensus (Jaccard ≥ 0.75, χ = 5, p = 75%), weave() into a DAG. 2,375 clusters."]];
  steps.forEach((st, i) => {
    const x = 0.45 + i * 4.2;
    card(s, x, 1.55, 3.85, 4.5);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.75, w: 0.4, h: 0.4, fill: { color: BLUE }, line: { color: BLUE } });
    txt(s, String(i + 1), x + 0.2, 1.75, 0.4, 0.4, { fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, st[0], x + 0.75, 1.75, 2.9, 0.4, { fontSize: 19, bold: true, valign: "middle" });
    txt(s, st[1], x + 0.25, 2.35, 3.4, 0.8, { fontSize: 46, bold: true, color: ORANGE });
    txt(s, st[2], x + 0.25, 3.2, 3.4, 1.4, { fontSize: 15 });
    txt(s, "IN TECHNICAL TERMS", x + 0.25, 4.7, 3.4, 0.3, { fontSize: 11, bold: true, color: ORANGE });
    txt(s, st[3], x + 0.25, 5.0, 3.4, 0.95, { fontSize: 12 });
    if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 3.9, y: 3.6, w: 0.25, h: 0.35, fill: { color: ORANGE }, line: { color: ORANGE } });
  });
  txt(s, "Question: are clusters of pain genes specific to one neuron type, or shared across neuron types?", 0.6, 6.3, 11.5, 0.4, { fontSize: 15, bold: true });
}

// ---------------------------------------------------------------- 19 cluster 6
{
  const s = slide("Cluster 6 still splits across neuron types, but OPRM1 now clusters with its ligands across them", "Remember cluster 6: 75 genes, called C-LTMRs. 39 come back in the multiplex (October: 38), and they still split: clusters in 19 neuron types plus the interactome bridge each hold 2 to 12 of them. What changed is OPRM1. In October it sat in different clusters in silent nociceptors and A-beta nociceptors. Now its seven copies, one per neuron type, sit in one cross-cell-type cluster (persistence 58) with OPRD1 and the opioid peptide genes PENK, PDYN and POMC. That is the identity and ligand–receptor bridges at work: an opioid-signalling unit that spans neuron types. KCNJ6 (GIRK2) still keeps different company: with RPRM, EBP and PTGES in C-LTMRs, with APOD and RPRM in RXFP1 warmth neurons. These are hypotheses about which neighbours matter where, not findings. The October network figure needs re-drawing for this build.", { titleH: 1.25 });
  const rows = [["A-PEP.NTRK3/S100A16", "3-1 · 92 nodes · p 29", "C2CD2L LPAR3 PTGES MGST3 PLP1 KCNA1 +6"],
    ["A-Propr.HAPLN4", "2-13 · 95 · p 44", "APOD CREB3 KCNA1 MGST3 PLP1 HMOX2 +6"],
    ["Ab-LTMR.ETV1", "2-22 · 73 · p 20", "CISD2 KCNA1 MGST3 PTGES RETREG3 +6"],
    ["Ab-LTMR.CCKAR", "4-22 · 20 · p 14", "CISD2 EBP KCNA1 MGST3 TMX2 +4"],
    ["C-NP.SST", "4-33 · 19 · p 9", "CREB3L1 EMP1 PLP1 RPRM STOM +2"],
    ["C-PEP.TAC1/CHRNA3", "3-39 · 27 · p 17", "BET1 EMP1 RPRM STOM VAMP2 VAMP3"],
    ["C-PEP.TAC1/CACNG5", "2-55 · 23 · p 49", "EBP PMP22 RPRM TMEM179B VAMP3"],
    ["C-LTMR.CDH9", "4-18 · 27 · p 63", "KCNJ6 RPRM EBP PTGES"],
    ["C-Thermo.RXFP1", "3-63 · 17 · p 71", "KCNJ6 APOD RPRM"],
    ["ATF3", "3-33 · 38 · p 10", "CREB3L1 EBP FAM3C KCNA1 PLPP6 +1"],
    ["+ 9 more neuron types and the interactome bridge", "", ""]];
  s.addTable([[{ text: "Neuron type", options: { bold: true, color: WHITE, fill: { color: BLUE } } }, { text: "Cluster · size · persistence", options: { bold: true, color: WHITE, fill: { color: BLUE } } }, { text: "Cluster-6 genes inside", options: { bold: true, color: WHITE, fill: { color: BLUE } } }],
    ...rows.map(r => r.map((c, j) => ({ text: c, options: { color: j === 0 ? BLUE : INK, bold: j === 0, italic: r[1] === "" } })))],
    { x: 0.45, y: 1.6, w: 8.2, colW: [2.45, 2.2, 3.55], fontFace: FONT, fontSize: 11, border: { type: "solid", pt: 0.5, color: "D5DCEA" }, rowH: 0.36, margin: 0.04, valign: "middle" });
  card(s, 8.95, 1.6, 3.9, 2.45);
  txt(s, "OPRM1: one cross-type cluster", 9.15, 1.72, 3.5, 0.4, { fontSize: 16, bold: true, color: ORANGE });
  txt(s, "Cluster 3-57 (17 nodes, persistence 58): OPRM1 in 7 neuron types + OPRD1, PENK, PDYN, POMC. October: separate clusters with EMP1/RPRM and C2CD2L/LPAR3.", 9.15, 2.15, 3.5, 1.8, { fontSize: 13 });
  card(s, 8.95, 4.25, 3.9, 2.25);
  txt(s, "KCNJ6 (GIRK2): still splits", 9.15, 4.37, 3.5, 0.4, { fontSize: 16, bold: true, color: ORANGE });
  txt(s, "C-LTMR.CDH9 with RPRM, EBP, PTGES; C-Thermo.RXFP1 with APOD, RPRM. Not in a cluster in A-Propr.EPHA3 any more.", 9.15, 4.8, 3.5, 1.6, { fontSize: 13 });
  foot(s, "Smallest single-type cluster per neuron type holding ≥ 2 cluster-6 genes (≤ 150 nodes). 39 of 75 cluster-6 genes are in the multiplex module.", 6.6);
}

// ---------------------------------------------------------------- 20 summary
{
  const s = slide("Friday Seminar - Summary and Feedback", "Three results on the rebuilt multiplex. Pain genes are more connected than chance in all 22 neuron types. The walk gives 356 candidates with a neuron-type address; 48 carry over from October, 27 of those never tested for pain, and 308 are new and not yet scored. And cluster 6 still splits across neuron types, but OPRM1 now groups with its opioid ligands across neuron types. I'd love your input on four things.");
  txt(s, "Results", 0.6, 1.3, 11, 0.4, { fontSize: 20, bold: true });
  numbered(s, ["Pain genes stay more connected than chance in each of the 22 DRG neuron types",
    "356 candidate genes, each assigned to a neuron type; 48 carry over from October (27 never tested for pain), 308 are new and not yet literature-scored",
    "Single-network cluster 6 still splits across 19 neuron types, but OPRM1 now clusters with OPRD1, PENK, PDYN and POMC across 7 neuron types"], 0.9, 1.8, 11.8, 2.3);
  txt(s, "Where I need your input", 0.6, 4.15, 11, 0.4, { fontSize: 20, bold: true });
  numbered(s, ["How can I strengthen my gene scoring criteria? What are additional things to include/exclude?", "What are some orthogonal validations I can run on my findings?",
    "What specific characteristics and quality criteria should I use to cultivate and classify my phenotypic gene sets for acute and chronic (neuropathic) pain?", "Do you have data?"], 0.9, 4.65, 11.8, 2.2, 17);
}

// ---------------------------------------------------------------- 21 thanks
{
  const s = slide(null, "So: pain genes survive the split into 22 cell types, 356 candidates have a cell-type address, and opioid signalling now shows up as one unit across neuron types. Next is the same map for insensitivity, acute and chronic pain.");
  placeholder(s, 0, 0, W, 7.5, "Team photo with 'thank you LBI-NetMed'", 21);
  txt(s, "thank you\nLBI-NetMed", 0.6, 0.5, 6, 1.8, { fontSize: 44, bold: true });
  txt(s, "+ Andreas Angermayer, Matthew Spencer, Manuela Schmidt, Michael J.M. Fischer", 0.6, 6.8, 12, 0.5, { fontSize: 20, bold: true });
}

// ================================================================= APPENDIX
// ---------------------------------------------------------------- 22 DRG glia
{
  const s = slide("Pain-sensing neurons sit in the dorsal root ganglion, each wrapped in glial cells", "Why the DRG? It is where signals from the body pass through the first-order neurons before reaching the spinal cord, and where a lot of current drug development happens: suzetrigine blocks Nav1.8, expressed in exactly these neurons. Each neuron's cell body is wrapped in satellite glial cells. The non-neuronal atlas is still in revision, so for now we approximate the DRG with its 22 neuron types.");
  placeholder(s, 0.45, 1.6, 7.6, 4.6, "DRG section, SGC sheath schematic, neurons/SGCs illustration", 22);
  txt(s, [{ text: "The DRG", options: { bold: true } }, { text: " holds the cell bodies of the sensory neurons that first detect pain.", options: { breakLine: true } },
           { text: "Satellite glial cells", options: { bold: true } }, { text: " wrap each neuron and mediate communication between neurons.", options: { breakLine: true } },
           { text: "Ideally", options: { bold: true, color: ORANGE } }, { text: " we would model neurons and glia together. The human non-neuronal atlas is still in review, so today we approximate the DRG with its " }, { text: "22 neuron types", options: { bold: true } }, { text: "." }],
      8.4, 1.6, 4.5, 4.2, { fontSize: 17, paraSpaceAfter: 12 });
  foot(s, "DRG = dorsal root ganglion, SGC = satellite glial cell. Hanani et al., Nature Reviews Neurosci (2020)", 6.6);
}

// ---------------------------------------------------------------- 23 immune seeds
{
  const s = slide("Immune genes are the largest group of seed genes", "Unchanged: the seed list is the same 408 genes. The largest group is immune system process (67), ahead of transmembrane transport (56) and transcription regulation (38). The multiplex is built from neurons only, so an immune gene enters only where a neuron type expresses it, and with the new specificity filter, only where it is specifically expressed.", { titleH: 0.8 });
  txt(s, "All 408 seed genes by primary Gene Ontology biological process", 0.6, 1.05, 11, 0.35, { fontSize: 14 });
  const labels = ["other (25 terms)", "cell adhesion", "cell differentiation", "inflammatory response", "circulatory system process", "lipid metabolic process", "nervous system process", "anatomical structure development", "signaling", "transcription regulation", "transmembrane transport", "immune system process"];
  const vals = [72, 9, 10, 10, 17, 21, 24, 28, 32, 38, 56, 67];
  s.addChart(pres.charts.BAR, [{ name: "Seed genes", labels, values: vals }], Object.assign({ x: 0.45, y: 1.45, w: 7.6, h: 5.0, barDir: "bar",
    chartColors: [BLUE], showValue: true, dataLabelPosition: "outEnd", valAxisHidden: true, showLegend: false, barGapWidthPct: 45 }, axisFont, { valGridLine: { style: "none" } }));
  card(s, 8.5, 1.6, 4.35, 4.0);
  txt(s, "67 of 408", 8.75, 1.8, 3.9, 0.7, { fontSize: 36, bold: true, color: ORANGE });
  txt(s, [{ text: "seed genes (16%) are annotated to immune system process.", options: { breakLine: true } }, { text: " ", options: { breakLine: true } },
           { text: "The limitation: ", options: { bold: true } }, { text: "the multiplex is built from neurons only, so an immune gene enters the model only where a neuron type specifically expresses it.", options: { breakLine: true } }, { text: " ", options: { breakLine: true } },
           { text: "Next version: ", options: { bold: true } }, { text: "add the non-neuronal DRG cells once that atlas is published." }], 8.75, 2.55, 3.9, 3.0, { fontSize: 14 });
}

// ---------------------------------------------------------------- 24 clusters single type
{
  const s = slide("Most clusters sit in a single neuron type, fewer than before", "In the multiplex, 73% of the 2,375 groups contain genes from one neuron type only; October had 93.5%. The drop fits the wiring: 37% of links now run between neuron types, against 9% before. A different algorithm, Infomap, keeps 83% of a group's genes together, against 20% for random gene sets, so this isn't a Leiden artefact. Then I asked whether the hierarchy itself is special, with 500 random modules built the same way from degree- and cell-type-matched seeds. After size adjustment, 2 of 6 shape measures differ, and both say the real hierarchy is less persistent: fewer distinct persistence values (101 vs 111) and lower mean persistence (17.8 vs 19.2), BH p = 0.006. Cluster count and the most persistent cluster are within the null.");
  card(s, 0.45, 1.6, 6.0, 2.2);
  stat(s, "73.0%", "of 2,375 clusters sit in a single neuron type (October: 93.5% of 3,240). Expected to fall now that 37% of links run between types.", 0.7, 1.75, 5.5, { bigSize: 44, labelH: 1.2 });
  card(s, 6.85, 1.6, 6.0, 2.2);
  stat(s, "83% vs 20%", "of a cluster's genes stay together under a second method (Infomap) vs random gene sets (October: 91% vs 23%). Not an artefact of the algorithm.", 7.1, 1.75, 5.5, { bigSize: 44, labelH: 1.2 });
  card(s, 3.3, 4.1, 6.7, 2.4);
  stat(s, "2 of 6", "hierarchy metrics differ from 500 matched random modules after size adjustment (BH p = 0.006), both toward LESS persistence. The shape is generic; what is pain-specific is which genes cluster where.", 3.55, 4.25, 6.2, { bigSize: 44, labelH: 1.3 });
}

// ---------------------------------------------------------------- 25 completion
{
  const s = slide("Estimated completion dates", "Aim 1 nonspecific axis completed spring 2026. Cell-type networks: first round shared Oct 26, rebuilt on pseudobulk layers in November; finalized results Dec–Jan. Aim 2 gene collection started Oct 26. Aim 3 depends on data availability.", { titleH: 0.8 });
  placeholder(s, 0.45, 1.2, 12.4, 5.5, "Aims diagram, faded, with completion-date boxes", 25);
  const boxes = [[1.0, 1.9, "Completed Spring 2026"], [7.2, 1.9, "Estimated completion fall 2026 (first round shared Oct 26, rebuilt Nov 2026, finalized results Dec–Jan)"],
    [1.0, 4.6, "Gene collection starts Oct 26 – estimated completion of analysis spring–summer 27"], [7.2, 4.6, "Depends on data availability – earliest estimated start Jan–March 2027, aim to finish Fall 2027"]];
  boxes.forEach(b => { s.addShape(pres.shapes.RECTANGLE, { x: b[0], y: b[1], w: 5.4, h: 1.1, fill: { color: WHITE }, line: { color: BLUE, width: 1.25 } });
    txt(s, b[2], b[0] + 0.15, b[1] + 0.1, 5.1, 0.9, { fontSize: 17, bold: true, valign: "middle" }); });
}

// ---------------------------------------------------------------- 26 data
{
  const s = slide("Data we can apply for", "Original working notes: FinnGen: Finland based biobank, collaboration with a Finnish university needed? A2CPS: NIMH archive (acute to chronic pain data), unclear whether an Austrian institution works; needs an eRA account. All of Us: surveys, EHR, physical measurements; US access issue. Biobank: largest proteomics study, wait for end of year.", { titleH: 0.8 });
  const rows = [["FinnGen", "Finland-based biobank with genomic and phenotypic data", "Collaboration with a Finnish university likely needed; unsure genomics would add much", BLUE],
    ["A2CPS", "NIMH archive of acute-to-chronic pain data: biomarkers, blood, imaging (proteomics?)", "Unclear whether an Austrian institution qualifies (alumni address?); needs an eRA account – does Uni Wien have one?", BLUE],
    ["All of Us", "Surveys, EHR, physical measurements; sometimes genomics and wearables", "Less interesting; US access issue", LIGHT],
    ["Biobank", "Largest proteomics study", "Have to wait until the end of the year", LIGHT]];
  txt(s, "Source", 0.6, 1.25, 2, 0.3, { fontSize: 14, bold: true });
  txt(s, "What it offers", 3.2, 1.25, 4, 0.3, { fontSize: 14, bold: true });
  txt(s, "Open question", 8.0, 1.25, 4, 0.3, { fontSize: 14, bold: true });
  rows.forEach((r, i) => {
    const y = 1.65 + i * 1.2;
    card(s, 0.45, y, 12.4, 1.05);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.65, y: y + 0.17, w: 2.2, h: 0.7, fill: { color: r[3] }, line: { color: r[3] }, rectRadius: 0.06 });
    txt(s, r[0], 0.65, y + 0.17, 2.2, 0.7, { fontSize: 17, bold: true, color: r[3] === BLUE ? WHITE : BLUE, align: "center", valign: "middle" });
    txt(s, r[1], 3.2, y + 0.12, 4.5, 0.85, { fontSize: 14 });
    txt(s, r[2], 8.0, y + 0.12, 4.7, 0.85, { fontSize: 14 });
  });
}

// ---------------------------------------------------------------- 27 PPI
{
  const s = slide("PPI source", "NEW interactome, built with Chloe's PPI_builder (Oct 28, 2026): 18,429 genes and 311,941 interactions, up from 17,053 and 302,564. Four sources: BioPlex and HuRI (experimental: mass spec, yeast two-hybrid) plus BioGRID and IntAct (curated, confidence-thresholded). Inclusion: experimentally validated and replicated interactions. Exclusion: low-confidence, data-mined or predicted interactions without validation.", { titleH: 0.8 });
  txt(s, [{ text: "Network composition:", options: { bold: true, breakLine: true } }, { text: "18,429 proteins with 311,941 unique high-confidence interactions (October: 17,053 and 302,564)", options: { breakLine: true } },
           { text: "HuRI, BioGRID, BioPlex, IntAct; built with PPI_builder (Oct 28, 2026)", options: { breakLine: true } }, { text: " ", options: { breakLine: true } },
           { text: "Criteria:", options: { bold: true, breakLine: true } }, { text: "Included experimentally validated and replicated interactions; excluded low-confidence interactions and mined or predicted interactions without validation" }],
      0.6, 1.6, 6.0, 4.5, { fontSize: 18 });
  placeholder(s, 6.9, 1.5, 6.0, 4.4, "Source-overlap UpSet plot: regenerate from PPI_builder output", 27);
  foot(s, "Zhao et al., Bioinf Adv (2024); Buphamalai et al., Nat Commun (2021); Oughtred et al., Protein Science (2021); Del Toro et al., Nucleic Acids Research (2022); Huttlin et al., Cell (2021); Luck et al., Nature (2020).", 6.5);
}

// ---------------------------------------------------------------- 28 UMAP
{
  const s = slide("UMAP of tabula sapiens vs hDRG atlas", "Why the DRG atlas alone: joined with Tabula Sapiens, the DRG neurons form their own island.", { titleH: 0.8 });
  placeholder(s, 2.4, 1.2, 8.5, 5.4, "Joint UMAP: Tabula Sapiens vs hDRG", 28);
}

// ---------------------------------------------------------------- 29 LIANA
{
  const s = slide("Connecting the nociceptors with predicted cell-cell communication", "NEW: LIANA edges are now filtered by consensus score, so low-confidence predicted connections are not included. Still, ligand–receptor edges are 31% of the module's links, so these models now carry much of the cross-neuron structure.");
  card(s, 0.45, 1.55, 6.3, 4.85);
  s.addText([
    { text: "LIANA: a meta-framework that runs many models under one interface", options: { bold: true, breakLine: true } },
    { text: "CellPhoneDB: mean(ligand, receptor) expression + permutation null", options: { bullet: true, breakLine: true } },
    { text: "NATMI: specificity-weighted edge score", options: { bullet: true, breakLine: true } },
    { text: "Connectome: z-scored/normalized expression product", options: { bullet: true, breakLine: true } },
    { text: "SingleCellSignalR (sca): sigmoid-transformed LRscore", options: { bullet: true, breakLine: true } },
    { text: "logFC: diff. expression of L and R vs rest, combined", options: { bullet: true, breakLine: true } },
    { text: "NEW: edges kept only above the LIANA consensus score threshold", options: { bold: true, color: ORANGE, breakLine: true } },
    { text: "NeuronChat: neuron-specific communication model (includes small molecules)", options: { bold: true } }],
    { x: 0.65, y: 1.7, w: 5.9, h: 4.6, fontFace: FONT, fontSize: 14, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 5, isTextBox: true });
  card(s, 7.05, 1.55, 5.8, 2.3);
  txt(s, [{ text: "Included", options: { bold: true, breakLine: true } }, { text: "Paracrine signalling (short range, chemical)", options: { breakLine: true } }, { text: "Electrical and physical signalling (gap junctions, ion channels)" }], 7.25, 1.7, 5.4, 2.0, { fontSize: 14 });
  card(s, 7.05, 4.05, 5.8, 2.35);
  txt(s, [{ text: "Excluded", options: { bold: true, breakLine: true } }, { text: "Autocrine (self loops); endocrine (slow, long distance); extracellular K+ accumulation; ephaptic field effects", options: { breakLine: true } }, { text: " ", options: { breakLine: true } }, { text: "Most modelled communication happens at the synaptic cleft, but a share (more in disease) occurs in the DRG." }], 7.25, 4.2, 5.4, 2.1, { fontSize: 14 });
}

// ---------------------------------------------------------------- 30 tier ladder
{
  const s = slide("How a gene was assigned a tier", "The reason this isn't a single score is that four different things fail independently: how good the experiment was, which species, whether we know the direction of effect, and whether anyone resolved the source. The tier sets the ceiling and the flags set the discount. These tiers are from October and cover the 48 candidates that carried over; the 308 new candidates are still unscored.", { titleH: 0.8 });
  txt(s, "The ladder: one ordinal axis, experimental strength only", 0.6, 1.2, 6, 0.35, { fontSize: 13, bold: true });
  const lad = [["5", "Causal in rodent, plus human corroboration", "expression, genetics, passive transfer or clinical", ORANGE], ["4", "Causal in rodent", "perturbation + behaviour, ideally with rescue", ORANGE],
    ["3", "Mechanism shown", "but no in vivo pain endpoint", "3F6FB5"], ["2", "Correlative change", "in a pain or injury model", "3F6FB5"], ["1", "Marker or expression only", "no perturbation", BLUE], ["0", "Never tested", "absence of hits is not evidence of absence", "5B6577"]];
  lad.forEach((l, i) => {
    const y = 1.7 + i * 0.78;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y, w: 0.5, h: 0.5, fill: { color: l[3] }, line: { color: l[3] } });
    txt(s, l[0], 0.6, y, 0.5, 0.5, { fontSize: 15, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, [{ text: l[1], options: { bold: true, breakLine: true } }, { text: l[2] }], 1.3, y - 0.05, 4.9, 0.7, { fontSize: 14 });
  });
  card(s, 6.6, 1.25, 3.0, 2.6);
  txt(s, [{ text: "Hand-read (October)", options: { bold: true, breakLine: true } }, { text: "Read by hand", options: { color: ORANGE, bold: true, breakLine: true } }, { text: "14 genes: first layer of papers read; 6 moved from the LLM rating. 11 remain candidates." }], 6.8, 1.35, 2.65, 2.4, { fontSize: 13 });
  card(s, 9.85, 1.25, 3.0, 2.6);
  txt(s, [{ text: "The rest", options: { bold: true, breakLine: true } }, { text: "PubMed search + LLM rating", options: { color: ORANGE, bold: true, breakLine: true } }, { text: "37 carried-over genes LLM-rated; 308 new candidates still to do." }], 10.05, 1.35, 2.65, 2.4, { fontSize: 13 });
  card(s, 6.6, 4.05, 6.25, 2.6);
  txt(s, [{ text: "PubMed signal", options: { bold: true, breakLine: true } }, { text: "Tier 1 ", options: { bold: true, color: ORANGE } }, { text: "gene in title + pain term · " }, { text: "Tier 2 ", options: { bold: true, color: ORANGE } }, { text: "gene in abstract + pain term · " },
           { text: "Tier 3 ", options: { bold: true, color: ORANGE } }, { text: "weak term only · " }, { text: "0 ", options: { bold: true, color: ORANGE } }, { text: "no co-mention", options: { breakLine: true } },
           { text: "It counts co-mention, not evidence. Blind spots: aliases (SCN3B \"beta3\"), omics hits not named in abstracts (SLC10A6), symbol collisions (CDH1), liver \"injury\" (HSD17B13), and FXYD6, which should score but doesn't." }],
      6.8, 4.15, 5.9, 2.4, { fontSize: 13 });
}

// ---------------------------------------------------------------- 31 hub removal
{
  const s = slide("Removing hubs breaks the module; removing random genes barely does", "I rank genes by degree or betweenness and remove them one by one, on a fixed ranking or re-ranked after every removal, until the largest connected piece shrinks to 5% of the module. Random removal needs 85% of genes before collapse. Targeted attacks need 20 to 42%. The new module is harder to break than October's: adaptive betweenness now needs 19.9% of nodes, against 7.0% before, and fixed degree 41.1% against 37.5%.");
  txt(s, "Disease module: 6,956 gene–cell-type nodes (2,992 unique genes), 28,521 edges, 22 neuron types + interactome bridge", 0.6, 1.5, 12, 0.4, { fontSize: 14, color: MUTED });
  txt(s, "Testing robustness of module to attack", 0.6, 2.0, 6, 0.35, { fontSize: 15, bold: true });
  [["Rank genes", " by degree (number of connections) or betweenness (how many shortest paths run through them)"], ["Remove the top-ranked genes", " one by one: on a fixed ranking computed at the start, or re-ranked after every removal (adaptive)"], ["Track the collapse of the largest connected piece.", " Collapse = it shrinks to ≤5% of the original module"]].forEach((t, i) => {
    const y = 2.5 + i * 0.95;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.12, w: 0.38, h: 0.38, fill: { color: BLUE }, line: { color: BLUE } });
    txt(s, String(i + 1), 0.6, y + 0.12, 0.38, 0.38, { fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, [{ text: t[0], options: { bold: true } }, { text: t[1] }], 1.15, y, 5.2, 0.85, { fontSize: 14 });
  });
  stat(s, "85%", "of random genes removed before collapse", 0.6, 5.35, 2.7, { labelH: 0.6 });
  stat(s, "19.9%", "under adaptive betweenness attack (October: 7.0%)", 3.4, 5.35, 3.0, { labelH: 0.6 });
  txt(s, "Genes removed before the module collapses (% of module)", 6.9, 1.95, 6, 0.35, { fontSize: 13, bold: true });
  const labels = ["Random genes", "Degree (fixed)", "Degree (adaptive)", "Betweenness (fixed)", "Betweenness (adaptive)", "Degree + betweenness (fixed)", "Degree + betweenness (adaptive)"].reverse();
  const vals = [84.7, 41.1, 28.6, 42.1, 19.9, 39.7, 25.7].reverse();
  s.addChart(pres.charts.BAR, [{ name: "% removed", labels, values: vals }], Object.assign({ x: 6.7, y: 2.3, w: 6.2, h: 4.2, barDir: "bar", chartColors: [BLUE],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"", valAxisHidden: true, valAxisMaxVal: 100, showLegend: false, barGapWidthPct: 50 }, axisFont, { valGridLine: { style: "none" } }));
  foot(s, "Random = mean of 50 trials. Targeted attacks: median of 10 runs, 200-source sampled betweenness, step 10.", 6.75);
}

// ---------------------------------------------------------------- 32 matched control
{
  const s = slide("Against a fair control, the module is about as fragile, slightly more so under betweenness attacks", "The control rewires the module's edges within each cell type: every gene keeps its number of connections and its layer, and the cross-layer links stay. Three of six attacks are within noise of the control (|z| < 1.5). The three betweenness-based ones collapse 0.5 to 3.3 points earlier (z = −1.8 to −2.6). October: 4 of 6 within noise, 2 adaptive attacks 1.4–1.8 points earlier.");
  txt(s, "The control: a layer-aware shuffle", 0.6, 1.6, 6, 0.35, { fontSize: 16, bold: true });
  txt(s, "We rewire the module's edges at random within each cell type: every gene keeps its number of connections and its layer, and the cross-layer links stay. If the module were unusually fragile, it would collapse much sooner than these copies.", 0.6, 2.0, 5.8, 1.6, { fontSize: 14 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 3.7, w: 0.35, h: 0.35, fill: { color: BLUE }, line: { color: BLUE } });
  txt(s, [{ text: "Disease module", options: { bold: true, breakLine: true } }, { text: "median of 10 matched runs", options: { color: MUTED } }], 1.1, 3.65, 5, 0.65, { fontSize: 14 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.45, w: 0.35, h: 0.35, fill: { color: "F2A65A" }, line: { color: "F2A65A" } });
  txt(s, [{ text: "Layer-aware control", options: { bold: true, breakLine: true } }, { text: "median of 50 rewired copies (15 for adaptive)", options: { color: MUTED } }], 1.1, 4.4, 5, 0.65, { fontSize: 14 });
  stat(s, "3 of 6", "attacks within noise of the control (|z| < 1.5)", 0.6, 5.25, 2.8, { labelH: 0.6 });
  stat(s, "0.5–3.3 pts", "earlier in the 3 betweenness attacks (z = −1.8 to −2.6)", 3.4, 5.25, 3.2, { labelH: 0.6, bigSize: 32 });
  const labels = ["Degree (fixed)", "Degree (adaptive)", "Betweenness (fixed)", "Betweenness (adaptive)", "Deg + btw (fixed)", "Deg + btw (adaptive)"].reverse();
  s.addChart(pres.charts.BAR, [
    { name: "Layer-aware control", labels, values: [41.0, 28.9, 45.4, 20.8, 40.5, 26.2].reverse() },
    { name: "Disease module", labels, values: [41.1, 28.6, 42.1, 19.9, 39.7, 25.7].reverse() }],
    Object.assign({ x: 6.7, y: 1.6, w: 6.2, h: 5.0, barDir: "bar", barGrouping: "clustered", chartColors: ["F2A65A", BLUE], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0\"%\"", valAxisHidden: true, valAxisMaxVal: 55, showLegend: true, legendPos: "b", legendFontSize: 11, barGapWidthPct: 40, dataLabelFontSize: 10 }, axisFont, { valGridLine: { style: "none" } }));
  foot(s, "Same attacks and settings for module and control (200-source sampled betweenness, step 10). Collapse threshold: largest piece ≤ 5% of the module.", 6.75);
}

// ---------------------------------------------------------------- 33 weak link
{
  const s = slide("No single weak link: the fragility sits in a few well-connected seed genes", "The module has fewer cut-points than the control (5.8% vs 8.3%); at least 19 independent routes join each pair of the six largest seed clusters; removing any one layer keeps at least 93% connected. Seeds carry the load: 27% of seed nodes are cut-points against 3% of bridging nodes. Removing seed hubs cuts off about one extra node per node removed, bridging hubs about 0.1. Compared with the layer-aware control, the module is only modestly denser: hub-neighbourhood clustering 1.6×, core depth and assortativity almost the same. October showed 3.6× and twice the core depth; the new control, which keeps cross-layer links, is much closer to the module.");
  const cols = [["No single weak link", "5.8%", "of nodes are cut-points (removal alone splits the network); the layer-aware control has 8.3%", ["≥ 19 independent routes between each pair of the 6 largest seed clusters", "Removing any one layer keeps ≥ 93% of the module connected (≥ 95% for any neuron type)"]],
    ["Seeds carry the load", "27% vs 3%", "of seed vs bridging nodes are cut-points (seeds are 12% of the module)", ["Per node removed, seed hubs cut off ~0.7–1.0 extra nodes; bridging hubs ~0.1", "So the fragility is not an artifact of the bridging step"]],
    ["Only slightly denser", "1.6×", "hub-neighbourhood clustering (0.094 vs 0.059 in the layer-aware control)", ["Core depth (max k-core 21 vs 20) and assortativity (0.25 vs 0.23) are close", "October: 3.6× and k-core 26 vs 13. Expected for any PPI-derived module"]]];
  cols.forEach((c, i) => {
    const x = 0.45 + i * 4.2;
    card(s, x, 1.55, 3.95, 4.6);
    txt(s, c[0], x + 0.2, 1.7, 3.6, 0.4, { fontSize: 17, bold: true });
    txt(s, c[1], x + 0.2, 2.15, 3.6, 0.75, { fontSize: 38, bold: true, color: ORANGE });
    txt(s, c[2], x + 0.2, 2.95, 3.6, 1.0, { fontSize: 13 });
    s.addText(c[3].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < c[3].length - 1 } })), { x: x + 0.2, y: 4.05, w: 3.6, h: 2.0, fontFace: FONT, fontSize: 13, color: BLUE, valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true });
  });
  txt(s, "The module is about as fragile as a network built the same way. It does not hang on one bridge; it depends on a few well-connected seed genes that many shortest paths run through.", 0.6, 6.3, 12.2, 0.6, { fontSize: 14 });
}

// ---------------------------------------------------------------- 34 removed profile
{
  const s = slide("The attack over-removes seed genes, cut-points and the interactome bridge", "The degree attack removes 2,859 nodes before collapse, 41% of the module, covering 1,108 genes. It takes 62% of all cut-points, and seed nodes are twice as common among removed as among kept nodes (17.0% vs 8.6%). Layer bias is small for the neuron types, but interactome-bridge nodes are removed 1.9 times more often than expected: the bridge is where the high-degree hubs sit.");
  txt(s, "What is a cut-point?", 0.6, 1.6, 6, 0.35, { fontSize: 16, bold: true });
  txt(s, "A gene-in-cell-type node whose removal alone disconnects part of the module, like the only bridge to a village. 400 of the module's 6,956 nodes (5.8%) are cut-points.", 0.6, 2.0, 5.4, 1.2, { fontSize: 14 });
  txt(s, [{ text: "Removed by the degree attack", options: { bold: true, breakLine: true } }, { text: "2,859 nodes (41.1% of the module), 1,108 genes", options: { color: MUTED, breakLine: true } }, { text: " ", options: { breakLine: true } },
           { text: "Kept", options: { bold: true, breakLine: true } }, { text: "4,097 nodes still standing", options: { color: MUTED } }], 0.6, 3.25, 5.4, 1.6, { fontSize: 14 });
  stat(s, "62%", "of all cut-points are removed, vs 41% of all nodes", 0.6, 5.0, 2.6, { labelH: 0.7 });
  stat(s, "2.0×", "more seed genes among removed than kept nodes (17.0% vs 8.6%)", 3.3, 5.0, 2.8, { labelH: 0.7 });
  img(s, "fig35a_removed_profile.png", 6.3, 1.7, 6.6, 2.053);
  txt(s, "Interactome-bridge nodes: removed 1.9× more often than expected", 6.5, 5.1, 6.3, 0.4, { fontSize: 14, bold: true, color: ORANGE });
  foot(s, "Degree attack, fixed ranking. The removed set is the top-ranked nodes, so seed and degree contrasts are partly circular; cut-points, roles and layers are not.", 6.6);
}

// ---------------------------------------------------------------- 35 splits
{
  const s = slide("Single-node splits happen late in the attack: order matters more than any one gene", "EGFR, the highest-degree node, is removed first and splits off nothing. SCNM1 in Ab-LTMR.CCKAR, degree 7, removed 2,508th, cuts off 233 nodes. Only 1 of the 10 largest splits is a cut-point in the intact module; the rest become the last link only after earlier removals. The 10 largest splits are degree 6–8 nodes removed after position 2,280 and account for about 28% of what the largest piece loses.");
  img(s, "fig36a_split_timing.png", 0.45, 1.6, 7.9, 1.92);
  stat(s, "0 vs 233", "nodes split off by EGFR (degree 105, removed 1st) vs SCNM1 in Ab-LTMR.CCKAR (degree 7, removed 2,508th)", 8.7, 1.6, 4.2, { labelH: 1.1 });
  stat(s, "1 of 10", "largest splits is a cut-point in the intact module; the others become the last link only after earlier removals", 8.7, 3.6, 4.2, { labelH: 1.1 });
  txt(s, "The 10 largest splits are degree 6–8 genes removed after position 2,280 and account for about 28% of what the largest piece loses. No single gene is responsible; the collapse is the cumulative order.", 8.7, 5.4, 4.2, 1.2, { fontSize: 13 });
  foot(s, "Split size depends on removal order, so it reflects timing near the collapse, not a gene's intrinsic importance. Fixed degree ranking.", 6.75);
}

// ---------------------------------------------------------------- 36 enrichment
{
  const s = slide("What the removed genes share: signalling hubs overall, pain signalling among the seeds", "All removed genes: cancer, PI3K–Akt and receptor-tyrosine-kinase signalling terms dominate, as expected for high-degree PPI hubs; the ribosome terms from October are gone, because ribosomal genes are not specific markers and no longer enter the layers. Removed seeds: neuroactive ligand–receptor, GPCR and TRP-channel terms, as expected for curated pain genes.");
  img(s, "fig37a_removed_enrichment.png", 0.45, 1.65, 12.4, 3.646);
  txt(s, "All removed genes (1,108): cancer, PI3K–Akt and receptor-tyrosine-kinase signalling dominate, as expected for high-degree PPI hubs. Not pain-specific. October's ribosome terms are gone.", 0.6, 5.25, 6.0, 1.1, { fontSize: 14 });
  txt(s, "Removed seeds: neuroactive ligand–receptor, GPCR and TRP-channel terms. Expected, since seeds were curated as pain genes.", 6.9, 5.25, 5.9, 1.1, { fontSize: 14 });
  foot(s, "Enrichr with the module as background (not the genome); degree attack, fixed ranking. Top 8 terms by BH q; OR = odds ratio.", 6.6);
}

// ---------------------------------------------------------------- 37 cross-type by zoom
{
  const s = slide("Cross-cell-type structure persists at every zoom level and is enriched among the most persistent clusters", "At the most zoomed-out level, 89% of nodes sit in groups spanning two or more cell types. Zooming in, that falls but never disappears: 15% at the finest level, 9% if the interactome bridge doesn't count as a cell type. In October it fell below 1% past γ = 0.5. The top-persistence clusters are the most likely to span cell types: 38%, against 21–28% in the other tiers. The identity and ligand–receptor bridges now hold small cross-type groups together, like the OPRM1 opioid cluster.");
  stat(s, "89%", "of nodes sit in cross-cell-type groups at the most zoomed-out level", 0.6, 1.6, 4.4);
  stat(s, "15%", "still at the finest zoom (9% counting neuron types only). October: < 1% past γ = 0.5", 0.6, 3.25, 4.4, { labelH: 1.0 });
  stat(s, "38%", "of top-persistence clusters span cell types, vs 21–28% in lower tiers", 0.6, 4.95, 4.4);
  txt(s, "Nodes in groups spanning ≥ 2 cell types, by zoom level", 5.4, 1.55, 7.4, 0.35, { fontSize: 13, bold: true, color: MUTED });
  const labels = cross.map((r, i) => String(i + 1));
  s.addChart(pres.charts.LINE, [
    { name: "All cell types incl. interactome bridge", labels, values: cross.map(r => r[1]) },
    { name: "Neuron types only", labels, values: cross.map(r => r[2]) }],
    Object.assign({ x: 5.3, y: 1.9, w: 7.6, h: 4.5, chartColors: [ORANGE, BLUE], lineSize: 2.5, lineDataSymbol: "none", valAxisLabelFormatCode: "0%", valAxisMaxVal: 1, valAxisMinVal: 0,
      showLegend: true, legendPos: "b", legendFontSize: 11, catAxisTitle: "resolution γ (log-spaced, 1 = coarsest)", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: MUTED, catAxisLabelFontSize: 9 }, axisFont, { catAxisLabelFontSize: 9 }));
  foot(s, "Mean over 5 Leiden repeats per resolution. Next: test whether these small cross-type groups are signalling modules or built in by the bridge edges.", 6.75);
}

// ---------------------------------------------------------------- 38 saturation
{
  const s = slide("Gene-level hits saturate: 79% of genes hit 3+ of 4 sources", "A gene inherits every nested cluster it sits in, and each is tested at unadjusted p < 0.05, so almost every gene picks up hits. 79% of genes reach at least three of the four sources; seeds 84%, neighbours 79%. Note: the November enrichment run did not include Orphanet and OMIM, so this is 4 sources, not October's 6.", { titleH: 0.8, titleSize: 29 });
  txt(s, "Genes with a hit, by source", 0.6, 1.15, 5.5, 0.35, { fontSize: 15, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "genes", labels: ["Phenotypes", "Proteomics (sex)", "Neuropathic pain", "Spatial cell type"], values: [1695, 1880, 2558, 2781] }],
    Object.assign({ x: 0.45, y: 1.5, w: 5.4, h: 3.6, barDir: "bar", chartColors: [BLUE], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisHidden: true, valAxisMaxVal: 3400, showLegend: false, barGapWidthPct: 45 }, axisFont, { valGridLine: { style: "none" } }));
  txt(s, "Sources per gene (% of group)", 6.1, 1.15, 4.0, 0.35, { fontSize: 15, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "seeds (n=227)", labels: ["1", "2", "3", "4"], values: [5.3, 10.6, 8.8, 75.3] }, { name: "neighbours (n=2,581)", labels: ["1", "2", "3", "4"], values: [7.2, 13.9, 36.5, 42.5] }],
    Object.assign({ x: 6.0, y: 1.5, w: 4.2, h: 3.6, barDir: "col", barGrouping: "clustered", chartColors: [BLUE, ORANGE], showValue: false, showLegend: true, legendPos: "t", legendFontSize: 11, valAxisLabelFormatCode: "0", catAxisTitle: "sources with a hit (of 4)", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: MUTED, barGapWidthPct: 40 }, axisFont));
  stat(s, "79%", "of genes hit ≥ 3 of 4 sources (seeds 84%, neighbours 79%)", 10.5, 1.5, 2.5, { labelH: 1.2 });
  stat(s, "55", "most clusters any one gene belongs to (median 6)", 10.5, 3.6, 2.5, { labelH: 1.0 });
  txt(s, [{ text: "Seeds are not special here. ", options: { bold: true } }, { text: "Both seeds and neighbours sit near the ceiling.", options: { breakLine: true } },
           { text: "Why it saturates. ", options: { bold: true } }, { text: "A gene inherits every nested cluster it sits in, each tested at unadjusted p < 0.05.", options: { breakLine: true } },
           { text: "Next: ", options: { bold: true } }, { text: "rank per cluster inside persistence tiers using BH q; re-add Orphanet and OMIM." }], 0.6, 5.35, 12.2, 1.2, { fontSize: 14 });
  foot(s, "Unadjusted cluster-level p < 0.05; 2,808 genes in the combined table. Orphanet and OMIM were not part of the November run.", 6.75);
}

// ---------------------------------------------------------------- 39 direction
{
  const s = slide("Direction and cell-type calls belong to clusters, not genes", "36% of genes with a sex call (674 of 1,880) sit in both male- and female-enriched clusters; 50% with a pain-state call (1,268 of 2,558) in both pain- and no-pain-enriched ones. Putative C-LTMR is still the most frequent top spatial call (1,859 genes), now followed by A-beta SA LTMRs (828) and putative silent nociceptors (794).", { titleH: 0.8, titleSize: 29 });
  img(s, "fig32a_direction.png", 0.45, 1.2, 5.6, 1.325);
  img(s, "fig32b_celltype.png", 6.4, 1.2, 6.45, 1.644);
  txt(s, [{ text: "36% of genes with a sex call", options: { bold: true } }, { text: " (674 of 1,880) sit in both male- and female-enriched clusters; " }, { text: "50% with a pain-state call", options: { bold: true } }, { text: " (1,268 of 2,558) in both pain- and no-pain-enriched ones." }], 0.6, 5.65, 5.6, 1.1, { fontSize: 14 });
  txt(s, [{ text: "Putative C-LTMR is the most frequent top call", options: { bold: true } }, { text: " (1,859 genes), then Aβ SA LTMRs (828) and putative silent nociceptors (794). Counts run over nested clusters, so large parents dominate." }], 6.6, 5.65, 6.2, 1.1, { fontSize: 14 });
}

// ---------------------------------------------------------------- 40 nulls
{
  const s = slide("The walk picks better candidates than chance", "Three nulls, on the neighbour genes. Null 1 swaps every seed for a random gene in the same layer with similar degree and reruns the walk: neighbours are slightly better for drug targets (z = 2.5), not for pain targets or phenotypes. Null 2 rewires the network within layers: drug targets z = 2.9, p = 0.04, other metrics n.s. Null 3 swaps each neighbour for a random gene of the same layer and degree: the walk wins on all three, drug targets 11.4% vs 8.8%, pain phenotypes 1.55% vs 1.09%. Seeds themselves are 48% drug targets vs 8% for random seeds. Caveat: null modules are larger than the real one (median 10,600 and 14,500 nodes vs 6,956) and only 22 and 7 fall within ±25% of its size, so these z are not size-matched.", { titleH: 0.8 });
  const nulls = [["Null 1", "random seeds, 100 runs", "Each of the 840 seed nodes is swapped for a random gene in the same layer with similar degree; walk and bridging are rerun.", "Seeds are special, partly by construction: 48% vs 8% drug targets. Their neighbours are slightly better for drug targets (z = 2.5), not for pain targets or phenotypes."],
    ["Null 2", "rewired network, 100 runs", "Real seeds. PPI edges are shuffled within each layer, degrees kept and cross-layer links fixed; walk rerun.", "Better on drug targets (z = 2.9, p = 0.04); pain phenotypes z = 1.6, n.s. The module is not tighter (internal degree, conductance n.s.)."],
    ["Null 3", "random candidates, no walk, 1,000 runs", "Real seeds. Each neighbour is swapped for a random gene of the same layer and degree.", "The walk beats random on all three metrics (p ≤ 0.04): drug targets 11.4% vs 8.8%, pain phenotypes 1.55% vs 1.09%. Small absolute gains."]];
  nulls.forEach((c, i) => {
    const x = 0.45 + i * 4.2;
    txt(s, [{ text: c[0], options: { bold: true } }, { text: ", " + c[1] }], x, 1.15, 3.95, 0.35, { fontSize: 14 });
    txt(s, c[2], x, 1.5, 3.95, 0.95, { fontSize: 12 });
    txt(s, c[3], x, 2.45, 3.95, 1.2, { fontSize: 12, bold: true });
  });
  img(s, "fig15a_null_ladder.png", 0.45, 3.75, 12.4, 4.885);
  card(s, 0.45, 6.35, 12.4, 0.55);
  txt(s, [{ text: "The module outperforms in Null 3, weakly in Nulls 1–2. ", options: { bold: true } }, { text: "Its enrichment sits mainly in the seeds; nulls are larger than the real module, so z are not size-matched." }], 0.65, 6.42, 12.0, 0.45, { fontSize: 13 });
}

// ---------------------------------------------------------------- 41 deep dive
{
  const s = slide("Deep dive on null distribution results", "Per-permutation distributions for each null. The right-hand column shows module size: null modules are mostly larger than the real 6,956 nodes, so size-dependent metrics (fractions, conductance, edge density) are not like-for-like.", { titleH: 0.8 });
  img(s, "fig15b_null_distributions.png", 0.45, 1.2, 12.4, 2.362);
  foot(s, "Pale = null permutations, orange line = true module; each panel has its own x-axis. Null module sizes differ from the true module, so size-dependent metrics are not like-for-like; see size_adjust_nulls.py.", 6.6);
}

// ---------------------------------------------------------------- 42 wiring
{
  const s = slide("Candidates are wired in better than expected", "Against a degree-matched null, neighbours are better connected inside the layer than their global popularity predicts in 21 of 22 layers. Seeds vs neighbours, layer by layer, each tested against a background that excludes the other: neighbours have higher degree in all 22 layers, seeds in 18; seeds have stronger fold change in 21 layers, neighbours in 13.", { titleH: 0.8 });
  img(s, "fig18_seeds_vs_neighbors.png", 2.1, 1.15, 7.6, 1.427);
  txt(s, [{ text: "21 of 22", options: { bold: true, color: ORANGE, fontSize: 30, breakLine: true } }, { text: "layers: neighbours beat degree-matched genes (seeds: 12)", options: { breakLine: true } }, { text: " ", options: { breakLine: true } },
           { text: "21 vs 13", options: { bold: true, color: ORANGE, fontSize: 30, breakLine: true } }, { text: "layers where seeds vs neighbours have stronger fold change than other markers" }], 9.95, 1.4, 3.0, 4.5, { fontSize: 13 });
}

const out = path.join(__dirname, "pain_lbi_fs_15_16102026_GerardUrsin_pseudobulk.pptx");
pres.writeFile({ fileName: out }).then(f => console.log("wrote", f));
