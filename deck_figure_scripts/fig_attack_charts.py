#!/usr/bin/env python3
"""
fig_attack_charts.py -- the three charts on the attack slides that the other
fig_*.py scripts do not make.

    collapse  fig38a_collapse_by_attack.png   slide "Removing hubs breaks the module..."
    control   fig38b_module_vs_control.png    slide "Against a fair control..."
    zoom      fig38c_crosstype_by_zoom.png    slide "Cross-cell-type structure persists..."

Inputs (all canonical pseudobulk build, no _enriched folders):
    collapse / control
        12_hub_removal/hub_removal/matched/matched_fc_comparison.csv   (step 12f)
        12_hub_removal/hub_removal/attack_curve_random.csv             (step 12a; collapse only)
    zoom
        11_hidef_module/ensemble.pkl                                    (step 11b)

Each subcommand also writes <figname>_values.csv next to the PNG, so every
number on the slide can be traced to a file.

Style comes from painfig.py (same folder). Figures are transparent and sized to
the slot they occupy on the 10 x 5.625 in slide; place them at 1:1.

Usage:
    python fig_attack_charts.py collapse --matched M.csv --random-curve R.csv --out-dir OUT
    python fig_attack_charts.py control  --matched M.csv --out-dir OUT
    python fig_attack_charts.py zoom     --ensemble E.pkl --out-dir OUT
    python fig_attack_charts.py all      --matched M.csv --random-curve R.csv --ensemble E.pkl --out-dir OUT
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from painfig import use_theme, C, FS, save, figsize, panel_title, caption
import matplotlib.pyplot as plt

# Order and labels of the six targeted attacks, as on the slides.
ATTACKS = [
    ("degree", False, "Degree (fixed)"),
    ("degree", True, "Degree (adaptive)"),
    ("betweenness", False, "Betweenness (fixed)"),
    ("betweenness", True, "Betweenness (adaptive)"),
    ("degree_betweenness", False, "Degree + betweenness (fixed)"),
    ("degree_betweenness", True, "Degree + betweenness (adaptive)"),
]
BRIDGE_LABELS = {"global_ppi", "Global PPI (bridge)", "unknown"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def load_matched(path: str, threshold: float) -> pd.DataFrame:
    """One row per attack at the collapse threshold: module median, layer-aware
    control median and SD, z (gap in null SD), straight from step 12f."""
    df = pd.read_csv(path)
    df["cascading"] = _as_bool(df["cascading"])
    df = df[np.isclose(df["lcc_threshold"], threshold)]
    if df.empty:
        raise SystemExit(f"No rows at lcc_threshold={threshold} in {path}. "
                         f"Thresholds present: {sorted(pd.read_csv(path)['lcc_threshold'].unique())}")
    rows = []
    for mode, casc, label in ATTACKS:
        r = df[(df["mode"] == mode) & (df["cascading"] == casc)]
        if r.empty:
            raise SystemExit(f"Missing {mode} cascading={casc} in {path}")
        r = r.iloc[0]
        rows.append({
            "attack": label, "mode": mode, "cascading": casc,
            "module_pct": 100 * r["observed_median"],
            "module_min_pct": 100 * r["observed_min"],
            "module_max_pct": 100 * r["observed_max"],
            "control_pct": 100 * r["layer_median"],
            "control_sd_pct": 100 * r["layer_std"],
            "z_vs_control": r["layer_gap_in_null_sd"],
            "z_vs_control_seedkept": r.get("layer_seed_gap_in_null_sd", np.nan),
            "n_module_runs": r["observed_n"], "n_control_runs": r["layer_n"],
        })
    return pd.DataFrame(rows)


def random_collapse(path: str, threshold: float) -> float:
    """Fraction removed when the mean largest-piece fraction of the random
    trials first drops to <= threshold (same rule as f_c for the attacks)."""
    rc = pd.read_csv(path)
    col = "lcc_fraction_mean" if "lcc_fraction_mean" in rc.columns else "lcc_fraction"
    hit = rc.loc[rc[col] <= threshold, "frac_removed"]
    if hit.empty:
        raise SystemExit(f"Random curve in {path} never reaches {threshold}")
    return 100 * float(hit.min())


def _style_hbar(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=FS["label"], color=C.BLUE)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(C.BLUE)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------------------
# 1. collapse: % removed before collapse, random + six attacks
# ---------------------------------------------------------------------------
def fig_collapse(args):
    m = load_matched(args.matched, args.threshold)
    rand = random_collapse(args.random_curve, args.threshold)
    labels = ["Random genes"] + m["attack"].tolist()
    vals = [rand] + m["module_pct"].tolist()

    fig, ax = plt.subplots(figsize=figsize(args.figsize, (4.4, 3.2)))
    bars = ax.barh(range(len(vals)), vals, height=0.62,
                   color=[C.BLUE_PALE] + [C.BLUE] * (len(vals) - 1))
    for b, v in zip(bars, vals):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
                fontsize=FS["annot"] - 1, fontweight="bold", color=C.BLUE)
    ax.set_xlim(0, max(vals) * 1.12)
    _style_hbar(ax, labels)
    panel_title(ax, "Genes removed before the module\ncollapses (% of module)")
    out = Path(args.out_dir) / "fig38a_collapse_by_attack.png"
    pd.DataFrame({"attack": labels, "pct_removed_at_collapse": vals}).to_csv(
        out.with_name("fig38a_values.csv"), index=False)
    save(fig, out)


# ---------------------------------------------------------------------------
# 2. control: module vs layer-aware control, +-1 SD
# ---------------------------------------------------------------------------
def fig_control(args):
    m = load_matched(args.matched, args.threshold)
    y = np.arange(len(m))
    h = 0.38
    fig, ax = plt.subplots(figsize=figsize(args.figsize, (5.4, 3.5)))
    ax.barh(y - h / 2, m["module_pct"], height=h, color=C.BLUE, label="Disease module")
    ax.barh(y + h / 2, m["control_pct"], height=h, color=C.ORANGE_LT,
            xerr=m["control_sd_pct"], error_kw=dict(ecolor=C.INK, capsize=2.5, lw=0.8),
            label="Layer-aware control (±1 SD)")
    for yy, v in zip(y, m["module_pct"]):
        ax.text(0.8, yy - h / 2, f"{v:.1f}%", va="center", fontsize=FS["annot"],
                fontweight="bold", color="white")
    for yy, v in zip(y, m["control_pct"]):
        ax.text(0.8, yy + h / 2, f"{v:.1f}%", va="center", fontsize=FS["annot"],
                fontweight="bold", color=C.INK)
    ax.set_xlim(0, (m["control_pct"] + m["control_sd_pct"]).max() * 1.1)
    _style_hbar(ax, m["attack"].tolist())
    panel_title(ax, "Genes removed before the module\ncollapses (% of module)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    out = Path(args.out_dir) / "fig38b_module_vs_control.png"
    m.to_csv(out.with_name("fig38b_values.csv"), index=False)
    n_within = int((m["z_vs_control"].abs() < 1.5).sum())
    print(f"  {n_within} of {len(m)} attacks within noise of the layer-aware control (|z| < 1.5)")
    save(fig, out)


# ---------------------------------------------------------------------------
# 3. zoom: share of nodes in groups spanning >= 2 cell types, per resolution
# ---------------------------------------------------------------------------
def _cross_fraction(membership: np.ndarray, celltype_codes: np.ndarray) -> float:
    """Share of nodes whose community contains >= 2 distinct cell types."""
    if membership.size == 0:
        return np.nan
    pairs = np.unique(np.stack([membership, celltype_codes]), axis=1)
    comm, n_types = np.unique(pairs[0], return_counts=True)
    multi = set(comm[n_types >= 2].tolist())
    return float(np.isin(membership, list(multi)).mean())


def fig_zoom(args):
    with open(args.ensemble, "rb") as f:
        ens = pickle.load(f)
    parts = ens["partitions"]
    ct = np.asarray(ens["cell_type"], dtype=object)
    codes_all = pd.factorize(ct)[0]
    neuron = ~np.isin(ct, list(BRIDGE_LABELS))
    codes_neu = pd.factorize(ct[neuron])[0]

    omegas = sorted({p["omega"] for p in parts})
    omega = args.omega if args.omega is not None else (1.0 if 1.0 in omegas else omegas[0])
    rows = []
    for p in parts:
        if p["omega"] != omega:
            continue
        mem = np.asarray(p["membership"])
        rows.append({
            "gamma": p["gamma"], "restart": p["restart"],
            "all_celltypes": _cross_fraction(mem, codes_all),
            # neuron types only: drop bridge nodes, then ask the same question
            "neuron_types_only": _cross_fraction(mem[neuron], codes_neu),
        })
    df = pd.DataFrame(rows)
    per = (df.groupby("gamma")[["all_celltypes", "neuron_types_only"]]
             .mean().sort_index().reset_index())
    per.insert(0, "resolution_index", np.arange(1, len(per) + 1))

    fig, ax = plt.subplots(figsize=figsize(args.figsize, (5.6, 3.6)))
    x = per["resolution_index"]
    ax.plot(x, 100 * per["all_celltypes"], color=C.ORANGE, lw=1.8,
            label="All cell types incl. interactome bridge")
    ax.plot(x, 100 * per["neuron_types_only"], color=C.BLUE, lw=1.8, ls="--",
            label="Neuron types only")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 10)])
    ax.set_xticks(x)
    ax.set_xticklabels(x, rotation=45, fontsize=FS["tick"] - 2)
    ax.set_xlim(0.5, len(per) + 0.5)
    ax.grid(axis="y", color=C.GREY_LT, lw=0.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("resolution γ (log-spaced)")
    panel_title(ax, "Nodes in groups spanning ≥ 2 cell types, by zoom level")
    ax.legend(loc="best")
    n_rep = df.groupby("gamma").size().max()
    caption(fig, f"Mean over {n_rep} Leiden run(s) per resolution, ω = {omega:g}; "
                 f"γ = {per['gamma'].min():.2g} to {per['gamma'].max():.2g}.", y=-0.04)
    out = Path(args.out_dir) / "fig38c_crosstype_by_zoom.png"
    per.to_csv(out.with_name("fig38c_values.csv"), index=False)
    print(f"  coarsest: {100*per['all_celltypes'].iloc[0]:.0f}% all / "
          f"{100*per['neuron_types_only'].iloc[0]:.0f}% neuron-only;  finest: "
          f"{100*per['all_celltypes'].iloc[-1]:.0f}% / {100*per['neuron_types_only'].iloc[-1]:.0f}%")
    save(fig, out)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["collapse", "control", "zoom", "all"])
    ap.add_argument("--matched", help="step 12f matched_fc_comparison.csv")
    ap.add_argument("--random-curve", help="step 12a attack_curve_random.csv")
    ap.add_argument("--ensemble", help="step 11b ensemble.pkl")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="collapse = largest piece <= this fraction of the module (default 0.05)")
    ap.add_argument("--omega", type=float, default=None, help="zoom: coupling weight to use (default 1.0)")
    ap.add_argument("--out-dir", default="deck_figures_attacks")
    ap.add_argument("--figsize", nargs=2, default=None, metavar=("W", "H"))
    args = ap.parse_args()
    use_theme()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    todo = ["collapse", "control", "zoom"] if args.what == "all" else [args.what]
    need = {"collapse": ["matched", "random_curve"], "control": ["matched"], "zoom": ["ensemble"]}
    for w in todo:
        missing = [n for n in need[w] if not getattr(args, n)]
        if missing:
            raise SystemExit(f"{w}: missing --{', --'.join(m.replace('_', '-') for m in missing)}")
        {"collapse": fig_collapse, "control": fig_control, "zoom": fig_zoom}[w](args)


if __name__ == "__main__":
    main()