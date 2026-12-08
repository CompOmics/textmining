"""Figures for the LLM-judge comparison of HAMLET and the manually curated SDRFs.

Reads results/ (build_tables.py) and writes figures/:
    judge_main.{png,svg}   2 x 2, letters only (no titles), like the other manuscript figures.
                           a: all annotations (verdict legend below, for a and b); b: annotations shared
                           by both, per category; c: who annotates what, an area-proportional Euler diagram;
                           d: the same per agent category, on one scale
    judge_supp.{png,svg}   verdict x entity heatmap on the shared units: HAMLET minus curated SDRF
    panels/                every panel on its own (judge_main_a, ..., judge_main_d)

--name relabels HAMLET (e.g. --name Framework); the figures then get a _<name> suffix and their
panels go to figures/<name>/panels/.

Unit: one (dataset, field), the share of its verifiable cells per verdict, so a
reference column with one row per sample counts once, like HAMLET's single
value. Not in text is left out, as in the judge's own verifiable accuracy.
HAMLET = raw extractions (hamlet_raw); test and train are pooled.
The effect of normalization (results/normalization_change*.csv) is reported in
the text only.

    python analyses/llm_judge/scripts/draw_figures.py
    python analyses/llm_judge/scripts/draw_figures.py --name Framework
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from figure_style import (AGENT, JUDGE, diverging_cmap, JUDGE_LABEL, NEUTRAL, legend_outside, panel_title,  # noqa: E402
                          save_composite, save_panels, style)

RES = HERE.parent / "results"
FIG = HERE.parent / "figures"
# not in text is left out of every rate, as in the judge's own verifiable accuracy (build_tables.VERIFIABLE)
VERDICTS = [v for v in JUDGE if v != "NOT_IN_TEXT"]
GROUPS = ["Biological", "Technical", "ExperimentalDesign", "not in HAMLET schema"]
GROUP_LABEL = {"Biological": "Biological", "Technical": "Technical", "ExperimentalDesign": "Experimental design",
               "not in HAMLET schema": "Outside HAMLET schema", "all": "All fields"}
# HAMLET and the SDRF define these differently: no fixed/variable status in the HAMLET schema
# (json_to_sdrf guesses MT=), and factor value as the variable name rather than its level
MISMATCH = {"ptm": "PTM", "factor_value": "factor value"}
GROUP_COLOR = {"Biological": AGENT["BiologicalAgent"], "Technical": AGENT["TechnicalAgent"],
               "ExperimentalDesign": AGENT["ExperimentalDesignAgent"], "not in HAMLET schema": NEUTRAL}
# hamlet_raw and the outside-schema label are set again from --name in main()
SOURCE_LABEL = {"reference": "Manually curated SDRF", "hamlet_raw": "HAMLET"}
SPLIT_COLOR = {"test": "#8f7fbf", "train": "#5fa8a0"}
# columns the judge scores as one run-to-value mapping (LLm_as_judge._RUN_FIELDS)
RUN_FIELDS = {"biological_replicate", "technical_replicate", "fraction identifier", "individual", "factor_value"}
PCT = None

plt = style()
PCT = plt.matplotlib.ticker.PercentFormatter(1)
fl = pd.read_csv(RES / "field_level.csv")
resolution = pd.read_csv(RES / "reference_resolution.csv")
FL = fl[fl.source.isin(SOURCE_LABEL)]


def label(unit: str) -> str:
    return MISMATCH.get(unit, unit.replace("_", " "))


def tool() -> str:
    """HAMLET's name inside running text: 'HAMLET', or a common noun in lower case ('framework')."""
    n = SOURCE_LABEL["hamlet_raw"]
    return n if n.isupper() else n.lower()


def ref() -> str:
    """The curated SDRF inside running text: first letter lower case, 'SDRF' kept."""
    n = SOURCE_LABEL["reference"]
    return n[0].lower() + n[1:]


def stacked(ax, rows, labels, y):
    """Horizontal 100% bars, one per row of verdict shares, at positions y."""
    left = np.zeros(len(rows))
    for v in VERDICTS:
        w = np.array([r[v] for r in rows])
        ax.barh(y, w, left=left, color=JUDGE[v], edgecolor="white", linewidth=.5, label=JUDGE_LABEL[v])
        left += w
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(axis="y", visible=False)
    for yi, r in zip(y, rows):
        ax.text(.01, yi, f"{r['CORRECT']:.0%}", va="center", ha="left", color="white", fontsize=7.5, fontweight="bold")


def by_group(ax, frames: dict, groups: list[str], all_label="All fields", gap=.45):
    """Stacked verdict bars per agent group, reference row then HAMLET row; a gap between groups."""
    rows, labels, y, pos = [], [], [], 0.0
    for g in groups:
        for s, d in frames.items():
            d = d if g == "all" else d[d.agent == g]
            if d.empty:
                continue
            rows.append(d[VERDICTS].mean())
            labels.append(f"{all_label if g == 'all' else GROUP_LABEL[g]} · {SOURCE_LABEL[s]}")
            y.append(pos); pos -= 1
        pos -= gap
    stacked(ax, rows, labels, np.array(y))
    for t in ax.get_yticklabels():
        g = next((g for g in GROUPS if t.get_text().startswith(GROUP_LABEL[g])), None)
        if g:
            t.set_color(GROUP_COLOR[g])
    ax.set_xlabel("share of verifiable values")


def verdict_legend(ax, **kw):
    from matplotlib.patches import Patch
    return ax.legend(handles=[Patch(color=JUDGE[v], label=JUDGE_LABEL[v]) for v in VERDICTS], **kw)


def main_a(ax, legend=True):
    """Every annotation each source made, judged against the text; verdict legend below."""
    by_group(ax, {s: FL[FL.source == s] for s in SOURCE_LABEL}, ["all"])
    ax.set_yticklabels(list(SOURCE_LABEL.values()))
    if legend:
        verdict_legend(ax, loc="upper center", bbox_to_anchor=(.5, -.42), ncol=3)
    panel_title(ax, "a")


def shared_units():
    """{source: rows} restricted to (dataset, field) units both sources annotate, HAMLET schema fields only."""
    keys = ["split", "paper_id", "unit"]
    idx = [FL[FL.source == s].set_index(keys).index for s in SOURCE_LABEL]
    both = idx[0].intersection(idx[1])
    return {s: FL[FL.source == s].set_index(keys).loc[both].reset_index() for s in SOURCE_LABEL}


def main_b(ax):
    by_group(ax, shared_units(), GROUPS[:3] + ["all"], all_label="All shared fields")
    panel_title(ax, "b")


# who annotates what (panels c and d): filled = annotated by both, light = only HAMLET, outline = only the
# curated SDRF, outline hatched = a curated SDRF column with no HAMLET field
SHARED, ONE_SOURCE, OUTSIDE_HATCH = .9, .35, "////"


def overlap_style(kind: str, color: str) -> dict:
    """barh / Patch keywords for one part of the overlap: 'both', 'tool' (only HAMLET), 'ref' (only the
    curated SDRF) or 'outside' (curated SDRF column with no HAMLET field)."""
    from matplotlib.colors import to_rgba
    if kind in ("both", "tool"):
        return dict(facecolor=to_rgba(color, SHARED if kind == "both" else ONE_SOURCE), edgecolor="white", lw=.8)
    return dict(facecolor="white", edgecolor=color, lw=1, hatch=OUTSIDE_HATCH if kind == "outside" else None)


def overlap_legend(ax, **kw):
    from matplotlib.patches import Patch
    ref_ = ref()
    parts = [("ref", f"only in {ref_}"), ("both", "annotated by both (% correct: b)"),
             ("tool", f"only in {tool()}"), ("outside", f"{ref_} column, no {tool()} field")]
    return ax.legend(handles=[Patch(label=lab, **overlap_style(k, "#555")) for k, lab in parts], **kw)


def overlap_label(ax, x, y, d, kind, size=7.5, **kw):
    """Count and % correct of one overlap segment (count only for the shared part, whose accuracy is in b)."""
    txt = f"{len(d):,}" if kind == "both" else f"{len(d):,}\n{d.CORRECT.mean():.0%}"
    ax.text(x, y, txt, va="center", fontsize=size, linespacing=1.05, color="white" if kind == "both" else "#222",
            bbox=dict(facecolor="white", edgecolor="none", pad=1) if kind == "outside" else None, **kw)


def overlap_segments():
    """(label, rows) for each part of the two annotations: shared, HAMLET only, reference only."""
    keys = ["split", "paper_id", "unit"]
    r = FL[FL.source == "reference"].set_index(keys)
    h = FL[FL.source == "hamlet_raw"].set_index(keys)
    both = r.index.intersection(h.index)
    r_only = r.loc[r.index.difference(h.index)]
    ham = SOURCE_LABEL["hamlet_raw"]
    return [(f"Both annotate · {SOURCE_LABEL['reference']}", r.loc[both]),
            (f"Both annotate · {ham}", h.loc[both]),
            (f"Only {ham} annotates", h.loc[h.index.difference(r.index)]),
            (f"Only {ref()} · {tool()} field left unknown", r_only[r_only.agent != "not in HAMLET schema"]),
            (f"Only {ref()} · no {tool()} field", r_only[r_only.agent == "not in HAMLET schema"])]


def category_panel(ax, letter="", legend=True, narrow=150):
    """One bar per agent category, read left to right like a Venn diagram: (dataset, field) units only the
    curated SDRF annotates, units both annotate, units only HAMLET annotates. Curated SDRF columns with no
    HAMLET field get their own row. Segments narrower than `narrow` units are labelled outside the bar."""
    keys = ["split", "paper_id", "unit"]
    r = FL[FL.source == "reference"].set_index(keys)
    h = FL[FL.source == "hamlet_raw"].set_index(keys)
    both = h.loc[r.index.intersection(h.index)]
    r_only, h_only = r.loc[r.index.difference(h.index)], h.loc[h.index.difference(r.index)]
    y = np.array([3, 2, 1, -.25])   # a gap before the outside-schema row
    width = 0
    for yi, g in zip(y, GROUPS):
        sel = lambda d: d[d.agent == g]   # noqa: E731
        parts = ([(sel(r_only), "outside")] if g == "not in HAMLET schema" else
                 [(sel(r_only), "ref"), (sel(both), "both"), (sel(h_only), "tool")])
        left = 0
        for d, kind in parts:
            w = len(d)
            if not w:
                continue
            ax.barh(yi, w, left=left, height=.62, **overlap_style(kind, GROUP_COLOR[g]))
            if w >= narrow:
                overlap_label(ax, left + w / 2, yi, d, kind, ha="center")
            else:   # only the first (curated SDRF only) segment is this narrow: label it left of the bar
                overlap_label(ax, left - 30, yi, d, kind, ha="right")
            left += w
        width = max(width, left)
    ticks = [t for t in plt.matplotlib.ticker.MaxNLocator(5).tick_values(0, width) if 0 <= t < width + 100]
    ax.set_xticks(ticks, [f"{t:,.0f}" for t in ticks])
    ax.set_xlim(-270, max(width * 1.03, ticks[-1]))
    ax.spines["bottom"].set_bounds(0, ticks[-1])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(y, [GROUP_LABEL[g] for g in GROUPS])
    for t, g in zip(ax.get_yticklabels(), GROUPS):
        t.set_color(GROUP_COLOR[g])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("(dataset, field) units; labels: n, % correct")
    if legend:
        overlap_legend(ax, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    panel_title(ax, letter)


def aligned_panel(ax, letter="", legend=True):
    """Two bars, one per source, aligned on the units both annotate (a one-dimensional Euler diagram);
    each segment labelled with its count and % judged correct."""
    keys = ["split", "paper_id", "unit"]
    r = FL[FL.source == "reference"].set_index(keys)
    h = FL[FL.source == "hamlet_raw"].set_index(keys)
    both = r.index.intersection(h.index)
    r_only = r.loc[r.index.difference(h.index)]
    outside = r_only.agent == "not in HAMLET schema"
    # (rows, kind): curated SDRF only (outside the schema, then HAMLET field left empty), shared, HAMLET only
    rows = {1: [(r_only[outside], "outside"), (r_only[~outside], "ref"), (r.loc[both], "both")],
            0: [(h.loc[both], "both"), (h.loc[h.index.difference(r.index)], "tool")]}
    starts = {1: -len(r_only), 0: 0}
    for yi, segs in rows.items():
        left = starts[yi]
        for d, kind in segs:
            w = len(d)
            ax.barh(yi, w, left=left, height=.5, **overlap_style(kind, "#555"))
            ax.text(left + w / 2, yi, f"{w:,}\n{d.CORRECT.mean():.0%}", ha="center", va="center", fontsize=8,
                    color="white" if kind == "both" else "#222", fontweight="bold", linespacing=1.1,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1) if kind == "outside" else None)
            left += w
    ax.set_yticks([1, 0], [SOURCE_LABEL["reference"], SOURCE_LABEL["hamlet_raw"]])
    ax.set_ylim(-.6, 1.6)
    ax.set_xlim(-len(r_only) - 60, len(h) + 60)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.set_xlabel("(dataset, field) units; labels: n, % correct")
    panel_title(ax, letter)


def lens_area(r1: float, r2: float, d: float) -> float:
    """Area shared by two circles of radius r1 and r2 whose centres are d apart."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return np.pi * min(r1, r2) ** 2
    a1 = r1 ** 2 * np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 ** 2 * np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    return a1 + a2 - .5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))


def overlap_parts():
    """(curated SDRF only, both, HAMLET only, both as curated SDRF rows): (dataset, field) units per part;
    'both' holds HAMLET's verdicts."""
    keys = ["split", "paper_id", "unit"]
    r = FL[FL.source == "reference"].set_index(keys)
    h = FL[FL.source == "hamlet_raw"].set_index(keys)
    both = r.index.intersection(h.index)
    return r.loc[r.index.difference(h.index)], h.loc[both], h.loc[h.index.difference(r.index)], r.loc[both]


def euler_pair(ax, x0, ref_only, both, tool_only, color, both_text=None, size=7.5, narrow=6.0):
    """Area-proportional Euler diagram of two annotations: the curated SDRF circle on the left (outline),
    HAMLET's on the right (light fill), the units both annotate where they overlap (solid). Area = units;
    the left circle's leftmost point sits at x0. Regions narrower than `narrow` are labelled outside.
    Returns (left circle centre, right circle centre, radius left, radius right)."""
    from matplotlib.patches import Circle
    from matplotlib.colors import to_rgba
    na, nb, nab = len(ref_only) + len(both), len(tool_only) + len(both), len(both)
    ra, rb = np.sqrt(na / np.pi), np.sqrt(nb / np.pi)
    lo, hi = abs(ra - rb), ra + rb
    for _ in range(60):   # centre distance that gives the shared area
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if lens_area(ra, rb, mid) > nab else (lo, mid)
    xa = x0 + ra
    xb = xa + (lo + hi) / 2
    left = Circle((xa, 0), ra, facecolor="white", edgecolor="none", zorder=1)
    ax.add_patch(left)
    ax.add_patch(Circle((xb, 0), rb, facecolor=to_rgba(color, ONE_SOURCE), edgecolor="none", zorder=2))
    shared = Circle((xb, 0), rb, facecolor=to_rgba(color, SHARED), edgecolor="none", zorder=3)
    ax.add_patch(shared)
    shared.set_clip_path(left)
    ax.add_patch(Circle((xa, 0), ra, facecolor="none", edgecolor=color, lw=1.3, zorder=4))

    def label(x0_, x1_, d, txt=None, kind="one"):
        txt = txt or f"{len(d):,}\n{d.CORRECT.mean():.0%}"
        colour = "white" if kind == "both" else "#222"
        if x1_ - x0_ >= narrow:
            ax.text((x0_ + x1_) / 2, 0, txt, ha="center", va="center", fontsize=size, color=colour, linespacing=1.1, zorder=5)
        else:   # a thin crescent: label it outside, left of the circle
            ax.text(x0_ - .8, 0, txt, ha="right", va="center", fontsize=size, color="#222", linespacing=1.1, zorder=5)
    label(xa - ra, xb - rb, ref_only)
    label(xb - rb, xa + ra, both, both_text or f"{nab:,}", "both")
    label(xa + ra, xb + rb, tool_only)
    return xa, xb, ra, rb


def euler_panel(ax, letter=""):
    """All fields: one Euler diagram, labels n and % correct, source names on top. The split of the
    curated-SDRF-only part (no HAMLET field / HAMLET field left empty) is given in the figure legend."""
    r_only, both, h_only, r_both = overlap_parts()
    xa, xb, ra, rb = euler_pair(ax, 0, r_only, both, h_only, "#555", size=8,
                                both_text=f"{len(both):,}\n{SOURCE_LABEL['reference'].split()[-1]} {r_both.CORRECT.mean():.0%}"
                                          f"\n{SOURCE_LABEL['hamlet_raw']} {both.CORRECT.mean():.0%}")
    top = max(ra, rb) + 2   # names at the outer ends, so they never collide
    ax.text(xa - ra, top, f"{SOURCE_LABEL['reference']}\n{len(r_only) + len(both):,} units", ha="left", va="bottom",
            fontsize=8.5, linespacing=1.15)
    ax.text(xb + rb, top, f"{SOURCE_LABEL['hamlet_raw']}\n{len(h_only) + len(both):,} units", ha="right", va="bottom",
            fontsize=8.5, linespacing=1.15)
    ax.set_xlim(-4, xb + rb + 4)
    ax.set_ylim(-max(ra, rb) - 2, max(ra, rb) + 12)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_title(ax, letter)


def euler_categories_panel(ax, letter="", gap=10):
    """The Euler diagram of panel c once per agent category, all on the same scale (area = units) and in
    the agent colour; columns outside the HAMLET schema have no category and appear in c only."""
    r_only, both, h_only, _ = overlap_parts()
    x0, top, centres = 0.0, 0.0, []
    for g in GROUPS[:3]:
        sel = lambda d: d[d.agent == g]   # noqa: E731
        xa, xb, ra, rb = euler_pair(ax, x0, sel(r_only), sel(both), sel(h_only), GROUP_COLOR[g], size=7)
        centres.append(((xa - ra + xb + rb) / 2, g))
        top = max(top, ra, rb)
        if g == GROUPS[0]:   # which circle is which, once, at the outer ends
            ax.text(xa - ra, max(ra, rb) + 1.5, SOURCE_LABEL["reference"].split()[-1], ha="left", va="bottom", fontsize=7.5)
            ax.text(xb + rb, max(ra, rb) + 1.5, SOURCE_LABEL["hamlet_raw"], ha="right", va="bottom", fontsize=7.5)
        x0 = xb + rb + gap
    for x, g in centres:
        ax.text(x, -top - 3, GROUP_LABEL[g], ha="center", va="top", fontsize=8.5, color=GROUP_COLOR[g])
    ax.set_xlim(-12, x0 - gap + 2)
    ax.set_ylim(-top - 10, top + 8)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_title(ax, letter)


def overlap_panel(ax, letter="", legend=True):
    """Judged (dataset, field) units in absolute numbers, split by who annotates them."""
    seg = overlap_segments()
    y = np.arange(len(seg))[::-1]
    for yi, (_, d) in zip(y, seg):
        left = 0.0
        for v in VERDICTS:
            w = d[v].sum()
            ax.barh(yi, w, left=left, color=JUDGE[v], edgecolor="white", linewidth=.4)
            left += w
        ax.text(left + 20, yi, f"{len(d):,}  ({d.CORRECT.mean():.0%} correct)", va="center", fontsize=7.5, color="#333")
    ax.set_yticks(y, [s for s, _ in seg])
    ax.set_xlim(0, max(len(d) for _, d in seg) * 1.3)
    ax.set_xlabel("(dataset, field) units, coloured by judge verdict")
    ax.grid(axis="y", visible=False)
    if legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=JUDGE[v], label=JUDGE_LABEL[v]) for v in VERDICTS],
                  loc="upper center", bbox_to_anchor=(.5, -.25), ncol=6, fontsize=7)
    panel_title(ax, letter, "Who annotates what")


def per_dataset():
    return FL.groupby(["split", "paper_id", "source"]).CORRECT.mean().unstack("source").dropna().reset_index()


def main_c(ax):
    d = per_dataset()
    for s, g in d.groupby("split"):
        ax.scatter(g.reference, g.hamlet_raw, s=18, alpha=.8, color=SPLIT_COLOR[s], label=f"{s} (n={len(g)})", lw=0)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1)
    above = (d.hamlet_raw > d.reference).sum()
    p = wilcoxon(d.hamlet_raw, d.reference).pvalue
    ax.text(.97, .03, f"{SOURCE_LABEL['hamlet_raw']} higher in {above}/{len(d)} datasets\nmedian "
            f"{d.hamlet_raw.median():.0%} vs {d.reference.median():.0%}, Wilcoxon p = {p:.1g}", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=7.5)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PCT); ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel(f"{SOURCE_LABEL['reference']}, judged correct")
    ax.set_ylabel(f"{SOURCE_LABEL['hamlet_raw']}, judged correct")
    ax.legend(loc="center left", bbox_to_anchor=(0, .4), fontsize=7.5)
    panel_title(ax, "c", "Per dataset (mean over its fields)")


def resolved_entities(min_datasets=8):
    """Per reference entity: datasets annotating it, share resolved per sample or run (more than one
    distinct value over the SDRF rows), share of its values the judge finds supported by the text, and
    the same for HAMLET's single value (NaN outside the HAMLET schema)."""
    sup = FL.assign(supported=FL.CORRECT + FL.PARTIAL)
    ref = sup[sup.source == "reference"].merge(resolution, on=["split", "paper_id", "unit"], how="inner",
                                               suffixes=("", "_sdrf"))
    g = ref.assign(varies=ref.n_distinct > 1).groupby("unit").agg(
        n=("paper_id", "size"), varies=("varies", "mean"), supported=("supported", "mean"), agent=("agent", "first"))
    g["hamlet"] = sup[sup.source == "hamlet_raw"].groupby("unit").supported.mean()
    return g[g.n >= min_datasets].reset_index()


def main_d(ax, min_varies=.3):
    allg = resolved_entities()
    rho, p = spearmanr(allg.varies, allg.supported)
    g = allg[allg.varies >= min_varies].sort_values("varies").reset_index(drop=True)
    y = np.arange(len(g))
    ax.barh(y, g.varies, color=[GROUP_COLOR[a] for a in g.agent], alpha=.25, height=.7)
    ax.scatter(g.supported, y, s=34, facecolor="white", edgecolor="#333", lw=1.3, zorder=3)
    inside = g.hamlet.notna()
    ax.scatter(g.hamlet[inside], y[inside], s=34, color=[GROUP_COLOR[a] for a in g.agent[inside]], zorder=4)
    for yi, r in g[~inside].iterrows():
        ax.text(1.01, yi, f"not in {tool()} schema", va="center", fontsize=6.8, color=NEUTRAL)
    ax.set_yticks(y, [f"{label(u)}{' ▪' if u in RUN_FIELDS else ''} ({n})" for u, n in zip(g.unit, g.n)], fontsize=8)
    for t, a in zip(ax.get_yticklabels(), g.agent):
        t.set_color(GROUP_COLOR[a])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(axis="y", visible=False)
    ref_ = ref()
    ax.set_xlabel(f"share of {ref_}s / of judged values")
    from matplotlib.patches import Patch
    handles = [Patch(color=NEUTRAL, alpha=.35, label=f"{ref_}s giving it per-sample/run values"),
               plt.Line2D([], [], ls="", marker="o", mfc="white", mec="#333", mew=1.3, label=f"{ref_} values supported by the text"),
               plt.Line2D([], [], ls="", marker="o", color="#555",
                          label=f"{SOURCE_LABEL['hamlet_raw']} value supported (one per dataset; agent colour)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.25), ncol=1, fontsize=7.5)
    ax.text(0, -.14, f"▪ run-level mapping (one value per raw file); (n) {ref_}s with the entity\n"
            f"over all {len(allg)} entities, per-sample resolution vs text support: Spearman ρ = {rho:.2f}, p = {p:.1g}",
            transform=ax.transAxes, fontsize=7, color="#555", va="top")
    panel_title(ax, "d", "Entities the reference resolves per sample or run")


def verdict_matrix(min_datasets=8):
    """{source: entity x verdict} mean share over the (dataset, field) units both sources annotate, for entities
    shared in >= min_datasets datasets; entity order (by agent, then mean correct of both) and dataset counts."""
    shared = shared_units()
    n = shared["hamlet_raw"].groupby("unit").size()
    keep = n[n >= min_datasets].index
    mats = {s: d[d.unit.isin(keep)].groupby("unit")[VERDICTS].mean() for s, d in shared.items()}
    agent = shared["hamlet_raw"].groupby("unit").agent.first()[keep]
    correct = (mats["reference"].CORRECT + mats["hamlet_raw"].CORRECT) / 2
    order = sorted(keep, key=lambda u: (GROUPS.index(agent[u]), -correct[u]))
    return mats, order, agent, n


DIFF_LIM = .6   # colour clipped beyond ±60 points; cell numbers stay exact


def supp_diff(ax):
    """Verdict (rows) by entity (columns): HAMLET's share minus the curated SDRF's, in percentage points;
    orange = more often in HAMLET, blue = more often in the curated SDRF."""
    mats, order, agent, n = verdict_matrix()
    d = (mats["hamlet_raw"] - mats["reference"]).loc[order, VERDICTS].T.values
    im = ax.imshow(d, cmap=diverging_cmap(), vmin=-DIFF_LIM, vmax=DIFF_LIM, aspect="auto")
    for i, j in np.ndindex(d.shape):
        if abs(d[i, j]) >= .005:
            ax.text(j, i, f"{d[i, j] * 100:+.0f}".replace("-", "−"), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(d[i, j]) > .45 else "#222")
    for j in range(1, len(order)):   # white gap between agent groups
        if agent[order[j]] != agent[order[j - 1]]:
            ax.axvline(j - .5, color="white", lw=3)
    ax.set_yticks(range(len(VERDICTS)), [JUDGE_LABEL[v] for v in VERDICTS])
    ax.set_xticks(range(len(order)), [f"{label(u)}{' †' if u in MISMATCH else ''} ({n[u]})" for u in order],
                  rotation=90)
    for t, u in zip(ax.get_xticklabels(), order):
        t.set_color(GROUP_COLOR[agent[u]])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=.02, pad=.01, extend="both")
    cb.set_ticks([-DIFF_LIM, 0, DIFF_LIM], labels=[f"more in\n{SOURCE_LABEL['reference']}", "0",
                                                   f"more in\n{SOURCE_LABEL['hamlet_raw']}"])
    cb.set_label("difference in share of verifiable values (points)")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="HAMLET", help="label for HAMLET in the figures, e.g. Framework")
    name = ap.parse_args().name
    SOURCE_LABEL["hamlet_raw"] = name
    GROUP_LABEL["not in HAMLET schema"] = f"Outside {tool()} schema"
    suffix = "" if name == "HAMLET" else f"_{name.lower()}"
    panel_dir = FIG if name == "HAMLET" else FIG / name.lower()

    FIG.mkdir(exist_ok=True); panel_dir.mkdir(exist_ok=True)
    main_panels = {"a": main_a, "b": main_b, "c": lambda ax: euler_panel(ax, "c"),
                   "d": lambda ax: euler_categories_panel(ax, "d")}
    fig = plt.figure(figsize=(16, 9))
    rows = fig.add_gridspec(2, 1, hspace=.35)
    # top row wider apart: panel b's long row labels sit left of its axis
    top = rows[0].subgridspec(1, 2, width_ratios=[1, 1.35], wspace=.95)
    bottom = rows[1].subgridspec(1, 2, width_ratios=[1, 1.35], wspace=.5)
    # panel a holds two bars: its top part, the verdict legend (for a and b) below it
    main_a(fig.add_subplot(top[0].subgridspec(2, 1, height_ratios=[1, 1.2])[0]))
    main_b(fig.add_subplot(top[1]))
    euler_panel(fig.add_subplot(bottom[0]), "c")
    euler_categories_panel(fig.add_subplot(bottom[1]), "d")
    save_composite(fig, FIG, "judge_main" + suffix); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    supp_diff(ax)
    save_composite(fig, FIG, "judge_supp" + suffix); plt.close(fig)

    save_panels(plt, panel_dir, "judge_main", main_panels,
                sizes={"a": (6, 1.6), "b": (6, 4), "c": (6, 4), "d": (8, 3.2)})
    if name != "HAMLET":
        return
    for f in (FIG / "panels").glob("judge_supp_*"):   # single panel now: the composite is the figure
        f.unlink()
    # panels taken out of the main figure, kept for reference
    save_panels(plt, FIG, "judge_unused", {"per_dataset": main_c, "resolved_entities": main_d,
                                           "overlap": overlap_panel, "aligned": aligned_panel,
                                           "category_bars": category_panel},
                sizes={"per_dataset": (5, 5), "resolved_entities": (7, 5), "overlap": (8, 3), "aligned": (6, 2.4),
                       "category_bars": (6, 3.2)})
    for f in (FIG / "panels").glob("judge_candidate_*"):
        f.unlink()

    g = resolved_entities()
    print(g.sort_values("varies", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
    from provenance import run_manifest

    # field_level.csv and reference_resolution.csv are read at import time
    with run_manifest(__file__, inputs=[RES / "field_level.csv", RES / "reference_resolution.csv"]):
        main()
