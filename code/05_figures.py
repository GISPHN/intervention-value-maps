# English figures for the F1000Research article.
# Usage: python3 code/05_figures.py (after scripts 00-04)
# Inputs: data/derived/*.csv
# Outputs: figures/Figure1-3 .png/.pdf (300 dpi). Font: Liberation Sans.
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import LineCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK = "#191919"; INK2 = "#666666"; GRID = "#e4e4e4"
BLUE = "#257de0"; ORANGE = "#f47230"; AQUA = "#00a888"; GRAY = "#8a8a8a"; LGRAY = "#b5b5b5"

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300); fig.savefig(os.path.join(OUT, name + ".pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 1: ceiling of disaggregation (synthetic)
d = pd.read_csv(os.path.join(DER, "synthetic_disaggregation_rows.csv"))
SET = {"target_only": "Target prefecture only\n(39 municipalities)",
       "ten_prefectures": "10 prefectures\n(390 municipalities)",
       "nine_others": "9 other prefectures\n(target unseen)"}
MET = [("poisson", "Poisson regression", BLUE, "o"), ("mlp", "MLP", ORANGE, "s"),
       ("mlp_lag", "MLP + spatial lag", AQUA, "^"), ("gnn", "GNN (GraphSAGE)", GRAY, "D")]
fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 7.2 / 2.54), dpi=300, sharey=True)
for ax, u in zip(axes, (0.2, 0.5)):
    du = d[d.unobs == u]
    for j, (key, lab, col, mk) in enumerate(MET):
        for i, s in enumerate(SET):
            v = du[(du.setting == s) & (du.method == key)].rho_within.values
            x = i + (j - 1.5) * 0.17
            ax.scatter(np.full(len(v), x), v, s=5, color=col, alpha=0.45, lw=0)
            ax.scatter([x], [v.mean()], s=22, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3,
                       label=lab if i == 0 else None)
    orc = du[du.method == "gnn_oracle"].rho_within.mean()
    ax.axhline(orc, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(2.45, orc + 0.02, f"Upper reference (trained on\ncell-level counts) = {orc:.2f}", fontsize=5.6, color=INK2, ha="right", va="bottom")
    ax.axhline(0, color=LGRAY, lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(SET.values()), fontsize=5.8)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(-0.25, 1.0)
    ax.set_title(f"Unobserved area factor = {int(u*100)}% of variance", fontsize=7, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Within-municipality Spearman correlation\n(estimated vs true relative risk)", fontsize=6.5)
axes[0].legend(frameon=False, fontsize=5.8, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(); save(fig, "Figure1")

# ---------------------------------------------------------------- Figure 2: identification width (real data, Nara)
base = pd.read_csv(os.path.join(DER, "nara_mesh250_cells.csv"), dtype={"mesh250": str})
b = pd.read_csv(os.path.join(DER, "identification_bounds.csv"), dtype={"mesh250": str})
DLON, DLAT = 11.25 / 3600, 7.5 / 3600
lon0, lat0 = base.lon.min(), base.lat.min()
base["ix"] = np.round((base.lon - lon0) / DLON).astype(int); base["iy"] = np.round((base.lat - lat0) / DLAT).astype(int)
nx, ny = base.ix.max() + 1, base.iy.max() + 1
b = b.merge(base[["mesh250", "ix", "iy"]], on="mesh250")
def grid(vals, idx_df):
    g = np.full((ny, nx), np.nan); g[idx_df.iy.values, idx_df.ix.values] = vals; return g
pref = grid(np.ones(len(base)), base); muni = grid(base.muni_code.values.astype(float), base)
segs = []
for y in range(ny):
    for x in range(nx):
        a = muni[y, x]
        if np.isnan(a): continue
        if x + 1 < nx and not np.isnan(muni[y, x + 1]) and muni[y, x + 1] != a: segs.append([(x + .5, y - .5), (x + .5, y + .5)])
        if y + 1 < ny and not np.isnan(muni[y + 1, x]) and muni[y + 1, x] != a: segs.append([(x - .5, y + .5), (x + .5, y + .5)])
BLUES = ["#dbe9fa", "#b3d1f4", "#7fb0ea", "#4a8fe0", "#257de0", "#1a5aa8", "#123f78"]
ORANGES = ["#fde6d8", "#fbc7a6", "#f8a06f", "#f47230", "#d0561b", "#9e3f12", "#6b2a0c"]
doms = [("child", "Maternal and child:\npreschool children who moved in <1 year ago", [0, 0.25, 0.5, 1, 2, 4, 1e9], ["<.25", ".25–.5", ".5–1", "1–2", "2–4", "4+"]),
        ("adult", "Adult:\nresidents aged 40–74 years", [0, 10, 50, 100, 200, 400, 1e9], ["<10", "10–", "50–", "100–", "200–", "400+"]),
        ("old", "Older adult:\nresidents aged ≥75 years living alone", [0, 1, 3, 5, 10, 20, 40, 1e9], ["<1", "1–3", "3–5", "5–10", "10–20", "20–40", "40+"])]
RB = [0, 1, 2, 3, 5, 10, 20, 1e9]; RL = ["<1", "1–2", "2–3", "3–5", "5–10", "10–20", "20+"]
fig = plt.figure(figsize=(16 / 2.54, 15.5 / 2.54), dpi=300)
asp = 1 / np.cos(np.deg2rad(34.3)) * DLAT / DLON; W_, H_ = 0.325, 0.37
def draw(ax, arr, bounds, cols):
    ax.imshow(np.where(np.isnan(pref), np.nan, 0), origin="lower", cmap=ListedColormap(["#efefef"]), aspect=asp, interpolation="nearest")
    ax.imshow(np.ma.masked_invalid(arr), origin="lower", cmap=ListedColormap(cols), norm=BoundaryNorm(bounds, len(cols)), aspect=asp, interpolation="nearest")
    ax.add_collection(LineCollection(segs, colors="#ffffff", linewidths=0.3)); ax.set_axis_off()
def legend(x, y, cols, labs, unit):
    lax = fig.add_axes([x, y, W_ - 0.03, 0.016])
    for i, c in enumerate(cols):
        lax.add_patch(plt.Rectangle((i, 0), 0.94, 1, color=c))
        lax.text(i + 0.47, -0.4, labs[i], ha="center", va="top", fontsize=4.6, color=INK2)
    lax.set_xlim(0, len(cols) + 1.6); lax.set_ylim(-2.2, 1); lax.set_axis_off()
    lax.text(len(cols) + 0.1, 0.5, unit, va="center", fontsize=4.8, color=INK2)
for k, (key, title, bnds, labs) in enumerate(doms):
    x0 = 0.005 + k * 0.333
    est = grid(b[key + "_est"].values, b)
    rel = grid(np.where(b[key + "_est"] > 0, b[key + "_W"] / np.maximum(b[key + "_est"], 1e-9), np.nan), b)
    BL = BLUES if len(labs) == 7 else BLUES[1:]
    ax = fig.add_axes([x0, 0.555, W_, H_]); draw(ax, est, bnds, BL)
    ax.set_title(title, fontsize=6.3, color=INK, pad=2, fontweight="bold")
    legend(x0 + 0.02, 0.535, BL, labs, "persons")
    ax = fig.add_axes([x0, 0.115, W_, H_]); draw(ax, rel, RB, ORANGES)
    legend(x0 + 0.02, 0.095, ORANGES, RL, "×")
fig.text(0.005, 0.975, "A  Point estimate (persons per 250 m cell)", fontsize=7.2, fontweight="bold", color=INK)
fig.text(0.005, 0.515, "B  Identification width relative to the point estimate (upper − lower bound) / estimate", fontsize=7.2, fontweight="bold", color=INK)
fig.text(0.005, 0.004, "Source: 2020 Population Census of Japan, 250 m grid statistics (population and households; employment, schooling and duration of residence) and small-area\n"
         "statistics (5-year age groups by municipality), e-Stat. None of the three quantities is tabulated directly. Bounds use no modelling assumptions; estimates assume\n"
         "independence (maternal-child, older adult) or the municipal age structure (adult). Suppressed cells use bounds of their aggregation group. Grey: uninhabited; white lines: municipal borders.",
         fontsize=4.7, color=INK2, va="bottom", linespacing=1.35)
save(fig, "Figure2")

# ---------------------------------------------------------------- Figure 3: allocation simulation (synthetic)
df = pd.read_csv(os.path.join(DER, "allocation_results.csv"))
POL = [("perceived_need", "Perceived-need order (current practice)", AQUA),
       ("estimated_risk", "Estimated-risk order", ORANGE),
       ("uniform", "Uniform (proportional to older population)", LGRAY),
       ("value_no_observation", "Intervention value, no observation", "OUTLINE"),
       ("value_with_observation", "Intervention value + observation (proposed)", BLUE),
       ("value_true_upper_bound", "Intervention value with true parameters (upper bound)", None)]
fig = plt.figure(figsize=(16 / 2.54, 7.4 / 2.54), dpi=300)
ax = fig.add_axes([0.335, 0.19, 0.25, 0.68])
g = df[(df.unobs == 0.2) & (df.voice == 0.5) & (df.fte == 20)].groupby("policy").gain.agg(["mean", "min", "max"])
for i, (key, lab, col) in enumerate(POL):
    y = len(POL) - 1 - i; m_, lo, hi = g.loc[key]
    if col == "OUTLINE":
        ax.barh(y, m_, height=0.62, color="white", edgecolor=BLUE, lw=0.9)
    else:
        ax.barh(y, m_, height=0.62, color=col if col else "white", edgecolor=GRAY if col is None else "none", hatch=None if col else "////", lw=0.6)
    ax.plot([lo, hi], [y, y], color=INK, lw=0.6)
    for xx in (lo, hi): ax.plot([xx, xx], [y - .12, y + .12], color=INK, lw=0.6)
    ax.text(-15, y, lab, ha="right", va="center", fontsize=5.6, color=INK, fontweight="bold" if "proposed" in lab else "normal")
    ax.text(hi + 15, y, f"{m_:.0f}", va="center", fontsize=5.8, color=INK)
ax.set_xlim(0, 900); ax.set_ylim(-0.6, len(POL) - 0.4); ax.set_yticks([])
ax.set_xlabel("Adverse health events prevented per year", fontsize=6.0)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(labelsize=5.8)
ax.text(-1.25, 1.05, "A  20 nurse-years, misperception share 50%", transform=ax.transAxes, fontsize=6.8, fontweight="bold", color=INK)
ax2 = fig.add_axes([0.70, 0.19, 0.2, 0.68])
s = df[(df.unobs == 0.2) & (df.fte == 20)]
gs = s.groupby(["policy", "voice"]).gain.mean().unstack(0); rel = gs.div(gs["uniform"], axis=0)
for key, col, ls, lab in [("value_true_upper_bound", GRAY, (0, (3, 2)), "Upper bound"), ("value_with_observation", BLUE, "-", "Proposed"),
                          ("estimated_risk", ORANGE, "-", "Estimated risk"), ("perceived_need", AQUA, "-", "Perceived need")]:
    ax2.plot(rel.index * 100, rel[key], color=col, lw=1.3 if ls == "-" else 1.0, ls=ls, marker="o" if ls == "-" else None, ms=2.3)
    dy = {"Proposed": 0.08, "Estimated risk": -0.08}.get(lab, 0)
    ax2.text(102, rel[key].iloc[-1] + dy, lab, fontsize=5.5, color=INK, va="center")
ax2.axhline(1.0, color=LGRAY, lw=0.8, ls=(0, (1, 1.5))); ax2.text(102, 1.0, "Uniform", fontsize=5.5, color=INK2, va="center")
ax2.set_xlim(0, 100); ax2.set_ylim(0.4, 2.1); ax2.set_xticks([0, 25, 50, 75, 100])
ax2.set_xlabel("Share of perceived need not aligned\nwith true risk (%)", fontsize=6.0)
ax2.set_ylabel("Ratio to uniform allocation", fontsize=6.0)
ax2.grid(axis="y", color=GRID, lw=0.5); ax2.set_axisbelow(True)
for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
ax2.tick_params(labelsize=5.8)
ax2.text(-0.3, 1.05, "B  Sensitivity to misperception", transform=ax2.transAxes, fontsize=6.8, fontweight="bold", color=INK)
fig.text(0.01, 0.01, "Synthetic prefecture (1.32 million residents). Bars: mean of 5 replications; whiskers: min–max. Unobserved area factor = 20% of variance.",
         fontsize=5.0, color=INK2)
save(fig, "Figure3")
print("figures written to", OUT)

# ---------------------------------------------------------------- Figure 4: national identification widths by municipality
import geopandas as gpd
from scipy.stats import spearmanr
mu = pd.read_csv(os.path.join(DER, "national_identification_municipal.csv"), dtype={"muni_code": str})
shp = gpd.read_file(os.path.join(DER, "national_municipalities_simplified.gpkg")).merge(mu, on="muni_code", how="left")
fig = plt.figure(figsize=(16 / 2.54, 11.5 / 2.54), dpi=300)
# A: map of the ratio for older adults living alone
ORB = [0, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0, 1e9]; ORL = ["<1.75", "1.75–2", "2–2.25", "2.25–2.5", "2.5–3", "3–4", "4+"]
cmap = ListedColormap(ORANGES); norm = BoundaryNorm(ORB, len(ORANGES))
main = shp[~shp.muni_code.str.startswith("47")]; oki = shp[shp.muni_code.str.startswith("47")]
axm = fig.add_axes([0.0, 0.10, 0.52, 0.80])
for d_, ax_ in ((main, axm),):
    d_.plot(ax=ax_, column="old_ratio", cmap=cmap, norm=norm, linewidth=0, edgecolor="none", missing_kwds={"color": "#efefef"})
axm.set_xlim(128.5, 146.2); axm.set_ylim(30.0, 45.8); axm.set_aspect(1 / np.cos(np.deg2rad(37))); axm.set_axis_off(); axm.set_xlabel(''); axm.set_ylabel('')
def inset(rect, xlim, ylim, label, top=False):
    ax_ = fig.add_axes(rect)
    oki.plot(ax=ax_, column="old_ratio", cmap=cmap, norm=norm, linewidth=0.7, edgecolor="face")  # outline in fill colour so small islands stay visible
    ax_.set_xlim(*xlim); ax_.set_ylim(*ylim); ax_.set_aspect(1 / np.cos(np.deg2rad(26)))
    ax_.set_xticks([]); ax_.set_yticks([]); ax_.set_xlabel(""); ax_.set_ylabel("")
    for sp in ax_.spines.values(): sp.set_color(LGRAY); sp.set_linewidth(0.5)
    ax_.text(0.04 if not top else 0.5, 0.04 if not top else 0.97, label, transform=ax_.transAxes, fontsize=5.0, color=INK2,
             ha="left" if not top else "center", va="bottom" if not top else "top")
    return ax_
# Okinawa (Okinawa Island, Miyako and Yaeyama) at a larger scale than the main map; Daito Islands in a small box
axok = inset([0.005, 0.63, 0.32, 0.28], (122.85, 128.45), (23.95, 27.15), "")
axok.text(0.03, 0.96, "Okinawa (enlarged)", transform=axok.transAxes, fontsize=5.0, color=INK2, va="top")
for x_, y_, t_ in ((127.55, 26.75, "Okinawa I."), (125.3, 25.05, "Miyako"), (123.9, 24.75, "Yaeyama")):
    axok.text(x_, y_, t_, fontsize=4.6, color=INK2, ha="right" if t_ == "Okinawa I." else "center", va="center" if t_ == "Okinawa I." else "bottom")
inset([0.255, 0.645, 0.06, 0.10], (131.15, 131.38), (25.76, 26.08), "Daito Is.", top=True)
lax = fig.add_axes([0.05, 0.05, 0.44, 0.03])
for i, c in enumerate(ORANGES):
    lax.add_patch(plt.Rectangle((i, 0), 0.94, 1, color=c)); lax.text(i + 0.47, -0.45, ORL[i], ha="center", va="top", fontsize=4.8, color=INK2)
lax.set_xlim(0, len(ORANGES)); lax.set_ylim(-2.4, 1); lax.set_axis_off()
fig.text(0.005, 0.955, "A  Older adults living alone: identification width / estimate, by municipality", fontsize=6.8, fontweight="bold", color=INK)
# B: ratio vs population per inhabited cell
TY = [("ward", "Wards (designated cities, Tokyo)", BLUE), ("city", "Cities", ORANGE), ("town_village", "Towns and villages", AQUA)]
axb = fig.add_axes([0.62, 0.58, 0.35, 0.34])
for t, lab, col in TY:
    s = mu[mu["type"] == t]
    axb.scatter(s.pop_per_cell, s.old_ratio, s=2.5, color=col, alpha=0.55, lw=0, label=lab)
axb.set_xscale("log"); axb.set_ylim(1.4, 5); axb.set_xlabel("Residents per inhabited 250 m cell (municipal mean)", fontsize=5.8)
axb.set_ylabel("Width / estimate\n(older adults living alone)", fontsize=5.8)
rho = spearmanr(mu.pop_per_cell, mu.old_ratio, nan_policy="omit")[0]
axb.text(0.97, 0.95, f"Spearman ρ = {rho:.2f}", transform=axb.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
axb.legend(frameon=False, fontsize=5.0, loc="upper right", bbox_to_anchor=(1.0, 0.88), markerscale=2.5, handletextpad=0.2)
axb.grid(color=GRID, lw=0.5); axb.set_axisbelow(True); axb.tick_params(labelsize=5.5)
for sp in ("top", "right"): axb.spines[sp].set_visible(False)
fig.text(0.56, 0.955, "B  Width is larger where residents are sparse", fontsize=6.8, fontweight="bold", color=INK)
# C: distribution by municipality type, three target groups
fig.text(0.56, 0.44, "C  Width / estimate by municipality type", fontsize=6.8, fontweight="bold", color=INK)
for j, (k, title, lim) in enumerate([("child", "Preschool children\nmoved in <1 year", (5, 25)), ("adult", "Aged 40–74", (0.9, 1.6)),
                                     ("old", "Aged ≥75 living alone", (1.5, 4.0))]):
    ax = fig.add_axes([0.62 + j * 0.125, 0.10, 0.095, 0.27])
    data = [mu.loc[mu["type"] == t, k + "_ratio"].dropna().values for t, _, _ in TY]
    bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=0.8),
                    whiskerprops=dict(lw=0.6, color=INK2), capprops=dict(lw=0.6, color=INK2), boxprops=dict(lw=0))
    for patch, (_, _, col) in zip(bp["boxes"], TY): patch.set_facecolor(col); patch.set_alpha(0.85)
    ax.set_ylim(*lim); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["W", "C", "T"], fontsize=5.5)
    ax.set_title(title, fontsize=5.5, color=INK, pad=2); ax.tick_params(labelsize=5.2)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.text(0.62, 0.005, "W: wards; C: cities; T: towns and villages. Boxes: interquartile range;\nwhiskers: 1.5 × IQR. Source: 2020 Population Census of Japan (e-Stat);\nboundaries: National Land Numerical Information N03 (2026).",
         fontsize=4.6, color=INK2, va="bottom")
save(fig, "Figure4")
print("Figure 4 written")
