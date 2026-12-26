# English figures for the F1000Research article.
# Usage: python3 code/05_figures.py (after scripts 00-04)
# Inputs: data/derived/*.csv
# Outputs: figures/Figure1-4 .png/.pdf (300 dpi). Font: Liberation Sans. Width 150 mm; no text below 8 pt (F1000 figure guidelines).
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import LineCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK = "#191919"; INK2 = "#666666"; GRID = "#e4e4e4"
BLUE = "#257de0"; ORANGE = "#f47230"; AQUA = "#00a888"; GRAY = "#8a8a8a"; LGRAY = "#b5b5b5"

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300); fig.savefig(os.path.join(OUT, name + ".pdf")); plt.close(fig)

FW = 15.0  # figure width, cm
FS, FT = 8, 9  # smallest text and panel titles, pt
def axcm(fig, x, top, w, h, FH):
    """axes from cm measured from the left and from the top of the figure"""
    return fig.add_axes([x / FW, 1 - (top + h) / FH, w / FW, h / FH])
def tcm(fig, x, top, txt, FH, **kw):
    kw.setdefault("fontsize", FT); kw.setdefault("color", INK); kw.setdefault("va", "top")
    return fig.text(x / FW, 1 - top / FH, txt, **kw)
def tidy(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS)

# ---------------------------------------------------------------- Figure 1: ceiling of disaggregation (synthetic)
d = pd.read_csv(os.path.join(DER, "synthetic_disaggregation_rows.csv"))
SET = {"target_only": "Target prefecture only\n(39 municipalities)",
       "ten_prefectures": "10 prefectures\n(390 municipalities)",
       "nine_others": "9 other prefectures\n(target unseen)"}
MET = [("poisson", "Poisson regression", BLUE, "o"), ("mlp", "MLP", ORANGE, "s"),
       ("mlp_lag", "MLP + spatial lag", AQUA, "^"), ("gnn", "GNN (GraphSAGE)", GRAY, "D")]
FH = 11.6
fig = plt.figure(figsize=(FW / 2.54, FH / 2.54), dpi=300)
for r, u in enumerate((0.2, 0.5)):
    ax = axcm(fig, 1.9, 1.6 + r * 5.0, 12.8, 3.9, FH)
    ax.set_ylabel("Within-municipality\nSpearman correlation", fontsize=FS)
    du = d[d.unobs == u]
    for j, (key, lab, col, mk) in enumerate(MET):
        for i, s_ in enumerate(SET):
            v = du[(du.setting == s_) & (du.method == key)].rho_within.values
            x = i + (j - 1.5) * 0.17
            ax.scatter(np.full(len(v), x), v, s=7, color=col, alpha=0.45, lw=0)
            ax.scatter([x], [v.mean()], s=30, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3, label=lab if (i == 0 and r == 0) else None)
    orc = du[du.method == "gnn_oracle"].rho_within.mean()
    ax.axhline(orc, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(2.55, orc + 0.03, f"Upper reference (trained on cell-level counts) = {orc:.2f}", fontsize=FS, color=INK2, ha="right", va="bottom")
    ax.axhline(0, color=LGRAY, lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(SET.values()) if r == 1 else [""] * 3, fontsize=FS)
    ax.set_xlim(-0.55, 2.6); ax.set_ylim(-0.25, 1.05); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); tidy(ax)
    tcm(fig, 0.1, 1.05 + r * 5.0, f"{'AB'[r]}  Unobserved area factor = {int(u * 100)}% of variance", FH, fontweight="bold")
fig.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=4, frameon=False, fontsize=FS, handletextpad=0.2, columnspacing=1.0)
save(fig, "Figure1")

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
doms = [("child", "Maternal and child:\npreschool children who\nmoved in <1 year ago", [0, 0.25, 0.5, 1, 2, 4, 1e9], ["<0.25", "0.25–0.5", "0.5–1", "1–2", "2–4", "4+"]),
        ("adult", "Adult:\nresidents aged\n40–74 years", [0, 10, 50, 100, 200, 400, 1e9], ["<10", "10–50", "50–100", "100–200", "200–400", "400+"]),
        ("old", "Older adult:\nresidents aged ≥75\nyears living alone", [0, 1, 3, 5, 10, 20, 40, 1e9], ["<1", "1–3", "3–5", "5–10", "10–20", "20–40", "40+"])]
asp = 1 / np.cos(np.deg2rad(34.3)) * DLAT / DLON
MW = 3.0; MH = MW * ny * asp / nx  # map size, cm
FH = 2.1 + MH + 1.0 + MH + 1.5
fig = plt.figure(figsize=(FW / 2.54, FH / 2.54), dpi=300)
def draw(ax, arr, bounds, cols):
    ax.imshow(np.where(np.isnan(pref), np.nan, 0), origin="lower", cmap=ListedColormap(["#efefef"]), aspect=asp, interpolation="nearest")
    ax.imshow(np.ma.masked_invalid(arr), origin="lower", cmap=ListedColormap(cols), norm=BoundaryNorm(bounds, len(cols)), aspect=asp, interpolation="nearest")
    ax.add_collection(LineCollection(segs, colors="#ffffff", linewidths=0.3)); ax.set_axis_off()
tcm(fig, 0.0, 0.05, "A  Point estimate (persons per 250 m cell)", FH, fontweight="bold")
yB = 2.1 + MH + 0.3
tcm(fig, 0.0, yB, "B  Identification width (upper − lower bound) / point estimate", FH, fontweight="bold")
for k, (key, title, bnds, labs) in enumerate(doms):
    x0 = k * 5.0
    est = grid(b[key + "_est"].values, b)
    rel = grid(np.where(b[key + "_est"] > 0, b[key + "_W"] / np.maximum(b[key + "_est"], 1e-9), np.nan), b)
    BL = BLUES if len(labs) == 7 else BLUES[1:]
    tcm(fig, x0 + 0.1, 0.55, title, FH, fontsize=FS, fontweight="bold", linespacing=1.1)
    ax = axcm(fig, x0, 2.1, MW, MH, FH); draw(ax, est, bnds, BL)
    # vertical legend to the right of each map
    n = len(BL); bh = 0.36; start = 2.1 + MH - 0.2 - n * bh
    for i, (c, lab) in enumerate(zip(BL[::-1], labs[::-1])):  # darkest at the top
        top = start + i * bh
        lax = axcm(fig, x0 + MW + 0.08, top, 0.28, bh * 0.9, FH); lax.add_patch(plt.Rectangle((0, 0), 1, 1, color=c)); lax.set_axis_off()
        tcm(fig, x0 + MW + 0.42, top + bh * 0.45, lab, FH, fontsize=FS, color=INK2, va="center")
    tcm(fig, x0 + MW + 0.08, start - 0.45, "persons", FH, fontsize=FS, color=INK2)
    ax = axcm(fig, x0, yB + 0.7, MW, MH, FH); draw(ax, rel, RB, ORANGES)
# shared horizontal legend for row B
L0, BW_ = 1.2, 1.35
for i, c in enumerate(ORANGES):
    lax = axcm(fig, L0 + i * BW_, FH - 1.25, BW_ * 0.95, 0.3, FH); lax.add_patch(plt.Rectangle((0, 0), 1, 1, color=c)); lax.set_axis_off()
    tcm(fig, L0 + i * BW_ + BW_ * 0.475, FH - 0.88, RL[i], FH, fontsize=FS, color=INK2, ha="center")
tcm(fig, L0 + 7 * BW_ + 0.2, FH - 1.27, "× the point\nestimate", FH, fontsize=FS, color=INK2)
save(fig, "Figure2")

# ---------------------------------------------------------------- Figure 4: allocation simulation (synthetic)
df = pd.read_csv(os.path.join(DER, "allocation_results.csv"))
POL = [("perceived_need", "Perceived-need order\n(current practice)", AQUA),
       ("estimated_risk", "Estimated-risk order", ORANGE),
       ("uniform", "Uniform (proportional\nto older population)", LGRAY),
       ("value_no_observation", "Intervention value,\nno observation", "OUTLINE"),
       ("value_with_observation", "Intervention value +\nobservation (proposed)", BLUE),
       ("value_true_upper_bound", "Intervention value with true\nparameters (upper bound)", None)]
FH = 14.0
fig = plt.figure(figsize=(FW / 2.54, FH / 2.54), dpi=300)
tcm(fig, 0.0, 0.05, "A  20 nurse-years, misperception share 50%", FH, fontweight="bold")
ax = axcm(fig, 4.9, 0.7, 8.6, 5.4, FH)
g = df[(df.unobs == 0.2) & (df.voice == 0.5) & (df.fte == 20)].groupby("policy").gain.agg(["mean", "min", "max"])
for i, (key, lab, col) in enumerate(POL):
    y = len(POL) - 1 - i; m_, lo, hi = g.loc[key]
    if col == "OUTLINE":
        ax.barh(y, m_, height=0.62, color="white", edgecolor=BLUE, lw=0.9)
    else:
        ax.barh(y, m_, height=0.62, color=col if col else "white", edgecolor=GRAY if col is None else "none", hatch=None if col else "////", lw=0.6)
    ax.plot([lo, hi], [y, y], color=INK, lw=0.6)
    for xx in (lo, hi): ax.plot([xx, xx], [y - .12, y + .12], color=INK, lw=0.6)
    ax.text(-15, y, lab, ha="right", va="center", fontsize=FS, color=INK, fontweight="bold" if "proposed" in lab else "normal", linespacing=1.05)
    ax.text(hi + 15, y, f"{m_:.0f}", va="center", fontsize=FS, color=INK)
ax.set_xlim(0, 900); ax.set_ylim(-0.6, len(POL) - 0.4); ax.set_yticks([])
ax.set_xlabel("Adverse health events prevented per year", fontsize=FS)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); tidy(ax); ax.spines["left"].set_visible(False)
tcm(fig, 0.0, 7.5, "B  Sensitivity to misperception (20 nurse-years)", FH, fontweight="bold")
ax2 = axcm(fig, 2.0, 8.2, 8.6, 4.6, FH)
s_ = df[(df.unobs == 0.2) & (df.fte == 20)]
gs = s_.groupby(["policy", "voice"]).gain.mean().unstack(0); rel = gs.div(gs["uniform"], axis=0)
for key, col, ls, lab in [("value_true_upper_bound", GRAY, (0, (3, 2)), "Upper bound"), ("value_with_observation", BLUE, "-", "Proposed"),
                          ("estimated_risk", ORANGE, "-", "Estimated risk"), ("perceived_need", AQUA, "-", "Perceived need")]:
    ax2.plot(rel.index * 100, rel[key], color=col, lw=1.5 if ls == "-" else 1.1, ls=ls, marker="o" if ls == "-" else None, ms=3)
    dy = {"Proposed": 0.07, "Estimated risk": -0.07}.get(lab, 0)
    ax2.text(103, rel[key].iloc[-1] + dy, lab, fontsize=FS, color=INK, va="center")
ax2.axhline(1.0, color=LGRAY, lw=0.8, ls=(0, (1, 1.5))); ax2.text(103, 1.0, "Uniform", fontsize=FS, color=INK2, va="center")
ax2.set_xlim(0, 100); ax2.set_ylim(0.4, 2.1); ax2.set_xticks([0, 25, 50, 75, 100])
ax2.set_xlabel("Share of perceived need not aligned with true risk (%)", fontsize=FS)
ax2.set_ylabel("Ratio to uniform allocation", fontsize=FS)
ax2.grid(axis="y", color=GRID, lw=0.5); ax2.set_axisbelow(True); tidy(ax2)
save(fig, "Figure4")

# ---------------------------------------------------------------- Figure 3: national identification widths by municipality
import geopandas as gpd
from scipy.stats import spearmanr
mu = pd.read_csv(os.path.join(DER, "national_identification_municipal.csv"), dtype={"muni_code": str})
shp = gpd.read_file(os.path.join(DER, "national_municipalities_simplified.gpkg")).merge(mu, on="muni_code", how="left")
FH = 16.6
fig = plt.figure(figsize=(FW / 2.54, FH / 2.54), dpi=300)
ORB = [0, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0, 1e9]; ORL = ["<1.75", "1.75–2", "2–2.25", "2.25–2.5", "2.5–3", "3–4", "4+"]
cmap = ListedColormap(ORANGES); norm = BoundaryNorm(ORB, len(ORANGES))
main = shp[~shp.muni_code.str.startswith("47")]; oki = shp[shp.muni_code.str.startswith("47")]
tcm(fig, 0.0, 0.05, "A  Older adults living alone:\n    width / estimate by municipality", FH, fontweight="bold", linespacing=1.1)
MX, MY, MWc = 0.0, 1.0, 8.8
MHc = MWc * (45.8 - 30.0) / ((146.2 - 128.5) * np.cos(np.deg2rad(37)))
axm = axcm(fig, MX, MY, MWc, MHc, FH)
main.plot(ax=axm, column="old_ratio", cmap=cmap, norm=norm, linewidth=0, edgecolor="none", missing_kwds={"color": "#efefef"})
axm.set_xlim(128.5, 146.2); axm.set_ylim(30.0, 45.8); axm.set_aspect(1 / np.cos(np.deg2rad(37))); axm.set_axis_off(); axm.set_xlabel(""); axm.set_ylabel("")
def inset(x, top, w, h, xlim, ylim):
    ax_ = axcm(fig, x, top, w, h, FH)
    oki.plot(ax=ax_, column="old_ratio", cmap=cmap, norm=norm, linewidth=0.7, edgecolor="face")  # outline in fill colour so small islands stay visible
    ax_.set_xlim(*xlim); ax_.set_ylim(*ylim); ax_.set_aspect(1 / np.cos(np.deg2rad(26)))
    ax_.set_xticks([]); ax_.set_yticks([]); ax_.set_xlabel(""); ax_.set_ylabel("")
    for sp in ax_.spines.values(): sp.set_color(LGRAY); sp.set_linewidth(0.5)
    return ax_
# Okinawa (Okinawa Island, Miyako and Yaeyama) at a larger scale than the main map; Daito Islands in a small box
axok = inset(0.05, MY + 0.15, 5.2, 3.0, (122.85, 128.45), (23.95, 27.15))
axok.text(0.03, 0.96, "Okinawa (enlarged)", transform=axok.transAxes, fontsize=FS, color=INK2, va="top")
axok.text(127.5, 26.55, "Okinawa I.", fontsize=FS, color=INK2, ha="right", va="center")
axok.text(125.3, 25.05, "Miyako", fontsize=FS, color=INK2, ha="center", va="bottom")
axok.text(124.0, 24.75, "Yaeyama", fontsize=FS, color=INK2, ha="center", va="bottom")
axd = inset(4.1, MY + 1.6, 1.0, 1.45, (131.13, 131.40), (25.76, 26.08))
axd.text(0.5, 0.97, "Daito", transform=axd.transAxes, fontsize=FS, color=INK2, ha="center", va="top")
# vertical legend in the Pacific
bh = 0.36; LX = MWc - 1.9; LT = MY + MHc - 0.4 - 7 * bh
tcm(fig, LX, LT - 0.75, "Width /\nestimate", FH, fontsize=FS, color=INK2, linespacing=1.05)
for i, c in enumerate(ORANGES[::-1]):
    top = LT + i * bh
    lax = axcm(fig, LX, top, 0.3, bh * 0.9, FH); lax.add_patch(plt.Rectangle((0, 0), 1, 1, color=c)); lax.set_axis_off()
    tcm(fig, LX + 0.4, top + bh * 0.45, ORL[::-1][i], FH, fontsize=FS, color=INK2, va="center")
# B: ratio vs population per inhabited cell
TY = [("ward", "Wards", BLUE), ("city", "Cities", ORANGE), ("town_village", "Towns and villages", AQUA)]
tcm(fig, 9.3, 0.05, "B  Larger where residents\n    are sparse", FH, fontweight="bold", linespacing=1.1)
axb = axcm(fig, 10.6, 1.2, 4.2, 6.6, FH)
for t, lab, col in TY:
    s_ = mu[mu["type"] == t]
    axb.scatter(s_.pop_per_cell, s_.old_ratio, s=3, color=col, alpha=0.55, lw=0, label=lab)
axb.set_xscale("log"); axb.set_ylim(1.4, 5); axb.set_xlim(4, 2500)
axb.set_xlabel("Residents per inhabited\n250 m cell (municipal mean)", fontsize=FS)
axb.set_ylabel("Width / estimate (older adults)", fontsize=FS)
rho = spearmanr(mu.pop_per_cell, mu.old_ratio, nan_policy="omit")[0]
axb.text(0.97, 0.97, f"Spearman\nρ = {rho:.2f}", transform=axb.transAxes, ha="right", va="top", fontsize=FS, color=INK)
axb.grid(color=GRID, lw=0.5); axb.set_axisbelow(True); tidy(axb)
axb.legend(frameon=False, fontsize=FS, loc="upper left", bbox_to_anchor=(-0.32, -0.25), markerscale=3, handletextpad=0.2, ncol=1)
# C: distribution by municipality type, three target groups
CT = MY + MHc + 0.5
tcm(fig, 0.0, CT, "C  Width / estimate by municipality type", FH, fontweight="bold")
for j, (k, title, lim) in enumerate([("child", "Preschool children\nmoved in <1 year", (5, 25)), ("adult", "Aged 40–74\n", (0.9, 1.6)),
                                     ("old", "Aged ≥75\nliving alone", (1.5, 4.0))]):
    ax = axcm(fig, 1.4 + j * 4.75, CT + 1.6, 3.6, FH - CT - 2.7, FH)
    data = [mu.loc[mu["type"] == t, k + "_ratio"].dropna().values for t, _, _ in TY]
    bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=0.9),
                    whiskerprops=dict(lw=0.6, color=INK2), capprops=dict(lw=0.6, color=INK2), boxprops=dict(lw=0))
    for patch, (_, _, col) in zip(bp["boxes"], TY): patch.set_facecolor(col); patch.set_alpha(0.85)
    ax.set_ylim(*lim); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Wards", "Cities", "Towns,\nvillages"], fontsize=FS)
    ax.set_title(title, fontsize=FS, color=INK, pad=3, linespacing=1.05)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); tidy(ax)
save(fig, "Figure3")
print("figures written to", OUT)
