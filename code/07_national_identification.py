"""National extension of Study 2: identification widths for the three target groups in every inhabited 250 m cell
of Japan, summarised by municipality. Run 06_national_data.py first. Definitions are in idwidth.py.

Municipality type from the code (digits 3-5): 100-199 = wards of designated cities and Tokyo special wards,
200-299 = cities, 300 and above = towns and villages.
Outputs: data/derived/national_identification_cells.csv.gz (one row per inhabited cell),
         data/derived/national_identification_municipal.csv (one row per municipality),
         data/derived/national_identification_summary.txt
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idwidth import compute_bounds, DOMAINS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw"); DER = os.path.join(ROOT, "data", "derived")

# compute_bounds reads data/raw/estat_<ID>/; point it at the national copies through a temporary view
NAT = os.path.join(RAW, "national_view"); os.makedirs(NAT, exist_ok=True)
for sid in ("T001142", "T001145", "T001082"):
    link = os.path.join(NAT, f"estat_{sid}")
    if not os.path.exists(link):
        os.symlink(os.path.join(RAW, f"estat_{sid}_national"), link)

cells = pd.read_csv(os.path.join(DER, "national_mesh250_cells.csv.gz"), dtype={"mesh250": str, "muni_code": str})
out, share40, share40_pref = compute_bounds(cells[["mesh250", "muni_code", "muni_name", "pref_name"]], NAT)
keep = ["mesh250", "muni_code", "pop"] + [f"{k}_{s}" for k in DOMAINS for s in ("est", "L", "U", "W", "secret")]
o = out[keep].copy()
for k in DOMAINS:
    for s in ("est", "L", "U", "W"): o[f"{k}_{s}"] = o[f"{k}_{s}"].round(3)
o.to_csv(os.path.join(DER, "national_identification_cells.csv.gz"), index=False, compression="gzip")

# ---- municipal summary
c3 = out.muni_code.str[2:5].astype(int)
out["type"] = np.select([c3 < 200, c3 < 300], ["ward", "city"], "town_village")
g = out.groupby("muni_code")
mu = pd.DataFrame({"muni_name": g.muni_name.first(), "pref_name": g.pref_name.first(), "type": g["type"].first(),
                   "pop": g["pop"].sum(), "cells": g.size(), "secret_cell_share": g.child_secret.mean()})
mu["secret_pop_share"] = out[out.child_secret].groupby("muni_code")["pop"].sum().reindex(mu.index).fillna(0) / mu["pop"]
mu["pop_per_cell"] = mu["pop"] / mu["cells"]
for k in DOMAINS:
    mu[f"{k}_est"] = g[f"{k}_est"].sum(); mu[f"{k}_W"] = g[f"{k}_W"].sum()
    mu[f"{k}_ratio"] = mu[f"{k}_W"] / mu[f"{k}_est"]
mu.reset_index().to_csv(os.path.join(DER, "national_identification_municipal.csv"), index=False)

lines = []; P = lambda *a: lines.append(" ".join(str(x) for x in a))
P("inhabited cells", len(out), "| population (sum of cells)", int(out["pop"].sum()), "| municipal units", len(mu))
P("cells assigned to the nearest municipality", int((cells.assigned == "nearest").sum()))
P("cells in suppression groups", int(out.child_secret.sum()), f"({out.child_secret.mean():.3f});",
  "population in them", int(out.loc[out.child_secret, "pop"].sum()))
P("municipal units by type", mu["type"].value_counts().to_dict())
for k, name in DOMAINS.items():
    e, W = out[k + "_est"], out[k + "_W"]; ok = e >= 1
    P(f"\n[{name}] estimate total {e.sum():.0f}; sum of lower bounds {out[k + '_L'].sum():.0f}; sum of upper bounds {out[k + '_U'].sum():.0f}")
    P(f"  cells: median width/estimate (estimate >= 1) {np.median(W[ok] / e[ok]):.2f}; share with width >= estimate {(W[ok] >= e[ok]).mean():.3f}")
    r = mu[k + "_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    q = r.quantile([0, .1, .25, .5, .75, .9, 1]).round(2).tolist()
    P(f"  municipal sum(width)/sum(estimate): min/p10/p25/median/p75/p90/max {q}")
    for t in ("ward", "city", "town_village"):
        rt = mu.loc[mu["type"] == t, k + "_ratio"].dropna()
        P(f"    {t}: n {len(rt)}, median {rt.median():.2f}, IQR {rt.quantile(.25):.2f}-{rt.quantile(.75):.2f}")
    rho1 = spearmanr(mu.loc[r.index, "pop_per_cell"], r)[0]; rho2 = spearmanr(mu.loc[r.index, "secret_pop_share"], r)[0]
    P(f"  Spearman: ratio vs population per inhabited cell {rho1:.2f}; ratio vs share of population in suppressed groups {rho2:.2f}")
    nara = mu[mu.pref_name == "奈良県"][k + "_ratio"]
    P(f"  Nara municipalities: median {nara.median():.2f}; national percentile of Nara median {(r < nara.median()).mean():.2f}")
P("\nshare of 40-64 among 20-64 by municipality: national range", round(share40.min(), 3), "-", round(share40.max(), 3))
txt = "\n".join(lines); print(txt)
open(os.path.join(DER, "national_identification_summary.txt"), "w").write(txt + "\n")
