"""Study 2: point estimates and assumption-free bounds (identification widths) for three target groups
of public health nursing in 250 m cells of Nara Prefecture, from the 2020 Population Census.

Run 00_mesh_base.py and 01_download_estat.py first. Definitions are in idwidth.py.
Outputs: data/derived/identification_bounds.csv, data/derived/identification_summary.txt
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idwidth import compute_bounds, DOMAINS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw"); DER = os.path.join(ROOT, "data", "derived")

cells = pd.read_csv(os.path.join(DER, "nara_mesh250_cells.csv"), dtype={"mesh250": str, "muni_code": str})
out, share40, share40_pref = compute_bounds(cells[["mesh250", "muni_code", "muni_name", "lon", "lat"]], RAW)
out.to_csv(os.path.join(DER, "identification_bounds.csv"), index=False)
share40_pref = share40_pref.iloc[0]
doms = {k: (None, None, v) for k, v in DOMAINS.items()}

lines = []; P = lambda *a: lines.append(" ".join(str(x) for x in a))
P("inhabited cells", len(out), "| population (sum of cells)", int(out["pop"].sum()))
for k, (_, _, name) in doms.items():
    e, W = out[k + "_est"], out[k + "_W"]; ok = e >= 1
    P(f"\n[{name}] estimate total {e.sum():.0f}; sum of lower bounds {out[k + '_L'].sum():.0f}; sum of upper bounds {out[k + '_U'].sum():.0f}")
    P(f"  median width/estimate (cells with estimate >= 1) {np.median(W[ok] / e[ok]):.2f}; share of cells with width >= estimate {(W[ok] >= e[ok]).mean():.3f}")
    P(f"  cells in suppression groups {int(out[k + '_secret'].sum())}")
    mu = out.groupby("muni_code").agg(name=("muni_name", "first"), e=(k + "_est", "sum"), W=(k + "_W", "sum"))
    mu["r"] = mu.W / mu.e
    P("  municipal sum(width)/sum(estimate): max", mu.r.idxmax(), round(mu.r.max(), 2),
      "| min", mu.r.idxmin(), round(mu.r.min(), 2), "(municipality codes)")
P("\nmunicipal share of 40-64 among 20-64: prefecture", round(share40_pref, 3), "| range", round(share40.min(), 3), "-", round(share40.max(), 3))
txt = "\n".join(lines); print(txt)
open(os.path.join(DER, "identification_summary.txt"), "w").write(txt + "\n")
