"""Shared functions for the identification-width analysis (Study 2), used for Nara Prefecture
(02_identification_width.py) and for all municipalities of Japan (07_national_identification.py).

Target quantities (none is tabulated directly at 250 m):
  child : preschool children with < 1 year at the current residence.
          U = preschool children, R = residents with < 1 year of residence, N = respondents to duration of residence.
          Frechet bounds max(0, U + R - N) <= theta <= min(U, R); estimate U*R/N (independence).
          N is set to max(N, U, R) because "not stated" is excluded from N.
  adult : residents aged 40-74. 65-74 is exact; 40-64 lies within 20-64.
          bounds [65-74, 65-74 + 20-64]; estimate uses the municipal share of 40-64 among 20-64 (table T001082).
  old   : residents aged >= 75 living alone. S = older (65+) single-person households, P65, P75.
          bounds max(0, S - (P65 - P75)) <= theta <= min(S, P75); estimate S*P75/P65 (independence).
Suppressed cells (HTKSYORI = 2) publish total population only; their attributes are added to a receiving cell
(HTKSYORI = 1). Bounds (L_G, U_G) are computed for each aggregation group G and assigned to member cells as
  U_i = min(pop_i, U_G),  L_i = max(0, L_G - sum_{j != i} min(pop_j, U_G))
(valid, not necessarily the narrowest). The group estimate is split in proportion to population.
"""
import os, io, glob, zipfile
import numpy as np, pandas as pd

DOMAINS = {"child": "preschool children, < 1 year at residence",
           "adult": "residents aged 40-74", "old": "residents aged >= 75 living alone"}

def read_tbl(raw, stat, pattern="*.zip"):
    """Read e-Stat statistical-GIS text tables (cp932; line 2 holds Japanese labels)."""
    out = []
    for path in sorted(glob.glob(os.path.join(raw, f"estat_{stat}", pattern))):
        with zipfile.ZipFile(path) as zf:
            t = zf.read([n for n in zf.namelist() if n.endswith(".txt")][0]).decode("cp932").splitlines()
        out.append(pd.read_csv(io.StringIO("\n".join([t[0]] + t[2:])), dtype=str))
    return pd.concat(out, ignore_index=True)

num = lambda s: pd.to_numeric(s.replace("-", "0"), errors="coerce")

def share_40_64(raw):
    """Municipal share of 40-64 among 20-64 (small-area table T001082, municipal rows HYOSYO = 1).
    Returns (Series indexed by 5-digit municipality code, Series indexed by 2-digit prefecture code)."""
    sa = read_tbl(raw, "T001082"); sa = sa[sa.HYOSYO == "1"]
    a20_64 = sum(num(sa[f"T001082{k:03d}"]) for k in range(6, 15))
    a40_64 = sum(num(sa[f"T001082{k:03d}"]) for k in range(10, 15))
    code = sa.KEY_CODE.str[:5].values
    share = pd.Series((a40_64 / a20_64).values, index=code)
    pref = pd.DataFrame({"p": code, "a": a40_64.values, "b": a20_64.values})
    pref["p"] = pref.p.str[:2]; pref = pref.groupby("p").sum()
    return share, pref.a / pref.b

def load_grid(raw):
    t42 = read_tbl(raw, "T001142"); t45 = read_tbl(raw, "T001145")
    def prep(t, cols):
        d = pd.DataFrame({"mesh250": t.KEY_CODE, "flag": pd.to_numeric(t.HTKSYORI, errors="coerce").fillna(0).astype(int),
                          "to": t.HTKSAKI})
        for k, c in cols.items(): d[k] = num(t[c])
        return d
    # T001142: 001 population, 016 aged 20+, 019 aged 65+, 022 aged 75+, 049 older single-person households
    A = prep(t42, {"pop": "T001142001", "p20": "T001142016", "p65": "T001142019", "p75": "T001142022", "S": "T001142049"})
    # T001145: 019 preschool children, 067 residence < 1 year, 064-079 (every 3rd) duration-of-residence categories
    B = prep(t45, {"U6": "T001145019", "R1": "T001145067", **{f"res{k}": f"T001145{k:03d}" for k in (64, 67, 70, 73, 76, 79)}})
    A = A.drop_duplicates("mesh250"); B = B.drop_duplicates("mesh250")
    B = B.merge(A[["mesh250", "pop"]], on="mesh250", how="left")
    B["N"] = B[[f"res{k}" for k in (64, 67, 70, 73, 76, 79)]].sum(axis=1, min_count=1)
    return A, B

def group_bounds(d, f_group):
    d = d[d["pop"].fillna(0) > 0].copy()
    d["group"] = np.where(d.flag == 2, d.to, d.mesh250)
    recv = d[d.flag != 2].set_index("mesh250")
    LG, UG, EG = f_group(recv)
    G = pd.DataFrame({"L_G": LG, "U_G": UG, "est_G": EG}, index=recv.index)
    G["pop_G"] = d.groupby("group")["pop"].sum(); G["n_cells"] = d.groupby("group").size()
    d = d.join(G, on="group")
    d["capU"] = np.minimum(d["pop"], d.U_G)
    sum_cap = d.groupby("group").capU.transform("sum"); single = d.n_cells == 1
    d["L"] = np.where(single, d.L_G, np.maximum(0, d.L_G - (sum_cap - d.capU)))
    d["U"] = np.where(single, d.U_G, d.capU)
    d["est"] = np.where(single, d.est_G, d.est_G * d["pop"] / d.pop_G)
    d["secret"] = ~single
    return d.set_index("mesh250")[["est", "L", "U", "secret"]]

def f_child(r):
    r = r.assign(N=np.maximum(r.N, np.maximum(r.U6, r.R1)))
    L = np.maximum(0, r.U6 + r.R1 - r.N); U = np.minimum(r.U6, r.R1)
    E = np.where(r.N > 0, r.U6 * r.R1 / r.N.where(r.N > 0, 1), 0.0)
    return L, U, np.clip(E, L, U)

def make_f_adult(share40, share40_pref, muni_of):
    def f_adult(r):
        p65_74 = r.p65 - r.p75; p20_64 = r.p20 - r.p65
        m = pd.Series(r.index.map(lambda k: muni_of.get(k, "")), index=r.index)
        s = m.map(share40)
        s = s.fillna(m.str[:2].map(share40_pref)).fillna(share40_pref.mean())
        return p65_74, p65_74 + p20_64, p65_74 + p20_64 * s
    return f_adult

def f_old(r):
    L = np.maximum(0, r.S - (r.p65 - r.p75)); U = np.minimum(r.S, r.p75)
    E = np.where(r.p65 > 0, r.S * r.p75 / r.p65.where(r.p65 > 0, 1), 0.0)
    return L, U, E

def compute_bounds(cells, raw):
    """cells: DataFrame with mesh250, muni_code (and any other columns to keep). Returns one row per inhabited cell."""
    share40, share40_pref = share_40_64(raw)
    A, B = load_grid(raw)
    muni_of = cells.set_index("mesh250").muni_code
    f_adult = make_f_adult(share40, share40_pref, muni_of)
    out = cells.set_index("mesh250")
    for k, (d, f) in {"child": (B, f_child), "adult": (A, f_adult), "old": (A, f_old)}.items():
        out = out.join(group_bounds(d, f).add_prefix(k + "_"), how="left")
    out = out.join(A.set_index("mesh250")[["pop"]], how="left")
    out = out[out["pop"].fillna(0) > 0].reset_index()
    for k in DOMAINS:
        out[k + "_W"] = out[k + "_U"] - out[k + "_L"]
        assert (out[k + "_L"] <= out[k + "_est"] + 1e-6).all() and (out[k + "_est"] <= out[k + "_U"] + 1e-6).all(), k
    return out, share40, share40_pref
