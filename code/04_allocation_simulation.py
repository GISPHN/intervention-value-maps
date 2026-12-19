"""Study 3: allocating public health nurse (PHN) contact time in synthetic Nara-like prefectures.

Uses the synthetic prefectures of Study 1 (same generator) with residents aged >= 65 as the target population.
Assumptions (set by the authors; not data):
  - one-year risk of an adverse outcome in cell i = 0.20 x true relative risk
  - existing support (coverage) follows PHNs' perceived need:
      perceived = sqrt(1 - v) * z(true log RR) + sqrt(v) * m,
    where m is a smooth field (sigma = 8 cells, ~2 km) independent of true risk and v is the misperception share
    (variable name `voice`, 0 to 1). Coverage = logistic(perceived - distance term + noise), mean 35%.
  - a contact with an unsupported resident reduces risk by TAU = 25%; no added effect if already supported
  - cost per contact = 1.5 h + round trip from the municipal health centre (straight line x 1.4, 25 km/h, 4 per trip)
  - at most half of the older residents of a cell can be contacted; 1 nurse-year = 1,600 h
  - proposed rule: 5% of time observes coverage (10 residents per sampled cell, 3 h + travel), a ridge regression
    re-estimates coverage, and the rest is allocated by intervention value; observation yields no health gain.
Policies: perceived_need, estimated_risk (Poisson regression on municipal totals of 10 prefectures), uniform,
          value_no_observation, value_with_observation (proposed), value_true_upper_bound.
Outputs: data/derived/allocation_results.csv, data/derived/allocation_summary_ratio_20fte.csv
"""
import os, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 120; CELL_KM = 0.25; RATES = np.array([0.02, 0.04, 0.20])
TAU = 0.25; VISIT_H = 1.5; PER_TRIP = 4; SPEED = 25.0; DETOUR = 1.4; CAP = 0.5
FTE_H = 1600.0
OBS_SHARE = 0.05; OBS_H = 3.0
def z(a): return (a - a.mean()) / a.std()
sig = lambda t: 1 / (1 + np.exp(-t))

def make_world(seed, unobs_share, n_muni=39, total_sd=0.35):
    """Same synthetic prefecture as Study 1, plus distances and municipal health centres."""
    rng = np.random.default_rng(seed)
    field = lambda s: z(gaussian_filter(rng.standard_normal((N, N)), s, mode="reflect"))
    yy, xx = np.mgrid[0:N, 0:N] / N
    urb = np.zeros((N, N))
    for _ in range(6):
        cy, cx = rng.uniform(0.05, 0.45), rng.uniform(0.05, 0.6); s = rng.uniform(0.03, 0.08)
        urb += rng.uniform(0.5, 1.0) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
    logd = 3.0 * urb + 0.9 * field(3) - 2.5 * yy
    inhab = logd > np.quantile(logd, 0.55)
    dens = np.exp(logd); dens[~inhab] = 0
    pop = np.maximum(np.round(dens / dens.sum() * 1.32e6), 0); inhab &= pop >= 5
    idx = np.flatnonzero(inhab); n = idx.size; r, c = np.unravel_index(idx, (N, N))
    P = pop.ravel()[idx]; urb_z = z(np.log(P))
    eld = np.clip(sig(-0.9 - 0.6 * urb_z + 0.4 * field(4).ravel()[idx] + 0.15 * rng.standard_normal(n)), 0.08, 0.65)
    chi = np.clip(0.12 + 0.02 * rng.standard_normal(n), 0.05, 0.2)
    bands = np.c_[chi, 1 - chi - eld, eld] * P[:, None]
    sing_grid = np.zeros((N, N)); sing_grid.ravel()[idx] = sig(-1.2 + 0.6 * urb_z + 0.6 * rng.standard_normal(n))
    sing = sing_grid.ravel()[idx]
    w = gaussian_filter(inhab.astype(float), 3); sing_nb = (gaussian_filter(sing_grid, 3) / np.maximum(w, 1e-6)).ravel()[idx]
    dep = field(4).ravel()[idx]
    nclin = int(P.sum() / 1500); cl = rng.choice(n, nclin, replace=True, p=P / P.sum())
    dist, _ = cKDTree(np.c_[r, c][np.unique(cl)]).query(np.c_[r, c]); dist_km = dist * CELL_KM
    X = np.c_[eld, sing, np.log(P / (CELL_KM ** 2)), np.log1p(dist_km), dep]; X = (X - X.mean(0)) / X.std(0)
    f = z(0.30 * z(sing) + 0.25 * z(np.log1p(dist_km)) + 0.15 * dep * (1 + np.tanh(z(eld))) + 0.30 * z(sing_nb))
    u = field(5).ravel()[idx]
    logrr = total_sd * (np.sqrt(1 - unobs_share) * f + np.sqrt(unobs_share) * u) + 0.05 * rng.standard_normal(n)
    E = bands @ RATES; logrr -= np.log(np.sum(E * np.exp(logrr)) / E.sum())
    y = rng.poisson(E * np.exp(logrr))
    seeds = rng.choice(n, n_muni, replace=False, p=np.sqrt(P) / np.sqrt(P).sum())
    _, muni = cKDTree(np.c_[r, c][seeds]).query(np.c_[r, c])
    base = np.array([np.flatnonzero(muni == m)[np.argmax(P[muni == m])] for m in range(n_muni)])
    d_base_km = np.hypot(r - r[base][muni], c - c[base][muni]) * CELL_KM
    return dict(n=n, r=r, c=c, P=P, eld_n=eld * P, X=X, E=E, logrr=logrr, y=y, muni=muni,
                dep=dep, dist_km=dist_km, d_base_km=d_base_km, rng=rng)

def fit_glm(worlds):
    """Poisson regression fitted to municipal totals only (same likelihood as Study 1)."""
    X = np.vstack([np.c_[np.ones(w["n"]), w["X"]] for w in worlds]); E = np.concatenate([w["E"] for w in worlds])
    m = np.concatenate([w["muni"] + 100 * k for k, w in enumerate(worlds)])
    _, m = np.unique(m, return_inverse=True); ym = np.bincount(m, np.concatenate([w["y"] for w in worlds]))
    def nll(b):
        lam_i = E * np.exp(X @ b); lam = np.bincount(m, lam_i)
        g = X.T @ (lam_i * (1 - (ym / lam)[m]))
        return (lam - ym * np.log(lam)).sum() / ym.sum(), g / ym.sum()
    return minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x

def allocate(score, cost, cap_n, budget_grid):
    """Fill cells in descending order of score up to the contact cap.
    Returns contacts per cell for each budget (matrix)."""
    order = np.argsort(-score)
    hours = (cap_n * cost)[order]; cum = np.cumsum(hours)
    out = np.zeros((len(budget_grid), len(score)))
    for k, B in enumerate(budget_grid):
        j = np.searchsorted(cum, B)
        full = order[:j]; out[k, full] = cap_n[full]
        if j < len(order):
            rest = B - (cum[j - 1] if j > 0 else 0.0)
            out[k, order[j]] = rest / cost[order[j]]
    return out

def run(seed, unobs, voice=0.5, use_cost=True, budget_fte=None, beta=1.0):
    w = make_world(seed, unobs)
    others = [make_world(seed + k, unobs) for k in range(1, 10)]
    b = fit_glm([w] + others)
    est = np.c_[np.ones(w["n"]), w["X"]] @ b
    est += np.log(np.bincount(w["muni"], w["y"]) / np.bincount(w["muni"], w["E"] * np.exp(est)))[w["muni"]]
    rng = np.random.default_rng(seed + 777)
    risk = 0.20 * np.exp(w["logrr"]); risk_hat = 0.20 * np.exp(est)
    vg = gaussian_filter(rng.standard_normal((N, N)), 8, mode="reflect"); vf = z(vg[w["r"], w["c"]])
    perceived = np.sqrt(1 - voice) * z(w["logrr"] + 0.05 * rng.standard_normal(w["n"])) + np.sqrt(voice) * vf
    lin = beta * z(perceived) - 0.5 * z(np.log1p(w["d_base_km"])) + 0.5 * rng.standard_normal(w["n"])
    a = minimize(lambda a: (np.average(sig(a[0] + lin), weights=w["eld_n"]) - 0.35) ** 2, [0.0], method="Nelder-Mead").x[0]
    cov = sig(a + lin)
    cov_m = (np.bincount(w["muni"], w["eld_n"] * cov) / np.bincount(w["muni"], w["eld_n"]))[w["muni"]]
    travel_h = 2 * DETOUR * w["d_base_km"] / SPEED / PER_TRIP
    cost = VISIT_H + (travel_h if use_cost else np.zeros(w["n"]))
    cap = CAP * w["eld_n"]
    gain_per = risk * (1 - cov) * TAU
    if budget_fte is None: budget_fte = np.linspace(0, 60, 61)
    B = budget_fte * FTE_H
    pols = {
        "perceived_need": perceived,
        "estimated_risk": risk_hat,
        "value_no_observation": risk_hat * (1 - cov_m) * TAU / cost,
        "value_true_upper_bound": gain_per / cost,
        "uniform": None,
    }
    perm = rng.choice(w["n"], w["n"], replace=False, p=w["eld_n"] / w["eld_n"].sum())
    obs_k = rng.binomial(10, cov)
    F = np.c_[np.ones(w["n"]), w["X"], est, z(np.log1p(w["d_base_km"])), z(np.log(cov_m / (1 - cov_m)))]
    obs_cost = OBS_H + 2 * DETOUR * w["d_base_km"] / SPEED
    def value_with_obs(Bk):
        if Bk <= 0: return risk_hat * (1 - cov_m) * TAU / cost, 0.0
        oc = np.cumsum(obs_cost[perm]); K = max(int(np.searchsorted(oc, OBS_SHARE * Bk)), 0)
        if K < F.shape[1] + 2: return risk_hat * (1 - cov_m) * TAU / cost, (oc[K - 1] if K > 0 else 0.0)
        S = perm[:K]; t = np.log((obs_k[S] + 0.5) / (10 - obs_k[S] + 0.5))
        lam = 1.0 * np.eye(F.shape[1]); lam[0, 0] = 0
        g_ = np.linalg.solve(F[S].T @ F[S] + lam, F[S].T @ t)
        ch = sig(F @ g_); ch[S] = (obs_k[S] + 0.5) / 11.0
        return risk_hat * (1 - ch) * TAU / cost, oc[K - 1]
    rows = []
    q_dep = w["dep"] >= np.quantile(w["dep"], 0.8)
    q_far = w["d_base_km"] >= np.quantile(w["d_base_km"], 0.8)
    for name, s in pols.items():
        if s is None:
            hrs_per_unit = (w["eld_n"] * cost).sum()
            alloc = np.outer(B / hrs_per_unit, w["eld_n"]); alloc = np.minimum(alloc, cap)
        else:
            alloc = allocate(s, cost, cap, B)
        g = alloc @ gain_per; met = alloc.sum(1)
        for k in range(len(B)):
            rows.append(dict(seed=seed, unobs=unobs, voice=voice, use_cost=use_cost, policy=name,
                             fte=budget_fte[k], gain=g[k], contacts=met[k],
                             contacts_unsupported=alloc[k] @ (1 - cov),
                             gain_dep=(alloc[k] * gain_per)[q_dep].sum(), gain_far=(alloc[k] * gain_per)[q_far].sum()))
    name = "value_with_observation"
    for k, Bk in enumerate(B):
        s, used = value_with_obs(Bk)
        a_ = allocate(s, cost, cap, [max(Bk - used, 0.0)])[0]
        rows.append(dict(seed=seed, unobs=unobs, voice=voice, use_cost=use_cost, policy=name,
                         fte=budget_fte[k], gain=a_ @ gain_per, contacts=a_.sum(),
                         contacts_unsupported=a_ @ (1 - cov),
                         gain_dep=(a_ * gain_per)[q_dep].sum(), gain_far=(a_ * gain_per)[q_far].sum()))
    return rows

if __name__ == "__main__":
    rows = []
    for seed in (0, 1000, 2000, 3000, 4000):
        for unobs in (0.2, 0.5):
            for voice in (0.0, 0.25, 0.5, 0.75, 1.0):
                rows += run(seed, unobs, voice, True, budget_fte=np.array([0, 5, 10, 20, 40]))
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "data", "derived", "allocation_results.csv"), index=False)
    s = df[df.fte == 20]
    piv = s.pivot_table(index=["unobs", "voice", "seed"], columns="policy", values="gain")
    ref = piv["uniform"]
    rel = piv.div(ref, axis=0)
    summ = rel.groupby(level=["unobs", "voice"]).agg(["mean", "min", "max"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(os.path.join(ROOT, "data", "derived", "allocation_summary_ratio_20fte.csv"))
    pd.set_option("display.width", 250)
    print("ratio to uniform allocation (20 nurse-years)")
    print(rel.groupby(level=["unobs", "voice"]).mean().round(3).to_string())
    print(piv.groupby(level=["unobs", "voice"]).mean().round(0).to_string())
