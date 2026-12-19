"""Study 1: recovering 250 m relative risk from municipal totals in synthetic Nara-like prefectures.

Compares Poisson regression, an MLP, an MLP with spatial-lag features and a GraphSAGE GNN, all trained on the
Poisson likelihood of municipal totals, under three training settings, plus a ceiling model trained on cell counts.
All parameters of the synthetic prefectures were set by the authors (not estimates for Nara Prefecture).
Outputs: data/derived/synthetic_disaggregation_rows.csv (one row per replicate x condition x method),
         data/derived/synthetic_disaggregation_summary.csv
Requires: numpy, scipy, pandas, torch (CPU). Runtime: tens of minutes on 2 CPU threads.
"""
import numpy as np, torch, time, os, json, pandas as pd
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
torch.set_num_threads(2)
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER=os.path.join(ROOT,"data","derived"); os.makedirs(DER,exist_ok=True)

N=120; CELL_KM=0.25; RATES=np.array([0.02,0.04,0.20])
def z(a): return (a-a.mean())/a.std()
sig=lambda t: 1/(1+np.exp(-t))
def make_world(seed, unobs_share, n_muni=39, total_sd=0.35):
    rng=np.random.default_rng(seed)
    field=lambda s: z(gaussian_filter(rng.standard_normal((N,N)), s, mode="reflect"))
    yy,xx=np.mgrid[0:N,0:N]/N
    urb=np.zeros((N,N))
    for _ in range(6):
        cy,cx=rng.uniform(0.05,0.45),rng.uniform(0.05,0.6); s=rng.uniform(0.03,0.08)
        urb+=rng.uniform(0.5,1.0)*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*s*s))
    logd=3.0*urb+0.9*field(3)-2.5*yy
    inhab=logd>np.quantile(logd,0.55)
    dens=np.exp(logd); dens[~inhab]=0
    pop=np.maximum(np.round(dens/dens.sum()*1.32e6),0); inhab&=pop>=5
    idx=np.flatnonzero(inhab); n=idx.size; r,c=np.unravel_index(idx,(N,N))
    P=pop.ravel()[idx]; urb_z=z(np.log(P))
    eld=np.clip(sig(-0.9-0.6*urb_z+0.4*field(4).ravel()[idx]+0.15*rng.standard_normal(n)),0.08,0.65)
    chi=np.clip(0.12+0.02*rng.standard_normal(n),0.05,0.2)
    bands=np.c_[chi,1-chi-eld,eld]*P[:,None]
    sing_grid=np.zeros((N,N)); sing_grid.ravel()[idx]=sig(-1.2+0.6*urb_z+0.6*rng.standard_normal(n))
    sing=sing_grid.ravel()[idx]
    w=gaussian_filter(inhab.astype(float),3); sing_nb=(gaussian_filter(sing_grid,3)/np.maximum(w,1e-6)).ravel()[idx]
    dep=field(4).ravel()[idx]
    nclin=int(P.sum()/1500); cl=rng.choice(n,nclin,replace=True,p=P/P.sum())
    dist,_=cKDTree(np.c_[r,c][np.unique(cl)]).query(np.c_[r,c]); dist_km=dist*CELL_KM
    X=np.c_[eld,sing,np.log(P/(CELL_KM**2)),np.log1p(dist_km),dep]; X=(X-X.mean(0))/X.std(0)
    f=z(0.30*z(sing)+0.25*z(np.log1p(dist_km))+0.15*dep*(1+np.tanh(z(eld)))+0.30*z(sing_nb))
    u=field(5).ravel()[idx]
    logrr=total_sd*(np.sqrt(1-unobs_share)*f+np.sqrt(unobs_share)*u)+0.05*rng.standard_normal(n)
    E=bands@RATES; logrr-=np.log(np.sum(E*np.exp(logrr))/E.sum())
    y=rng.poisson(E*np.exp(logrr))
    seeds=rng.choice(n,n_muni,replace=False,p=np.sqrt(P)/np.sqrt(P).sum())
    _,muni=cKDTree(np.c_[r,c][seeds]).query(np.c_[r,c])
    lut=-np.ones(N*N,int); lut[idx]=np.arange(n); src=[];dst=[]
    for dr in (-1,0,1):
        for dc in (-1,0,1):
            if dr==dc==0: continue
            rr,cc=r+dr,c+dc; ok=(rr>=0)&(rr<N)&(cc>=0)&(cc<N)
            j=lut[np.where(ok,rr*N+cc,0)]; ok&=j>=0
            src.append(np.arange(n)[ok]); dst.append(j[ok])
    return dict(n=n,r=r,c=c,P=P,X=X.astype(np.float32),E=E,logrr=logrr,y=y,muni=muni,
                edges=np.vstack([np.concatenate(src),np.concatenate(dst)]))

def stack(worlds):
    off=0; moff=0; X=[];E=[];y=[];m=[];ed=[]
    for w in worlds:
        X.append(w["X"]);E.append(w["E"]);y.append(w["y"]);m.append(w["muni"]+moff);ed.append(w["edges"]+off)
        off+=w["n"]; moff+=w["muni"].max()+1
    ed=np.hstack(ed); n=off
    deg=np.bincount(ed[0],minlength=n).astype(np.float32)
    A=torch.sparse_coo_tensor(torch.tensor(ed),torch.tensor(1/np.maximum(deg[ed[0]],1),dtype=torch.float32),(n,n)).coalesce()
    X=torch.tensor(np.vstack(X)); L=[X]; H=X
    for _ in range(3): H=torch.sparse.mm(A,H); L.append(H)   # spatial lags: ~250/500/750 m neighbourhood means
    return dict(X=X,XL=torch.cat(L,1),A=A,logE=torch.tensor(np.log(np.concatenate(E)),dtype=torch.float32),
                y=torch.tensor(np.concatenate(y),dtype=torch.float32),muni=torch.tensor(np.concatenate(m)),M=moff)

class MLP(nn.Module):
    def __init__(s,d,h=32,lag=False):
        super().__init__(); s.lag=lag
        s.net=nn.Sequential(nn.Linear(d*(4 if lag else 1),h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,D): return s.net(D["XL"] if s.lag else D["X"]).squeeze(1)
class GLM(nn.Module):
    def __init__(s,d): super().__init__(); s.lin=nn.Linear(d,1)
    def forward(s,D): return s.lin(D["X"]).squeeze(1)
class SAGE(nn.Module):
    def __init__(s,d,h=32,L=3):
        super().__init__()
        s.self_=nn.ModuleList([nn.Linear(d if i==0 else h,h) for i in range(L)])
        s.nb=nn.ModuleList([nn.Linear(d if i==0 else h,h,bias=False) for i in range(L)])
        s.out=nn.Linear(h,1)
    def forward(s,D):
        H=D["X"]
        for a,b in zip(s.self_,s.nb): H=torch.relu(a(H)+b(torch.sparse.mm(D["A"],H)))
        return s.out(H).squeeze(1)
BUILD={"poisson":lambda d:GLM(d),"mlp":lambda d:MLP(d),"mlp_lag":lambda d:MLP(d,lag=True),"gnn":lambda d:SAGE(d),"gnn_oracle":lambda d:SAGE(d)}

def train(kind,D,seed=0,epochs=500,lr=0.01,wd=1e-3):
    torch.manual_seed(seed); mdl=BUILD[kind](D["X"].shape[1])
    opt=torch.optim.Adam(mdl.parameters(),lr=lr,weight_decay=wd)
    ym=torch.zeros(D["M"]).index_add_(0,D["muni"],D["y"])
    for ep in range(epochs):
        opt.zero_grad(); eta=mdl(D)+D["logE"]
        if kind=="gnn_oracle":
            loss=(torch.exp(eta)-D["y"]*eta).sum()/D["y"].sum()
        else:
            lam=torch.zeros(D["M"]).index_add_(0,D["muni"],torch.exp(eta))
            loss=(lam-ym*torch.log(lam)).sum()/ym.sum()
        loss.backward(); opt.step()
    return mdl

def evaluate(est,w):
    E=w["E"]; m=w["muni"]; y=w["y"]
    raked=est+np.log(np.bincount(m,y)/np.bincount(m,E*np.exp(est)))[m]   # totals match official municipal counts
    t=w["logrr"]
    def dev(v):
        mu=np.bincount(m,E*v)/np.bincount(m,E); return v-mu[m]
    dr=dev(raked)
    within=0.0 if np.abs(dr).max()<1e-9 else spearmanr(dr,dev(t))[0]
    k=int(0.1*len(t)); top=len(set(np.argsort(-t)[:k])&set(np.argsort(-raked)[:k]))/k
    return dict(rho_all=spearmanr(raked,t)[0],rho_within=within,top10_recall=top),raked

rows=[]; maps={}; t00=time.time()
for rep in range(3):
    for share in (0.2,0.5):
        test=make_world(1000*rep,share)
        others=[make_world(1000*rep+k,share) for k in range(1,10)]
        Dt=stack([test]); settings={"target_only":Dt,"ten_prefectures":stack([test]+others),"nine_others":stack(others)}
        smr=np.log(np.bincount(test["muni"],test["y"])/np.bincount(test["muni"],test["E"]))[test["muni"]]
        res,_=evaluate(smr,test); rows.append(dict(rep=rep,unobs=share,setting="none",method="municipal_smr",**res))
        if rep==0: maps[share]={"true":test["logrr"],"SMR":smr,"r":test["r"],"c":test["c"],"muni":test["muni"]}
        for sname,D in settings.items():
            for kind in ["poisson","mlp","mlp_lag","gnn"]:
                t0=time.time(); mdl=train(kind,D)
                with torch.no_grad(): est=mdl(Dt).numpy()
                res,raked=evaluate(est,test)
                rows.append(dict(rep=rep,unobs=share,setting=sname,method=kind,sec=round(time.time()-t0,1),**res))
                if rep==0 and kind=="gnn": maps[share][sname]=raked
        mdl=train("gnn_oracle",Dt)
        with torch.no_grad(): res,_=evaluate(mdl(Dt).numpy(),test)
        rows.append(dict(rep=rep,unobs=share,setting="cell_level_oracle",method="gnn_oracle",**res))
        pd.DataFrame(rows).to_csv(os.path.join(DER,"synthetic_disaggregation_rows.csv"),index=False)
        print(f"rep{rep} share{share} done, {time.time()-t00:.0f}s", flush=True)
df=pd.DataFrame(rows); df.to_csv(os.path.join(DER,"synthetic_disaggregation_rows.csv"),index=False)
print(df.groupby(["unobs","setting","method"])[["rho_all","rho_within","top10_recall"]].mean().round(3).to_string())

g=df.groupby(["unobs","setting","method"])[["rho_all","rho_within","top10_recall"]].agg(["mean","std"]).round(3)
g.columns=[f"{a}_{b}" for a,b in g.columns]; g.reset_index().to_csv(os.path.join(DER,"synthetic_disaggregation_summary.csv"),index=False)
