"""Liquidity sweep reversal: event study, nine-setting grid and luck check on dev data (plan section 7b).
Run from the repo root: python scripts/liquidity_sweep_dev.py"""
import sys,json; sys.path.insert(0,"src")
import numpy as np, pandas as pd
from backtest import BacktestConfig
from backtest.data import load_hourly
from backtest.engine import run_backtest
from backtest.indicators import atr
from backtest.metrics import compute_metrics, daily_returns
A,B="2020-06-01","2024-12-24"
def cfg(N,V,a=A,b=B):
    vol=f" and volume >= {V} * prev(sma(volume, 24), 1)" if V else ""
    lo,hi=f"prev(lowest(low, {N}), 4)",f"prev(highest(high, {N}), 4)"
    return BacktestConfig.model_validate({"meta":{"name":f"sweep_{N}_{V}"},"market":{"timeframe":"1h"},
     "rules":{"long_entry":f"low < {lo} - 0.1 * prev(atr(14), 1) and prev(lowest(low, 3), 1) >= {lo} and close > {lo}{vol}",
              "short_entry":f"high > {hi} + 0.1 * prev(atr(14), 1) and prev(highest(high, 3), 1) <= {hi} and close < {hi}{vol}"},
     "exits":{"take_profit":0.04,"stop_loss":0.02,"max_hold_hours":24},"backtest":{"start":a,"end":b}})
if __name__=="__main__":
    h=load_hourly().loc[:B+" 23:00"]; a14=atr(h,14).shift(1); rng=np.random.default_rng(42)
    def events(N,V):
        out=[]
        relv=h.volume/h.volume.rolling(24).mean().shift(1)
        for s in (1,-1):
            lo=h.low if s==1 else -h.high; cl=s*h.close
            L=lo.rolling(N).min().shift(4); fresh=lo.rolling(3).min().shift(1)>=L
            move=(cl.shift(4)-lo)/a14; rej=(cl-lo)/a14
            d=pd.DataFrame({"side":s,"move":move,"rej":rej,"ok":relv>=V if V else True},index=h.index)
            d["sweep"]=fresh&(lo<L-0.1*a14)&(cl>L)&d.ok; d["control"]=(lo>=L)&fresh&d.ok
            for H in (4,12,24):
                nx=h.open.shift(-1); d[f"r{H}"]=s*(h.open.shift(-1-H)/nx-1)*1e4
            out.append(d)
        d=pd.concat(out).loc[lambda x:(x.index>=pd.Timestamp(A,tz="UTC"))].dropna(); d["week"]=d.index.tz_localize(None).to_period("W").astype(str); return d
    def compare(d,H):
        S=d[d.sweep]; e1=np.unique(S.move.quantile([.2,.4,.6,.8])); e2=np.unique(S.rej.quantile([.2,.4,.6,.8]))
        C=d[d.control]; lohi=(S.move.quantile(.01),S.move.quantile(.99)); C=C[C.move.between(*lohi)&C.rej.between(S.rej.quantile(.01),S.rej.quantile(.99))]
        cell=lambda x:np.digitize(x.move,e1)*5+np.digitize(x.rej,e2)
        weeks,wi=np.unique(d.week,return_inverse=True); wi=pd.Series(wi,index=range(len(d)))
        wmap={w:i for i,w in enumerate(weeks)}; nW=len(weeks)
        def mats(x):
            c=np.zeros((nW,25)); t=np.zeros((nW,25)); ix=(x.week.map(wmap).to_numpy(),cell(x)); np.add.at(c,ix,1); np.add.at(t,ix,x[f"r{H}"].to_numpy()); return c,t
        sc,st=mats(S); cc,ct=mats(C)
        def stat(w):
            a,b,c,e=(w@m for m in(sc,st,cc,ct)); good=(a>0)&(c>0); p=a*good/ (a*good).sum(); return b.sum()/a.sum(), (p*(np.where(good,b/np.maximum(a,1),0)-np.where(good,e/np.maximum(c,1),0))).sum()
        m=stat(np.ones(nW)); bs=np.array([stat(np.bincount(rng.integers(0,nW,nW),minlength=nW).astype(float)) for _ in range(2000)])
        q=np.quantile(bs,[.025,.975],axis=0); return len(S),len(C),m,q
    print("EVENT STUDY dev, bps in trade direction, before fees")
    for N,V in [(72,1.5),(72,0)]:
        d=events(N,V)
        for H in (4,12,24):
            n,nc,m,q=compare(d,H); print(f"N={N} V={V} {H:2d}h sweeps {n} controls {nc}: mean {m[0]:+.1f} [{q[0,0]:+.1f},{q[1,0]:+.1f}]  minus control {m[1]:+.1f} [{q[0,1]:+.1f},{q[1,1]:+.1f}]")
        S=d[d.sweep]; print("   12h by side:",S.groupby("side").r12.agg(["size","mean"]).round(1).to_dict("index")); print("   12h by year:",S.groupby(S.index.year).r12.agg(["size","mean"]).round(1).to_dict("index"))
    Ns,Vs=[24,72,168],[0,1.5,2.5]; M={}; R={}
    for N in Ns:
        for V in Vs:
            r=run_backtest(cfg(N,V)); M[N,V]=compute_metrics(r); R[N,V]=daily_returns(r.hourly.equity)
    t=pd.DataFrame(M).T[["total_return","gross_total_return","sharpe","gross_sharpe","max_drawdown","trades","win_rate","profit_factor","expectancy","fees_paid"]].astype(float); t.index.names=["N","V"]
    sh=t.sharpe; plateau={}
    for i,N in enumerate(Ns):
        for j,V in enumerate(Vs):
            nb=[(i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1)]; plateau[N,V]=np.mean([sh[Ns[x],Vs[y]] for x,y in nb if 0<=x<3 and 0<=y<3])
    t["plateau"]=pd.Series(plateau); print("\nGRID dev"); print(t.round(3).to_string())
    ok=t[t.trades>=50]; best=ok.plateau.idxmax(); print("CHOSEN",best)
    X=pd.DataFrame(R).to_numpy(); X0=X-X.mean(0); n=len(X); k=int(np.ceil(n/10)); obs=(X.mean(0)/X.std(0,ddof=1)).max()*365**.5
    bm=[]
    for _ in range(2000):
        ix=((rng.integers(0,n,k)[:,None]+np.arange(10)).ravel()[:n])%n; y=X0[ix]; bm.append((y.mean(0)/y.std(0,ddof=1)).max()*365**.5)
    print("best-of-nine Sharpe %.3f, bootstrap p = %.3f"%(obs,np.mean(np.array(bm)>=obs)))
