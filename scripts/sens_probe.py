import pandas as pd, numpy as np
rng=np.random.default_rng(20261124)
import sys, os
base=sys.argv[1] if len(sys.argv)>1 else '.'
base=base.rstrip('/')+'/'
r=pd.read_excel(base+'data/scaling/JOIV_Supplementary_Data_MPI_Hybrid.xlsx',sheet_name='Raw_runs')
st=pd.read_csv(base+'data/comm_stream/stream.csv')
P=[2,4,6,8,10,12,14,16]
def times(k,s): 
    d=r[(r.kernel==k)&(r['size']==s)]; return {p:d[d.processes==p].total_s.values for p in [1]+P}
MM={n:times('Matrix multiplication',n) for n in (500,1000,1500)}
MC={s:times('Monte Carlo pi',s) for s in (10**7,10**8,4*10**8)}
SB={p:st[st.p==p].GBps.values for p in [1]+P}   # bandwidth; speedup = bw(p)/bw(1)
def spd_t(t,p,idx): return t[1][idx[0]].mean()/t[p][idx[1]].mean()
def point(mmT,probe,p,kind):
    S=mmT[1].mean()/mmT[p].mean()
    Sp=(probe[p].mean()/probe[1].mean()) if kind=='stream' else probe[1].mean()/probe[p].mean()
    return S,Sp
def boot(mmT,probe,p,kind,B=2000):
    out=[]
    for _ in range(B):
        rs=lambda a: rng.choice(a,len(a))
        m1,mp=rs(mmT[1]),rs(mmT[p])
        a1,ap=rs(probe[1]),rs(probe[p])
        S=m1.mean()/mp.mean()
        Sp=(ap.mean()/a1.mean()) if kind=='stream' else a1.mean()/ap.mean()
        out.append((Sp/p,S/Sp))
    o=np.array(out); return np.percentile(o,[2.5,97.5],axis=0)
rows=[]
probes=[('MC 1e7',MC[10**7],'t'),('MC 1e8',MC[10**8],'t'),('MC 4e8',MC[4*10**8],'t'),('STREAM',SB,'stream')]
for n in (500,1000,1500):
    for name,pr,kind in probes:
        for p in P:
            S,Sp=point(MM[n],pr,p,kind); ci=boot(MM[n],pr,p,kind,1000)
            t1=pr[1].mean() if kind=='t' else np.nan
            rows.append(dict(n=n,probe=name,p=p,S=S,S_probe=Sp,E_hw=100*Sp/p,E_hw_lo=100*ci[0,0],E_hw_hi=100*ci[1,0],E_app=100*S/Sp,E_app_lo=100*ci[0,1],E_app_hi=100*ci[1,1],T1_kernel=MM[n][1].mean(),T1_probe=t1))
d=pd.DataFrame(rows); d.to_csv('/tmp/an/probe_sensitivity.csv',index=False)
pd.set_option('display.width',200)
for n in (500,1000,1500):
    print('n=',n,'T1=%.3f'%MM[n][1].mean())
    for p in (4,12):
        x=d[(d.n==n)&(d.p==p)]
        print(' p=',p); print(x[['probe','T1_probe','E_hw','E_hw_lo','E_hw_hi','E_app','E_app_lo','E_app_hi']].round(1).to_string(index=False))
