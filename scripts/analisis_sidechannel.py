#!/usr/bin/env python3
"""Analisis kanal samping waktu: apakah jenis beban tenant dapat dikenali dari waktu kuantum pengamat?
Fitur per jendela (default 50 ms) dan per pengamat: mean, std, CV, p50, p99, p99.9, lag-1 autokorelasi.
Klasifikasi: random forest, validasi silang leave-one-repetition-out (jendela dari rep yang sama tidak pernah
muncul di train dan test sekaligus). Pembanding: tebakan acak (1/kelas) dan permutasi label.
Pakai: python3 analisis_sidechannel.py <dir_csv> <out_prefix> [window_s]"""
import sys, glob, re, os, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
d, out = sys.argv[1], sys.argv[2]; W = float(sys.argv[3]) if len(sys.argv)>3 else 0.05
rows=[]
pat=re.compile(r'_(idle|compute|memory|comm|mixed)_rep(\d+)_obs(\d+)\.csv$')
for fn in sorted(glob.glob(os.path.join(d,'*.csv'))):
    m=pat.search(fn)
    if not m: continue
    cls,rep,obs=m.group(1),int(m.group(2)),int(m.group(3))
    df=pd.read_csv(fn); t=df.t_start_s.values; x=df.dur_us.values
    idx=(t//W).astype(int)
    for w in np.unique(idx):
        v=x[idx==w]
        if len(v)<50: continue
        ac=np.corrcoef(v[:-1],v[1:])[0,1] if v.std()>0 else 0.0
        rows.append(dict(cls=cls,rep=rep,obs=obs,win=w,mean=v.mean(),std=v.std(),cv=v.std()/v.mean(),
                         p50=np.percentile(v,50),p99=np.percentile(v,99),p999=np.percentile(v,99.9),ac1=ac))
F=pd.DataFrame(rows)
# gabungkan pengamat pada jendela yang sama (lintas-rank): rata-rata + selisih antar-rank
g=F.groupby(['cls','rep','win'])
feat=['mean','std','cv','p50','p99','p999','ac1']
A=g[feat].mean().add_suffix('_avg')
B=g['mean'].std().rename('rank_spread').fillna(0)
D=pd.concat([A,B],axis=1).reset_index()
X=D.drop(columns=['cls','rep','win']).values; y=D.cls.values; reps=D.rep.values
classes=sorted(set(y)); pred=np.empty_like(y)
for r in np.unique(reps):
    tr,te=reps!=r,reps==r
    clf=RandomForestClassifier(n_estimators=200,random_state=0,n_jobs=-1).fit(X[tr],y[tr]); pred[te]=clf.predict(X[te])
acc=(pred==y).mean()
rng=np.random.default_rng(0); perm=[]
for _ in range(20):
    yp=rng.permutation(y); pp=np.empty_like(y)
    for r in np.unique(reps):
        tr,te=reps!=r,reps==r
        pp[te]=RandomForestClassifier(n_estimators=50,random_state=0,n_jobs=-1).fit(X[tr],yp[tr]).predict(X[te])
    perm.append((pp==yp).mean())
cm=pd.DataFrame(confusion_matrix(y,pred,labels=classes),index=classes,columns=classes)
res=dict(window_s=W,n_windows=int(len(D)),classes=classes,accuracy_loro=float(acc),chance=1/len(classes),
         permutation_mean=float(np.mean(perm)),permutation_max=float(np.max(perm)))
json.dump(res,open(out+'_ringkasan.json','w'),indent=1); cm.to_csv(out+'_confusion.csv')
D.groupby('cls')[[c+'_avg' for c in feat]+['rank_spread']].mean().to_csv(out+'_fitur_per_kelas.csv')
print(json.dumps(res,indent=1)); print(cm)
