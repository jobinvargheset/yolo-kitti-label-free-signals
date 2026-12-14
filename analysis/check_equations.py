"""Recomputes results from the printed equations (written out independently here) and compares them with the saved results."""
import json,os,numpy as np,pandas as pd; H=A=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"
L=lambda n:json.load(open(f"{A}/{n}.json")); T,E,S=L("tracking"),L("eigencam"),L("secondary"); ok=[]
def ck(n,a,b,tol=1e-6): d=float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))); ok.append(d<=tol); print("OK " if d<=tol else "BAD",n,f"max difference {d:.1e}")
st=pd.read_pickle(A+"/_ind_status.pkl")["yolov8n"]; g=pd.read_csv(R+"/gt.csv.gz",dtype={"seq":str}); NM=dict(car="Car",pedestrian="Pedestrian",cyclist="Cyclist"); v=g[g.valid&g.type.isin(NM.values())]; ap=pd.read_csv(A+"/ind_ap.csv").set_index(["model","cls"])
for c in NM: # (4),(5)
    x=st[(st.cls==c)&(st.status>=0)].sort_values("conf",ascending=False,kind="stable"); tp=x.status.values.cumsum(); n=(v.type==NM[c]).sum(); P=tp/np.arange(1,len(x)+1); Q=tp/n; k=(x.conf>=.25).sum()
    ck("Eq. 5 AP "+c,sum((Q[i]-(Q[i-1] if i else 0))*w for i,w in enumerate(np.maximum.accumulate(P[::-1])[::-1])),ap.loc[("yolov8n",c),"ap50"],1e-4); ck("Eq. 4 "+c,[P[k-1],Q[k-1]],ap.loc[("yolov8n",c),["precision","recall"]],1e-4)
p=pd.read_csv(A+"/tss_pairs_yolov8n.csv.gz",dtype={"seq":str})
for c in NM: ck("Eq. 6 TSS "+c,p[p.cls==c].iou.sum()/(p.cls==c).sum(),T["tss_yolov8n"][c][0])
h=set(map(tuple,st[(st.status==1)&(st.conf>=.25)][["seq","frame","tid","cls"]].itertuples(index=False))); f=pd.read_csv(A+"/flicker.csv").set_index(["model","cls"]) # (7)
for c in NM:
    o=[]
    for (s,t),z in v[v.type==NM[c]].groupby(["seq","tid"]):
        z=z.sort_values("frame"); y=[(s,fr,t,c) in h for fr in z.frame]; d=[abs(int(a)-int(b)) for a,b,fa,fb in zip(y[1:],y,z.frame[1:],z.frame) if fb+1==fa]; o+= [np.mean(d)] if d else []
    ck("Eq. 7 flicker "+c,np.mean(o),f.loc[("yolov8n",c),"flicker"],1e-4)
t=pd.read_csv(A+"/tta_status_fixed.csv.gz"); a,b=t[t.status==0].unc.values,t[t.status==1].unc.values; ck("Eq. 9 AUROC",sum((x>b).sum()+.5*(x==b).sum() for x in a)/len(a)/len(b),.717,5e-4)
F=pd.read_csv(H+"/../eigencam_fix/results/results/faithfulness_fix.csv"); C=lambda q:np.array([json.loads(x) for x in F[q]]); ar=lambda y:((y[:,:-1]+y[:,1:])/2).sum(1)/20
ck("Eq. 13 insertion",ar(C("curve_ins")),F.ins_auc,1e-3); ck("Eq. 13 deletion",ar(C("curve_del")),F.del_auc,1e-3)
X=np.c_[np.ones(len(p)),p.cls=="pedestrian",p.cls=="cyclist",np.log(p.h)].astype(float); y=p.iou.values; W=np.linalg.inv(X.T@X); be=W@X.T@y; r=y-X@be; G=p.seq.unique(); M=sum(np.outer(s,s) for s in (X[p.seq==q].T@r[p.seq==q] for q in G)); V=len(G)/(len(G)-1)*(len(y)-1)/(len(y)-4)*W@M@W; se=np.sqrt(np.diag(V)) # (14),(15)
for j,c in ((1,"pedestrian"),(2,"cyclist")): w=T["ols_yolov8n"][c]["adj"]; ck("Eqs. 14, 15 "+c,[be[j],be[j]-1.959964*se[j],be[j]+1.959964*se[j]],w[:3],1e-6)
q=sorted((x[0],k) for k,x in E["holm"].items()); z=0 # (17)
for j,(x,k) in enumerate(q,1): z=max(z,(10-j)*x); ck("Eq. 17 Holm "+k,min(1,z),E["holm"][k][1],1e-12)
# (10),(11): the repository's Eigen-CAM arithmetic against the printed form, on random activations
for s in range(20):
    M=np.random.default_rng(s).gamma(1.,1.,(140,256)); m=M-M.mean(0); w=np.linalg.svd(m,full_matrices=False)[2][0]; pr=m@w; pr=-pr if np.corrcoef(pr,M.sum(1))[0,1]<0 else pr; code=np.maximum(pr,0)/np.maximum(pr,0).max()
    ev=np.linalg.eigh(m.T@m)[1][:,-1]; u=m@ev; ka=np.sign(np.corrcoef(u,M@np.ones(256))[0,1]); eq=np.maximum(ka*u,0)/(ka*u).max(); s0=float(abs(code-eq).max()); ok.append(s0<1e-8)
print("Eqs. 10, 11 on random activations, last difference",s0); print(sum(ok),"of",len(ok),"checks passed")
