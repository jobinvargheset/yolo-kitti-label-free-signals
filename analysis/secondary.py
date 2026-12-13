"""Secondary and post hoc results that do not use the tracker. Needs _ind_status.pkl and tta_status_fixed.csv.gz."""
import os,json,numpy as np,pandas as pd; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; ST=pd.read_pickle(H+"/_ind_status.pkl"); J={}; rs=np.random.RandomState(7)
g=pd.read_csv(R+"/gt.csv.gz",dtype={"seq":str}); g["cls"]=g.type.map(dict(Car="car",Pedestrian="pedestrian",Cyclist="cyclist")); g=g[g.cls.notna()&g.valid].copy()
g["band"]=pd.cut(g.h,[25,50,100,1e4],right=False,labels=["25-50","50-100",">=100"])
print("GT by class: boxes, tracks, sequences, median height"); print(g.groupby("cls").agg(n=("h","size"),seqs=("seq","nunique"),h=("h","median")).assign(tracks=g.drop_duplicates(["seq","tid"]).groupby("cls").size()))
for m,st in ST.items():
    d=st[(st.status==1)&(st.conf>=.25)][["seq","frame","tid","cls"]].assign(hit=1); g=g.drop(columns=[c for c in("hit",) if c in g]); g=g.merge(d,how="left",on=["seq","frame","tid","cls"]); g["hit"]=g.hit.fillna(0); t=g.groupby(["cls","band"],observed=True).hit.agg(["mean","size"]); J["size_"+m]={f"{a}|{b}":[float(v["mean"]),int(v["size"])] for (a,b),v in t.iterrows()}
    if m=="yolov8n": print(t.round(3)); g8=g.copy()
# size-adjusted recall gap: logistic with cluster SE
import statsmodels.formula.api as smf
f=smf.logit("hit~C(cls,Treatment('car'))+np.log(h)+C(occ)",g8).fit(disp=0,cov_type="cluster",cov_kwds=dict(groups=pd.factorize(g8.seq)[0])); print("recall logit adj. height+occlusion"); print(pd.concat([np.exp(f.params),np.exp(f.conf_int()),f.pvalues],axis=1).round(4))
J["logit"]={k:[float(np.exp(f.params[k])),*map(float,np.exp(f.conf_int().loc[k])),float(f.pvalues[k])] for k in f.params.index}
# threshold sweep
rows=[]; N=g.groupby("cls").size()
for m,st in ST.items():
    for c in N.index:
        x=st[st.cls==c]
        for t in (.05,.1,.15,.25,.35,.5,.7): y=x[x.conf>=t]; tp=(y.status==1).sum(); rows.append((m,c,t,tp/N[c],tp/max((y.status>=0).sum(),1)))
P=pd.DataFrame(rows,columns=["model","cls","thr","recall","precision"]); P.to_csv(H+"/threshold_sweep.csv",index=False); print(P[P.model=="yolov8n"].pivot(index="thr",columns="cls",values=["recall","precision"]).round(3))
# flicker, GT tracks as units; sequence-level summary
fl=pd.read_csv(R+"/gt_flicker.csv",dtype={"seq":str}); print("flicker by model/class (mean over tracks; hit rate)"); q=fl.groupby(["model","cls"])[["flicker","hit_rate"]].mean().round(4); q["n"]=fl.groupby(["model","cls"]).size(); print(q); q.to_csv(H+"/flicker.csv")
# faithfulness, per class, sequence-clustered bootstrap
F=pd.read_csv(R+"/faithfulness.csv",dtype={"seq":str}); w=F.pivot_table(index=["seq","frame","coco","conf0"],columns="saliency",values=["ins_auc","del_auc"]).dropna()
D=pd.DataFrame({k:(w[k].eigencam-w[k].random).values for k in("ins_auc","del_auc")}); D["seq"]=w.index.get_level_values("seq"); D["coco"]=w.index.get_level_values("coco")
for c in ("all","car","person","bicycle"):
    x=D if c=="all" else D[D.coco==c]; S=[v for _,v in x.groupby("seq")]
    for k in("ins_auc","del_auc"):
        b=[pd.concat([S[i] for i in rs.randint(len(S),size=len(S))])[k].mean() for _ in range(2000)]; J[f"faith_{c}_{k}"]=[float(x[k].mean()),*map(float,np.percentile(b,[2.5,97.5])),len(x),len(S),float(stats.wilcoxon(x[k]).pvalue)]; print("faith",c,k,np.round(J[f"faith_{c}_{k}"],4))
e=F[F.saliency=="eigencam"]; e=e.assign(car=e.coco=="car")
for k in("ins_auc","ins_auc_norm"): a,b=e[e.car][k],e[~e.car][k]; print("P8",k,a.median(),b.median(),stats.mannwhitneyu(a,b).pvalue); J["P8_"+k]=[float(a.median()),float(b.median()),float(stats.mannwhitneyu(a,b).pvalue)]
r=F[F.saliency=="random"].assign(car=lambda x:x.coco=="car"); print("random insertion car vs VRU median",r[r.car].ins_auc.median(),r[~r.car].ins_auc.median()); J["P8_random"]=[float(r[r.car].ins_auc.median()),float(r[~r.car].ins_auc.median())]
# cyclist matching alternatives: any person or bicycle box vs Cyclist GT at 0.25
json.dump(J,open(H+"/secondary.json","w"),indent=1)
