"""P3, P4a, P4b from the repeated tracking stage, then Holm over all nine tests. Written before the repeat finished.
Usage: python tracking.py <folder with tracks_*.csv.gz>. P3/P4 follow DESIGN.md exactly; items marked 'post hoc' are extra."""
import sys,os,json,numpy as np,pandas as pd,statsmodels.formula.api as smf; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; T=sys.argv[1]; ST=pd.read_pickle(H+"/_ind_status.pkl"); B=["x1","y1","x2","y2"]; J={}
g=pd.read_csv(R+"/gt.csv.gz",dtype={"seq":str}); g["cls"]=g.type.map(dict(Car="car",Pedestrian="pedestrian",Cyclist="cyclist")); g=g[g.cls.notna()&g.valid]
NG=g.groupby(["seq","cls"]).size()
def pairs(t,cls):
    t=t.sort_values(["seq","tid","frame"]); n=t.shift(-1); ok=((n.seq==t.seq)&(n.tid==t.tid)&(n.frame-t.frame==1)).values; a,b=t[B].values[ok],n[B].values[ok].astype(float)
    i=np.clip(np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2]),0,None).prod(1); s=lambda x:(x[:,2:]-x[:,:2]).prod(1)
    return pd.DataFrame(dict(seq=t.seq.values[ok],cls=cls(t)[ok],iou=i/np.maximum(s(a)+s(b)-i,1e-9),h=(a[:,3]-a[:,1]+b[:,3]-b[:,1])/2))
def detcls(t):
    M={0:"pedestrian",1:"cyclist",2:"car"}; m=t.groupby(["seq","tid"]).coco.agg(lambda x:M[int(x.mode().iloc[0])]); return m.reindex(pd.MultiIndex.from_frame(t[["seq","tid"]])).values
gp=pairs(g,lambda t:t.cls.values); print("GT pairs",gp.groupby("cls").iou.agg(["mean","median","size"]).round(3).to_string())
def ols(p): 
    f=smf.ols("iou~C(cls,Treatment('car'))+np.log(h)",p[p.h>0]).fit(cov_type="cluster",cov_kwds=dict(groups=pd.factorize(p[p.h>0].seq)[0])); u=smf.ols("iou~C(cls,Treatment('car'))",p).fit(cov_type="cluster",cov_kwds=dict(groups=pd.factorize(p.seq)[0]))
    return {c:dict(adj=[f.params[k],*f.conf_int().loc[k],f.pvalues[k]],raw=[u.params[k],*u.conf_int().loc[k],u.pvalues[k]]) for c in("pedestrian","cyclist") for k in[f"C(cls, Treatment('car'))[T.{c}]"]}
J["gt_ols"]=ols(gp); J["gt_tss"]=gp.groupby("cls").iou.mean().to_dict(); U=[]
for m,st in ST.items():
    t=pd.read_csv(f"{T}/tracks_{m}.csv.gz",dtype={"seq":str}); p=pairs(t,detcls); p.to_csv(f"{H}/tss_pairs_{m}.csv.gz",index=False)
    J["ols_"+m]=ols(p); J["tss_"+m]={c:[float(x.iou.mean()),float(x.iou.median()),len(x),float(x.h.median()),int(x.seq.nunique())] for c,x in p.groupby("cls")}; J["ntracks_"+m]=int(t.groupby("seq").tid.nunique().sum())
    for (s,c),x in p.groupby(["seq","cls"]):
        n=int(NG.get((s,c),0)); hit=((st.seq==s)&(st.cls==c)&(st.status==1)&(st.conf>=.25)).sum(); U.append(dict(model=m,seq=s,cls=c,tss=x.iou.mean(),n_pairs=len(x),n_gt=n,recall=hit/n if n else np.nan,gt_tss=gp[(gp.seq==s)&(gp.cls==c)].iou.mean()))
U=pd.DataFrame(U); U.to_csv(H+"/units_fixed.csv",index=False); rs=np.random.RandomState(3)
for m in ST:
    u=U[(U.model==m)&(U.n_gt>=20)&(U.n_pairs>=10)]; r,p=stats.spearmanr(u.tss,u.recall); q=u.seq.unique(); bs=[]
    for _ in range(2000): z=pd.concat([u[u.seq==s] for s in rs.choice(q,len(q))]); bs.append(stats.spearmanr(z.tss,z.recall)[0])
    J["P3_"+m]=dict(rho=r,p=p,n=len(u),ci=list(np.nanpercentile(bs,[2.5,97.5])),n_by_cls=u.cls.value_counts().to_dict(),within={c:[float(stats.spearmanr(x.tss,x.recall)[0]),len(x)] for c,x in u.groupby("cls") if len(x)>3},rho_gt_tss=float(stats.spearmanr(u.gt_tss,u.recall,nan_policy="omit")[0]),rho_det_gt=float(stats.spearmanr(u.tss,u.gt_tss,nan_policy="omit")[0]))  # within/rho_*: post hoc
S=json.load(open(H+"/secondary.json")); F=pd.read_csv(R+"/faithfulness.csv"); w=F.pivot_table(index=["seq","frame","coco","conf0"],columns="saliency",values=["ins_auc","del_auc"]).dropna(); o=J["ols_yolov8n"]
P=dict(P1=.0005,P2=.0005,P3=J["P3_yolov8n"]["p"],P4a=o["pedestrian"]["adj"][3],P4b=o["cyclist"]["adj"][3],P5=.0005,P6=stats.wilcoxon(w.ins_auc.eigencam,w.ins_auc.random).pvalue,P7=stats.wilcoxon(w.del_auc.eigencam,w.del_auc.random).pvalue,P8=S["P8_ins_auc"][2])
k=sorted(P,key=P.get); run=0; J["holm"]={}
for i,x in enumerate(k): run=max(run,(9-i)*P[x]); J["holm"][x]=[float(P[x]),min(1,float(run))]
json.dump(J,open(H+"/tracking.json","w"),indent=1,default=float); print(json.dumps(J,indent=1,default=lambda x:round(float(x),4)))
