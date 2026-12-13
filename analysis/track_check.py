"""Post hoc (13 Dec 2026): do the repeated tracks follow real objects, and is the class gap explained by ground-truth box motion?
Each detector pair is linked to a GT track when both boxes match the same GT track (IoU>=0.5, same class)."""
import os,sys,json,numpy as np,pandas as pd,statsmodels.formula.api as smf
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; T=H+"/../tracking_fix/results/results"; B=["x1","y1","x2","y2"]; J={}
g=pd.read_csv(R+"/gt.csv.gz",dtype={"seq":str}); g["cls"]=g.type.map(dict(Car="car",Pedestrian="pedestrian",Cyclist="cyclist")); g=g[g.cls.notna()]
def iou(a,b):
    i=np.clip(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0,None).prod(2); s=lambda x:(x[:,2:]-x[:,:2]).prod(1); return i/(s(a)[:,None]+s(b)[None]-i)
G={k:(x[B].values.astype(float),x.tid.values) for k,x in g.groupby(["seq","frame","cls"])}; CM={0:"pedestrian",1:"cyclist",2:"car"}
def one(a,b): return iou(a[None],b[None])[0,0]
for m in ["yolov8n","yolov8s","yolo11n","yolo26n"]:
    t=pd.read_csv(f"{T}/tracks_{m}.csv.gz",dtype={"seq":str}); t["cls"]=t.coco.map(CM); t=t.reset_index(drop=True); gt=np.full(len(t),-1); gb=np.full((len(t),4),np.nan)
    for k,x in t.groupby(["seq","frame","cls"]):
        if k not in G: continue
        b,ids=G[k]; M=iou(x[B].values.astype(float),b); j=M.argmax(1); ok=M.max(1)>=.5; gt[x.index[ok]]=ids[j[ok]]; gb[x.index[ok]]=b[j[ok]]
    t["gid"]=gt; t[["g1","g2","g3","g4"]]=gb; t=t.sort_values(["seq","tid","frame"]); n=t.shift(-1); c=((n.seq==t.seq)&(n.tid==t.tid)&(n.frame-t.frame==1)).values
    both=c&(t.gid.values>=0)&(n.gid.values>=0); same=both&(t.gid.values==n.gid.values); J[m]=dict(pairs=int(c.sum()),both_matched=int(both.sum()),same_object=float(same.sum()/both.sum()))
    a,b=t[same],n[same]; GB=["g1","g2","g3","g4"]
    p=pd.DataFrame(dict(seq=a.seq.values,cls=a.cls.values,d=[one(x,y) for x,y in zip(a[B].values.astype(float),b[B].values.astype(float))],g=[one(x,y) for x,y in zip(a[GB].values,b[GB].values.astype(float))],h=a.y2.values-a.y1.values)); p["diff"]=p.d-p.g
    J[m]["means"]=p.groupby("cls")[["d","g","diff"]].mean().round(4).to_dict("index"); J[m]["n"]=p.cls.value_counts().to_dict()
    f=smf.ols("d~C(cls,Treatment('car'))+np.log(h)+g",p).fit(cov_type="cluster",cov_kwds=dict(groups=pd.factorize(p.seq)[0])); J[m]["r2"]=[float(f.rsquared),float(smf.ols("d~C(cls)+np.log(h)",p).fit().rsquared)]; J[m]["adj_for_gt_iou"]={k:[round(float(f.params[k]),4),*f.conf_int().loc[k].round(4).tolist(),round(float(f.pvalues[k]),4)] for k in f.params.index}
json.dump(J,open(H+"/track_check.json","w"),indent=1); print({m:J[m]["r2"] for m in J})
