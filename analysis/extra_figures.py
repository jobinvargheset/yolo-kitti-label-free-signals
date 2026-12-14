"""Descriptive analyses added for the figures of the article (14 Dec 2026, after all results were known; post hoc).
Uses saved detections only: recall by box height and input size, precision-recall curves, false share by confidence and flip disagreement,
per-sequence average precision, per-detection Eigen-CAM differences. No model was run. Writes extra_figures.json."""
import os,json,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results"); J={}
s=open(os.path.join(H,"independent.py"),encoding="utf-8").read(); ns=dict(__file__=os.path.join(H,"independent.py")); exec(compile(s[:s.index("rows=[]; ST={}")],"independent.py","exec"),ns)
gt,score,ap,n_,C,NAT,B=(ns[k] for k in("gt","score","ap","n_","C","NAT","B")); ST=pd.read_pickle(H+"/_ind_status.pkl")
g=gt[gt.valid&gt.type.isin(NAT.values())].copy(); g["cls"]=g.type.map({v:k for k,v in NAT.items()}); g["band"]=pd.cut(g.h,[25,50,100,200,1e4],right=False,labels=["25-50","50-100","100-200",">=200"]).astype(str)
J["band_n"]={f"{a}|{b}":int(v) for (a,b),v in g.groupby(["cls","band"]).size().items()}; J["recall"]={}; res=pd.read_csv(R+"/resolution.csv").set_index(["model","imgsz","cls"]).recall25; worst=0
for z in (320,480,640,960,1280):
    st=ST["yolov8n"] if z==640 else score(f"{R}/dets_yolov8n_{z}.csv.gz"); d=st[(st.status==1)&(st.conf>=.25)][["seq","frame","tid","cls"]].assign(hit=1); assert not d.duplicated().any()
    x=g.merge(d,how="left",on=["seq","frame","tid","cls"]); x["hit"]=x.hit.fillna(0)
    for (a,b),v in x.groupby(["cls","band"]).hit.mean().items(): J["recall"][f"{a}|{b}|{z}"]=float(v)
    for a,v in x.groupby("cls").hit.mean().items(): worst=max(worst,abs(v-res["yolov8n",z,a]))
J["max_abs_difference_from_resolution_csv"]=float(worst); assert worst<1e-9,worst
J["pr"]={}
for m,st in ST.items():
    for c in C:
        x=st[(st.cls==c)&(st.status>=0)].sort_values("conf",ascending=False,kind="stable"); tp=x.status.values.cumsum(); P=np.maximum.accumulate((tp/np.arange(1,len(x)+1))[::-1])[::-1]; Q=tp/n_(c); q=np.linspace(0,1,201); i=np.searchsorted(Q,q); J["pr"][f"{m}|{c}"]=[float(P[k]) if k<len(P) else 0. for k in i]
        k=(x.conf>=.25).sum(); J["pr"][f"{m}|{c}|op"]=[float(Q[k-1]),float(tp[k-1]/k)]
J["seq_ap"]={f"{c}|{q}":float(ap(ST["yolov8n"][(ST["yolov8n"].cls==c)&(ST["yolov8n"].seq==q)],n_(c,q))) for c in C for q in sorted(gt.seq.unique()) if n_(c,q)>=20}; J["seq_n"]={f"{c}|{q}":n_(c,q) for c in C for q in sorted(gt.seq.unique())}
t=pd.read_csv(H+"/tta_status_fixed.csv.gz"); t["false"]=1-t.status; ce=[.25,.4,.55,.7,.85,1.0001]; ue=[0,.05,.1,.2,.5,1,1.01]
t["cb"]=pd.cut(t.conf,ce,right=False,labels=False); t["ub"]=np.where(t.unc==1,5,pd.cut(t.unc,ue[:-1]+[1.01],right=False,labels=False).clip(upper=4)); J["tta_edges"]=dict(conf=ce,unc=ue); J["tta"]={f"{int(a)}|{int(b)}":[float(v["mean"]),int(v["size"])] for (a,b),v in t.groupby(["cb","ub"])["false"].agg(["mean","size"]).iterrows()}; J["tta_unmatched"]=[int((t.unc==1).sum()),float(t[t.unc==1]["false"].mean()),float(t[t.unc<1]["false"].mean())]; J["unc_max_matched"]=float(t[t.unc<1].unc.max())
json.dump(J,open(H+"/extra_figures.json","w"),indent=1)
print(json.dumps({k:J[k] for k in("band_n","tta","tta_unmatched","unc_max_matched","seq_ap","max_abs_difference_from_resolution_csv")})); print({k:round(v,3) for k,v in J["recall"].items()}); print({k:v for k,v in J["pr"].items() if k.endswith("op")})
