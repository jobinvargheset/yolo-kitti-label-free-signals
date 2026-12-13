"""Independent recalculation (own matching, own AP; does not import yolo_vru_rerun.py). Planned label rule: sitting people ignored for pedestrians.
Also secondary results that do not need the tracker. Writes independent.json and CSV tables."""
import os,json,numpy as np,pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results"); J={}
gt=pd.read_csv(f"{R}/gt.csv.gz",dtype={"seq":str}); gt["type"]=gt.type.replace({"Person":"Person_sitting"}); gt["valid"]=(gt.h>=25)&(gt.occ<=1)&(gt.trunc<=1)
C=["car","pedestrian","cyclist"]; NAT=dict(car="Car",pedestrian="Pedestrian",cyclist="Cyclist"); IGN=dict(car=["Van","Truck","Tram","Misc","DontCare"],pedestrian=["Person_sitting","Cyclist","DontCare"],cyclist=["DontCare"]); B=["x1","y1","x2","y2"]
def inter(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
ar=lambda a:(a[2]-a[0])*(a[3]-a[1])
def iou(a,b): i=inter(a,b); return i/max(ar(a)+ar(b)-i,1e-9)
G={}; 
for r in gt.itertuples():
    for c in C:
        if r.type==NAT[c]: G.setdefault((r.seq,r.frame,c),([],[]))[0 if r.valid else 1].append(((r.x1,r.y1,r.x2,r.y2),r.tid))
        elif r.type in IGN[c]: G.setdefault((r.seq,r.frame,c),([],[]))[1].append(((r.x1,r.y1,r.x2,r.y2),r.tid))
NG=gt[gt.valid&gt.type.isin(NAT.values())].groupby(["seq","type"]).size()
def convert(d):
    """COCO boxes of one frame -> list of (class, conf, box)"""
    P=[(q[1],q[2:]) for q in d if q[0]==0]; K=sorted([(q[1],q[2:]) for q in d if q[0]==1],key=lambda q:-q[0]); o=[("car",q[1],q[2:]) for q in d if q[0]==2]; used=set()
    for cf,b in K:
        best=None
        for j,(_,p) in enumerate(P):
            if j in used: continue
            u=iou(b,p); s=inter(b,p)/max(ar(p),1e-9)
            if (u>=.1 or s>=.3) and (best is None or u+s>best[0]): best=(u+s,j)
        if best: p=P[best[1]][1]; used.add(best[1]); o.append(("cyclist",cf,(min(b[0],p[0]),min(b[1],p[1]),max(b[2],p[2]),max(b[3],p[3]))))
    return o+[("pedestrian",cf,p) for j,(cf,p) in enumerate(P) if j not in used]
def score(path,thr=.5):
    d=pd.read_csv(path,dtype={"seq":str}); out=[]
    for (s,f),x in d.groupby(["seq","frame"]):
        L=convert(list(zip(x.coco,x.conf,x.x1,x.y1,x.x2,x.y2)) and [(a,b,c,e,g,h) for a,b,c,e,g,h in zip(x.coco,x.conf,x.x1,x.y1,x.x2,x.y2)])
        for c in C:
            V,I=G.get((s,f,c),([],[])); free=set(range(len(V)))
            for _,cf,b in sorted([q for q in L if q[0]==c],key=lambda q:-q[1]):
                m=max(((iou(b,V[j][0]),-j) for j in free),default=(-1,0))
                if m[0]>=thr: free.discard(-m[1]); out.append((s,f,c,cf,1,V[-m[1]][1])); continue
                ig=any(iou(b,i)>=.5 or inter(b,i)/max(ar(b),1e-9)>=.5 for i,_ in I); out.append((s,f,c,cf,-1 if ig else 0,-1))
    return pd.DataFrame(out,columns=["seq","frame","cls","conf","status","tid"])
def ap(x,n):
    x=x[x.status>=0].sort_values("conf",ascending=False,kind="stable"); tp=np.cumsum(x.status.values); pr=tp/np.arange(1,len(x)+1); pr=np.maximum.accumulate(pr[::-1])[::-1]; return float(np.sum(pr*x.status.values)/n)
n_=lambda c,s=None:int(sum(v for (q,t),v in NG.items() if t==NAT[c] and (s is None or q==s)))
rows=[]; ST={}
for m in ("yolov8n","yolov8s","yolo11n","yolo26n"):
    st=score(f"{R}/dets_{m}.csv.gz"); ST[m]=st; s7=score(f"{R}/dets_{m}.csv.gz",.7)
    for c in C:
        x=st[st.cls==c]; y=x[x.conf>=.25]; rows.append(dict(model=m,cls=c,ap50=ap(x,n_(c)),ap70=ap(s7[s7.cls==c],n_(c)),recall=(y.status==1).sum()/n_(c),precision=(y.status==1).sum()/(y.status>=0).sum(),n=n_(c)))
T=pd.DataFrame(rows); T.to_csv(f"{H}/ind_ap.csv",index=False); print(T.round(4).to_string(),flush=True); pd.to_pickle(ST,f"{H}/_ind_status.pkl")
