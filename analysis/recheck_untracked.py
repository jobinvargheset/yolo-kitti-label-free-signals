"""After person_label.py: P1, P2, P5 with the planned label rule; P6-P8 direction; saved numbers reproduced first."""
import sys,pickle,json; from load_rerun import *
N=load(); K=pickle.load(open(os.path.join(H,"_status.pkl"),"rb")); gt=pd.read_csv(os.path.join(R,"gt.csv.gz"),dtype={"seq":str}); T={}
for nm in("as_run","fixed"):
    st,npos=K["yolov8n",nm]
    for c,l in(("pedestrian","P1"),("cyclist","P2")): T[l,nm]=N["cluster_boot_diff"](st,npos,"car",c); print(l,nm,[round(float(x),4) for x in T[l,nm]],flush=True)
tta=pd.read_csv(os.path.join(R,"tta_yolov8n.csv.gz"),dtype={"seq":str})
for nm,g in(("as_run",gt),("fixed",gt.assign(type=gt.type.replace({"Person":"Person_sitting"})))):
    ts=N["tta_status"](tta,g); ts=ts[ts.status>=0]; y=1-ts.status.values; a=N["auroc"](y,ts.unc.values); b=N["auroc"](y,-ts.conf.values)
    rs=np.random.RandomState(1); q=ts.seq.unique(); G={s:x for s,x in ts.groupby("seq")}; bs=[]
    for _ in range(2000):
        z=pd.concat([G[s] for s in rs.choice(q,len(q),replace=True)]); w=1-z.status.values; bs.append((N["auroc"](w,z.unc.values),N["auroc"](w,-z.conf.values)))
    bs=np.array(bs); d=bs[:,0]-bs[:,1]
    print("P5",nm,"n",len(ts),"FP",int(y.sum()),"AUROC flip %.4f (%.4f-%.4f) | low confidence alone %.4f (%.4f-%.4f) | flip-conf %.4f (%.4f to %.4f)"%(a,*np.percentile(bs[:,0],[2.5,97.5]),b,*np.percentile(bs[:,1],[2.5,97.5]),a-b,*np.percentile(d,[2.5,97.5])))
    print(ts.groupby("coco").apply(lambda x:pd.Series(dict(n=len(x),fp=(x.status==0).sum(),flip=N["auroc"](1-x.status.values,x.unc.values),lowconf=N["auroc"](1-x.status.values,-x.conf.values)))).round(3).to_string())
    if nm=="fixed": ts.to_csv(os.path.join(H,"tta_status_fixed.csv.gz"),index=False)
# cyclists: is the rider found as a person when no cyclist is formed?
d=pd.read_csv(os.path.join(R,"dets_yolov8n.csv.gz"),dtype={"seq":str}); d=d[d.conf>=.25]; D={k:x for k,x in d.groupby(["seq","frame"])}; c=gt[(gt.type=="Cyclist")&gt.valid]; o=[]
for r in c.itertuples():
    x=D.get((r.seq,r.frame)); b=np.array([[r.x1,r.y1,r.x2,r.y2]]); o.append([bool(x is not None and (x.coco==k).any() and N["ioa_mat"](x[x.coco==k][["x1","y1","x2","y2"]].values,b).max()>=.5) for k in(0,1)])
o=np.array(o); print("valid cyclists",len(o),"person found inside %.3f bicycle found inside %.3f both %.3f person only %.3f neither %.3f"%(o[:,0].mean(),o[:,1].mean(),o.all(1).mean(),(o[:,0]&~o[:,1]).mean(),(~o.any(1)).mean()))
