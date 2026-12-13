"""Figures 1-6 of the article, from the saved results. The Arial font is used if installed."""
import os,json,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from sklearn.metrics import roc_curve
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; A=H+"/../analysis"; F=H
CC=dict(car="#2a78d6",pedestrian="#eb6834",cyclist="#1baf7a"); MK=dict(car="o",pedestrian="s",cyclist="^"); NM=dict(car="Car",pedestrian="Pedestrian",cyclist="Cyclist"); CL=list(CC); INK,MUT,GR="#1f1f1e","#5f5e5a","#e4e3df"; W=174/25.4
MN=dict(yolov8n="YOLOv8n",yolov8s="YOLOv8s",yolo11n="YOLO11n",yolo26n="YOLO26n")
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.titlesize":9,"axes.edgecolor":"#b5b4ae","axes.labelcolor":INK,"xtick.color":MUT,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"text.color":INK,"pdf.fonttype":42,"ps.fonttype":42,"legend.frameon":False})
def save(f,n):
    f.savefig(f"{F}/{n}.eps"); f.savefig(f"{F}/{n}.pdf"); f.savefig(f"{F}/{n}.tif",dpi=1200,pil_kwargs={"compression":"tiff_lzw"}); x=Image.open(f"{F}/{n}.tif").convert("RGB"); x.save(f"{F}/{n}.tif",compression="tiff_lzw",dpi=(1200,1200)); f.savefig(f"{F}/{n}.png",dpi=250); plt.close(f)
ttl=lambda a,t:a.set_title(t,loc="left",fontweight="bold")
T=json.load(open(A+"/tracking.json")); S=json.load(open(A+"/secondary.json")); K=json.load(open(A+"/track_check.json")); U=pd.read_csv(A+"/units_fixed.csv",dtype={"seq":str}); ap=pd.read_csv(A+"/ind_ap.csv")
# Fig 1: AP by model; recall by height
f,ax=plt.subplots(1,2,figsize=(W,2.9))
for i,m in enumerate(MN):
    for j,c in enumerate(CL):
        v=ap[(ap.model==m)&(ap.cls==c)].ap50.iloc[0]; ax[0].plot(i+(j-1)*.2,v,MK[c],ms=7,color=CC[c],mec="white",mew=.8,label=NM[c] if i==0 else None); ax[0].text(i+(j-1)*.2,v+.045,f"{v:.2f}",ha="center",fontsize=8)
ax[0].set_xticks(range(4),list(MN.values())); ax[0].set_ylim(0,1.05); ax[0].set_ylabel("Average precision at IoU 0.5"); ttl(ax[0],"a")
bd=["25-50","50-100",">=100"]
for c in CL:
    y=[S["size_yolov8n"][f"{c}|{b}"][0] for b in bd]; ax[1].plot(range(3),y,"-"+MK[c],color=CC[c],lw=1.8,ms=7,mec="white",mew=.8)
    for i,v in enumerate(y): ax[1].text(i,v+.045,f"{v:.2f}",ha="center",fontsize=8)
ax[1].set_xticks(range(3),["25 to 50","50 to 100","100 or more"]); ax[1].set_xlim(-.3,2.3); ax[1].set_ylim(0,1.05); ax[1].set_xlabel("Height of reference box (px)"); ax[1].set_ylabel("Recall at confidence 0.25"); ttl(ax[1],"b")
for a in ax: a.grid(axis="y",color=GR,lw=.7)
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc="lower center"); f.tight_layout(rect=(0,.08,1,1)); save(f,"Fig1")
# Fig 2: stability vs recall and vs reference stability
u=U[(U.model=="yolov8n")&(U.n_gt>=20)&(U.n_pairs>=10)]; f,ax=plt.subplots(1,2,figsize=(W,3.1),sharex=True)
for a,y in zip(ax,("recall","gt_tss")):
    for c in CL: q=u[u.cls==c]; a.plot(q.tss,q[y],MK[c],ms=6.5,color=CC[c],mec="white",mew=.8,label=f"{NM[c]} (n = {len(q)})",ls="none")
    a.grid(color=GR,lw=.7); a.set_xlabel("Temporal stability score of detector boxes")
ax[0].set_ylabel("Recall at confidence 0.25"); ax[0].set_ylim(-.03,1.03); ax[1].set_ylabel("Temporal stability score of\nreference boxes"); ttl(ax[0],"a"); ttl(ax[1],"b")
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc="lower center"); f.tight_layout(rect=(0,.08,1,1)); save(f,"Fig3")
# Fig 3: stability gap forest
rows=[("Detector boxes,\nunadjusted",lambda c:T["ols_yolov8n"][c]["raw"][:3]),("Detector boxes,\nadjusted for height",lambda c:T["ols_yolov8n"][c]["adj"][:3]),("Reference boxes,\nadjusted for height",lambda c:T["gt_ols"][c]["adj"][:3]),("Detector boxes, adjusted for\nheight and reference overlap",lambda c:K["yolov8n"]["adj_for_gt_iou"][f"C(cls, Treatment('car'))[T.{c}]"][:3])]
f,a=plt.subplots(figsize=(W,2.9)); a.axvline(0,color=MUT,lw=1)
for i,(n,g) in enumerate(rows):
    for j,c in enumerate(("pedestrian","cyclist")):
        v,lo,hi=g(c); y=i+(j-.5)*.34; a.plot([lo,hi],[y,y],color=CC[c],lw=1.8,solid_capstyle="butt"); a.plot(v,y,MK[c],ms=7,color=CC[c],mec="white",mew=.8,label=NM[c]+" minus car" if i==0 else None); a.text(.135,y,f"{v:.3f} ({lo:.3f} to {hi:.3f})".replace("-","\u2212"),va="center",fontsize=8)
a.set_yticks(range(4),[r[0] for r in rows]); a.set_ylim(3.6,-.6); a.set_xlim(-.19,.28); a.set_xticks([-.15,-.1,-.05,0,.05,.1],["\u22120.15","\u22120.10","\u22120.05","0","0.05","0.10"]); a.grid(axis="x",color=GR,lw=.7); a.set_xlabel("Difference in temporal stability score (95% CI)",x=.39); a.tick_params(axis="y",length=0)
f.legend(*a.get_legend_handles_labels(),ncol=2,loc="lower center"); f.tight_layout(rect=(0,.08,1,1)); save(f,"Fig4")
# Fig 4: flip-TTA
t=pd.read_csv(A+"/tta_status_fixed.csv.gz",dtype={"seq":str}); print(t.columns.tolist(),t.status.value_counts().to_dict()); t=t[t.status.isin([0,1])&(t.conf>=.25)]; print(len(t)); f,ax=plt.subplots(1,4,figsize=(W,2.5),sharey=True)
from sklearn.metrics import roc_auc_score
for a,(k,n) in zip(ax,((None,"a  All classes"),("car","b  Car"),("person","c  Person"),("bicycle","d  Bicycle"))):
    q=t if k is None else t[t.coco==k]; y=(q.status==0).astype(int); a.plot([0,1],[0,1],color="#b5b4ae",lw=1,ls=":")
    for s,c,ls,l in ((q.unc,"#4a3aa7","-","Flip"),(1-q.conf,INK,"--","Low confidence")): p=roc_curve(y,s); a.plot(p[0],p[1],color=c,lw=1.6,ls=ls,label=l)
    a.text(.98,.04,f"Flip {roc_auc_score(y,q.unc):.2f}\nLow conf. {roc_auc_score(y,1-q.conf):.2f}",ha="right",va="bottom",fontsize=8); print(n,len(q),y.sum(),roc_auc_score(y,q.unc),roc_auc_score(y,1-q.conf))
    ttl(a,n); a.set_xlim(0,1); a.set_ylim(0,1.02); a.set_xticks([0,.5,1],["0","0.5","1"]); a.grid(color=GR,lw=.7)
ax[0].set_ylabel("False positives flagged"); f.supxlabel("True positives flagged",fontsize=9,y=.12); f.legend(*ax[0].get_legend_handles_labels(),ncol=2,loc="lower center",bbox_to_anchor=(.5,-.02)); f.tight_layout(rect=(0,.04,1,1)); save(f,"Fig5")
# Fig 5: curves
Z=pd.read_csv(H+"/../eigencam_fix/results/results/faithfulness_fix.csv"); f,ax=plt.subplots(2,3,figsize=(W,4.3),sharex=True,sharey=True); x=np.linspace(0,100,21)
for i,(cv,yl) in enumerate((("curve_ins","Insertion"),("curve_del","Deletion"))):
    for j,(k,n) in enumerate((("car","Car"),("person","Person"),("bicycle","Bicycle"))):
        a=ax[i,j]
        for s,c,ls,l in (("eigencam","#2a78d6","-","Eigen-CAM"),("random",INK,"--","Random map"),("box","#eb6834",":","Distance from box (positive control)")): v=np.mean([json.loads(q) for q in Z[(Z.coco==k)&(Z.saliency==s)][cv]],axis=0); a.plot(x,v,color=c,ls=ls,lw=1.8,label=l)
        a.set_title(f"{'abcdef'[i*3+j]}  {n}, {yl.lower()}",loc="left",fontweight="bold"); a.grid(color=GR,lw=.7); a.set_ylim(0,.8); a.set_xlim(0,100)
        if i: a.set_xlabel("Pixels blurred (%)")
        else: a.set_xlabel("Pixels restored (%)")
    ax[i,0].set_ylabel("Mean detection confidence")
f.legend(*ax[0,0].get_legend_handles_labels(),ncol=3,loc="lower center"); f.tight_layout(rect=(0,.05,1,1)); save(f,"Fig6")
# Fig 6: resolution
r=pd.read_csv(R+"/resolution.csv"); f,ax=plt.subplots(1,2,figsize=(W,2.9),sharey=True)
for a,(m,n) in zip(ax,(("yolov8n","a  YOLOv8n"),("yolo26n","b  YOLO26n"))):
    for c in CL: q=r[(r.model==m)&(r.cls==c)]; a.plot(q.imgsz,q.recall25,"-"+MK[c],color=CC[c],lw=1.8,ms=6.5,mec="white",mew=.8,label=NM[c])
    a.set_xticks([320,480,640,960,1280]); a.set_ylim(0,1); a.grid(axis="y",color=GR,lw=.7); a.set_xlabel("Input size (px)"); ttl(a,n)
ax[0].set_ylabel("Recall at confidence 0.25"); f.legend(*ax[0].get_legend_handles_labels(),ncol=3,loc="lower center"); f.tight_layout(rect=(0,.08,1,1)); save(f,"Fig2")
