"""Data figures of the article (Figs. 4-11 and S1-S4), all from saved results. Fig. S4 needs results/tss_pairs_gt.csv.gz, which the first run wrote from the KITTI labels."""
import sys; from figcommon import *; from sklearn.metrics import roc_curve,roc_auc_score
from matplotlib.colors import to_rgb,LinearSegmentedColormap
L=lambda n:json.load(open(f"{A}/{n}.json")); T,S,K,E,N=L("tracking"),L("secondary"),L("track_check"),L("eigencam"),L("extra_figures"); U=pd.read_csv(A+"/units_fixed.csv",dtype={"seq":str}); ap=pd.read_csv(A+"/ind_ap.csv")
SQ=LinearSegmentedColormap.from_list("s",["#eef5fd","#9cc6f3","#2a78d6","#123f78"]); RD=LinearSegmentedColormap.from_list("r",["#fdf3ec","#f6b48f","#d9531e","#7a2407"]); m_=lambda v,n=2:f"{v:.{n}f}".replace("-","\u2212")
leg=lambda f,a,n,y=0: f.legend(*a.get_legend_handles_labels(),ncol=n,loc="lower center",bbox_to_anchor=(.5,y))
def a3(ax,el,az,lb,zoom=1.,asp=(4,4,3)):
    ax.view_init(el,az); ax.set_box_aspect(asp,zoom=zoom)
    for a in (ax.xaxis,ax.yaxis,ax.zaxis): a.set_pane_color((1,1,1,1)); a._axinfo["grid"].update(color="#dcdbd5",linewidth=.6); a.line.set_color("#8b8a85")
    ax.set_xlabel(lb[0],labelpad=-3); ax.set_ylabel(lb[1],labelpad=-3); ax.set_zlabel(lb[2],labelpad=-5); ax.tick_params(pad=-2,labelsize=8)
def bars(ax,Z,cm,vmax=1,w=.72,skip=None):
    o=[(i,j) for i in range(Z.shape[0]) for j in range(Z.shape[1]) if not np.isnan(Z[i,j])]; i,j=np.array(o).T; v=Z[i,j]
    ax.bar3d(i-w/2,j-w/2,0*v,w,w,np.maximum(v,.004),color=cm(.12+.88*v/vmax),edgecolor="white",linewidth=.4,shade=True,lightsource=matplotlib.colors.LightSource(azdeg=200,altdeg=38))
def heat(a,Z,cm,x,y,vmax=1,n=2,txt=None):
    a.imshow(Z,cmap=cm,vmin=0,vmax=vmax,origin="lower",aspect="auto"); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0); a.set_xticks(range(len(x)),x); a.set_yticks(range(len(y)),y)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if not np.isnan(Z[i,j]): a.text(j,i,txt[i][j] if txt else f"{Z[i,j]:.{n}f}",ha="center",va="center",fontsize=8,color="white" if Z[i,j]/vmax>.5 else INK)
def perf():
    f,ax=plt.subplots(1,3,figsize=(W,2.75),width_ratios=[1.05,1.15,1]); q=np.linspace(0,1,201)
    for c in CL:
        y=np.array(N["pr"][f"yolov8n|{c}"]); k=y>0; ax[0].plot(q[k],y[k],color=CC[c],lw=1.8); ax[0].plot(*N["pr"][f"yolov8n|{c}|op"],MK[c],ms=7,color=CC[c],mec="white",mew=.8)
    ax[0].set(xlim=(0,1),ylim=(0,1.05),xlabel="Recall",ylabel="Precision")
    for i,m in enumerate(MN):
        for j,c in enumerate(CL): v=ap[(ap.model==m)&(ap.cls==c)].ap50.iloc[0]; x=i+(j-1)*.25; ax[1].plot(x,v,MK[c],ms=7,color=CC[c],mec="white",mew=.8,label=NM[c] if i==0 else None); ax[1].text(x,v+.045,f"{v:.2f}",ha="center",fontsize=8)
    ax[1].set_xticks(range(4),["v8n","v8s","11n","26n"]); ax[1].set(ylim=(0,1.05),xlim=(-.6,3.6),xlabel="YOLO detector",ylabel="Average precision")
    for c in CL:
        y=[S["size_yolov8n"][f"{c}|{b}"][0] for b in ("25-50","50-100",">=100")]; ax[2].plot(range(3),y,"-"+MK[c],color=CC[c],lw=1.8,ms=7,mec="white",mew=.8); [ax[2].text(i+(.1 if i<2 and c!="car" else 0),v+(.045 if c=="car" or i==2 else -.075 if c=="pedestrian" else .035),f"{v:.2f}",ha="center" if c=="car" or i==2 else "left" if c=="pedestrian" else "right",fontsize=8) for i,v in enumerate(y)]
    ax[2].set_xticks(range(3),["25–50","50–100","≥ 100"]); ax[2].set(xlim=(-.35,2.35),ylim=(0,1.1),xlabel="Box height (px)",ylabel="Recall at confidence 0.25")
    for a,t in zip(ax,"abc"): a.grid(color=GR,lw=.7); ttl(a,t)
    f.tight_layout(rect=(0,.08,1,1),w_pad=1); leg(f,ax[1],3); save(f,"Fig4")
BN,SZ=("25-50","50-100","100-200",">=200"),(320,480,640,960,1280)
def recall3d():
    f=plt.figure(figsize=(W,5.15))
    for k,c in enumerate(CL):
        Z=np.array([[N["recall"][f"{c}|{b}|{z}"] for z in SZ] for b in BN]); a=f.add_axes([-.012+k*.327,.48,.325,.54],projection="3d"); bars(a,Z,SQ); a3(a,26,-52,("Box height (px)","Input size (px)",""),zoom=.86); a.set_xticks(range(4),["25","50","100","200"]); a.set_yticks(range(5),SZ); a.set_zlim(0,1); a.set_zticks([0,.5,1],["0","0.5","1"]); a.text2D(.93,.83,"Recall",transform=a.transAxes,ha="center")
        f.text(.015+k*.33,.955,f"{'abc'[k]}  {NM[c]}",fontsize=9,fontweight="bold"); h=f.add_axes([.105+k*.305,.1,.275,.27]); heat(h,Z,SQ,SZ,["25–50","50–100","100–200","≥ 200"] if k==0 else [""]*4); h.set_xlabel("Input size (px)"); f.text(.105+k*.305,.385,f"{'def'[k]}  {NM[c]}",fontsize=9,fontweight="bold"); h.set_ylabel("Box height (px)") if k==0 else None
    save(f,"Fig5")
def stab3d():
    u=U[(U.model=="yolov8n")&(U.n_gt>=20)&(U.n_pairs>=10)]; f=plt.figure(figsize=(W,6.1)); a=f.add_axes([.14,.49,.7,.57],projection="3d")
    for c in CL:
        q=u[u.cls==c]; [a.plot([x,x],[y,y],[0,z],color=CC[c],lw=.8) for x,y,z in zip(q.tss,q.gt_tss,q.recall)]; a.scatter(q.tss,q.gt_tss,q.recall,marker=MK[c],s=42,color=CC[c],edgecolor="white",linewidth=.7,depthshade=False,label=f"{NM[c]} (n = {len(q)})")
    x=np.array([.55,1]); a.plot(x,x,[0,0],color=MUT,lw=1.2,ls="--"); a3(a,20,-58,("Stability of detector boxes","Stability of annotated boxes","Recall"),zoom=1.0,asp=(4.6,4.6,3)); a.set(xlim=(.55,1),ylim=(.3,1),zlim=(0,1)); a.xaxis.labelpad=a.yaxis.labelpad=2; a.set_xticks([.6,.7,.8,.9,1]); a.set_yticks([.4,.6,.8,1]); a.set_zticks([0,.25,.5,.75,1],["0","0.25","0.50","0.75","1"]); a.zaxis.labelpad=-3
    f.text(.02,.97,"a",fontsize=9,fontweight="bold")
    for k,(y,l) in enumerate((("recall","Recall at confidence 0.25"),("gt_tss","Stability of annotated boxes"))):
        h=f.add_axes([.085+k*.5,.125,.395,.265]); [h.plot(u[u.cls==c].tss,u[u.cls==c][y],MK[c],ms=6.5,color=CC[c],mec="white",mew=.8) for c in CL]; h.grid(color=GR,lw=.7); h.set_xlabel("Stability of detector boxes"); h.set_ylabel(l); h.set_xlim(.55,.98); h.set_ylim(*((-.04,1.05) if k==0 else (.3,1.03))); ttl(h,"bc"[k])
        if k: h.plot([.55,.98],[.55,.98],color=MUT,lw=1,ls="--",zorder=0)
    leg(f,a,3,.0); save(f,"Fig7")
def gap():
    rows=[("Detector boxes,\nunadjusted",lambda c:T["ols_yolov8n"][c]["raw"][:3]),("Detector boxes,\nadjusted for height",lambda c:T["ols_yolov8n"][c]["adj"][:3]),("Annotated boxes,\nadjusted for height",lambda c:T["gt_ols"][c]["adj"][:3]),("Detector boxes, adjusted for\nheight and reference overlap",lambda c:K["yolov8n"]["adj_for_gt_iou"][f"C(cls, Treatment('car'))[T.{c}]"][:3])]
    f,a=plt.subplots(figsize=(W,2.9)); a.axvline(0,color=MUT,lw=1)
    for i,(n,g) in enumerate(rows):
        for j,c in enumerate(CL[1:]): v,lo,hi=g(c); y=i+(j-.5)*.36; a.plot([lo,hi],[y,y],color=CC[c],lw=1.8,solid_capstyle="butt"); a.plot(v,y,MK[c],ms=7,color=CC[c],mec="white",mew=.8,label=NM[c]+" minus car" if i==0 else None); a.text(.135,y,f"{m_(v,3)} ({m_(lo,3)} to {m_(hi,3)})",va="center",fontsize=8)
    a.set_yticks(range(4),[r[0] for r in rows]); a.set_ylim(3.6,-.6); a.set_xlim(-.19,.28); a.set_xticks([-.15,-.1,-.05,0,.05,.1],[m_(v) if v else "0" for v in (-.15,-.1,-.05,0,.05,.1)]); a.grid(axis="x",color=GR,lw=.7); a.set_xlabel("Difference in temporal stability score (95% CI)",x=.39); a.tick_params(axis="y",length=0); f.tight_layout(rect=(0,.08,1,1)); leg(f,a,2); save(f,"Fig8")
def flip():
    t=pd.read_csv(A+"/tta_status_fixed.csv.gz"); f=plt.figure(figsize=(W,5.2))
    for k,(c,n) in enumerate(((None,"a  All classes"),("car","b  Car"),("person","c  Person"),("bicycle","d  Bicycle"))):
        a=f.add_axes([.07+k*.237,.665,.205,.275]); q=t if c is None else t[t.coco==c]; y=1-q.status; a.plot([0,1],[0,1],color="#b5b4ae",lw=1,ls=":")
        for s,co,ls,l in ((q.unc,"#4a3aa7","-","Flip"),(1-q.conf,INK,"--","Low confidence")): p=roc_curve(y,s); a.plot(p[0],p[1],color=co,lw=1.6,ls=ls,label=l)
        a.text(.98,.03,f"Flip {roc_auc_score(y,q.unc):.2f}\nConf. {roc_auc_score(y,1-q.conf):.2f}",ha="right",va="bottom",fontsize=8); ttl(a,n); a.set(xlim=(0,1),ylim=(0,1.02)); a.set_xticks([0,.5,1],["0","0.5","1"]); a.set_yticks([0,.5,1],["0","0.5","1"] if k==0 else [""]*3); a.grid(color=GR,lw=.7)
        if k==0: a.set_ylabel("False positives flagged"); a0=a
    f.text(.53,.588,"True positives flagged",ha="center"); f.legend(*a0.get_legend_handles_labels(),ncol=2,loc="center",bbox_to_anchor=(.53,.552))
    cl=["0.25–0.40","0.40–0.55","0.55–0.70","0.70–0.85","0.85–1"]; ul=["< 0.05","0.05–0.1","0.1–0.2","0.2–0.6","No match"]; G={0:0,1:1,2:2,3:3,4:3,5:4}; Z=np.full((5,5),np.nan); M=np.zeros((5,5),int); B=np.zeros((5,5))
    for k,(v,n) in N["tta"].items(): i,j=map(int,k.split("|")); M[G[j],i]+=n; B[G[j],i]+=v*n
    Z=np.where(M>=20,B/np.maximum(M,1),np.nan); assert M.sum()==len(t); a=f.add_axes([.0,.0,.47,.52],projection="3d"); bars(a,Z.T,RD); a3(a,27,-57,("","",""),zoom=.84); a.set_xticks(range(5),["0.25","0.40","0.55","0.70","0.85"]); a.set_yticks(range(5),["< 0.05","0.05","0.1","0.2","None"]); a.set_zlim(0,1); a.set_zticks([0,.5,1],["0","0.5","1"]); a.set_xlabel("Confidence",labelpad=-1); a.set_ylabel("Flip disagreement",labelpad=2); a.text2D(.93,.86,"Share false",transform=a.transAxes,ha="center"); f.text(.015,.5,"e",fontsize=9,fontweight="bold")
    h=f.add_axes([.6,.115,.385,.365]); heat(h,np.nan_to_num(Z,nan=0)*np.where(np.isnan(Z),np.nan,1),RD,["0.25–\n0.40","0.40–\n0.55","0.55–\n0.70","0.70–\n0.85","0.85–\n1"],ul,txt=[[f"{Z[i,j]:.2f}\n({M[i,j]:,})" for j in range(5)] for i in range(5)])
    h.set_xlabel("Confidence"); h.set_ylabel("Flip disagreement"); ttl(h,"f"); print("cells hidden",[(cl[j],ul[i],M[i,j]) for i in range(5) for j in range(5) if 0<M[i,j]<20]); save(f,"Fig9")
F9=pd.read_csv(H+"/../eigencam_fix/results/results/faithfulness_fix.csv",dtype={"seq":str}); CO=(("car","Car"),("person","Person"),("bicycle","Bicycle"))
def curves():
    f,ax=plt.subplots(2,3,figsize=(W,4.3),sharex=True,sharey=True); x=np.linspace(0,100,21)
    for i,(cv,yl) in enumerate((("curve_ins","insertion"),("curve_del","deletion"))):
        for j,(k,n) in enumerate(CO):
            a=ax[i,j]
            for s,c,ls,l in (("eigencam","#2a78d6","-","Eigen-CAM"),("random",INK,"--","Random map"),("box","#eb6834",":","Distance from box (positive control)")): a.plot(x,np.mean([json.loads(q) for q in F9[(F9.coco==k)&(F9.saliency==s)][cv]],axis=0),color=c,ls=ls,lw=1.8,label=l)
            ttl(a,f"{'abcdef'[i*3+j]}  {n}, {yl}"); a.grid(color=GR,lw=.7); a.set(ylim=(0,.8),xlim=(0,100),xlabel="Pixels blurred (%)" if i else "Pixels restored (%)")
        ax[i,0].set_ylabel("Mean detection confidence")
    f.tight_layout(rect=(0,.05,1,1)); leg(f,ax[0,0],3); save(f,"Fig10")
def faith():
    w=F9.pivot(index=["seq","frame","coco","conf0"],columns="saliency",values=["ins_auc","del_auc"]); f,ax=plt.subplots(1,2,figsize=(W,3.1),sharey=True); r=np.random.default_rng(0); CK=dict(car="car",person="pedestrian",bicycle="cyclist")
    for a,(q,n) in zip(ax,(("ins_auc","a  Insertion"),("del_auc","b  Deletion"))):
        d=(w[q].eigencam-w[q].random).reset_index(name="d"); a.axhline(0,color=MUT,lw=1)
        for i,(k,nm) in enumerate(CO):
            v=d[d.coco==k].d.values; assert len(v)==100; c=CC[CK[k]]; p=a.violinplot(v,[i],widths=.8,showextrema=False)
            for b in p["bodies"]: b.set_facecolor([x+(1-x)*.72 for x in to_rgb(c)]); b.set_edgecolor("none"); b.set_alpha(1)
            a.plot(i-.2+r.uniform(-.1,.1,100),v,"o",ms=2.6,color=c,mew=0); e=E[f"eigencam|{k}|{q}"]; assert abs(e["diff"]-v.mean())<1e-9; a.plot([i+.13]*2,e["ci"],color=INK,lw=2); a.plot(i+.13,v.mean(),"D",ms=5.5,color=INK,mec="white",mew=.7); a.text(i+.2,v.mean(),m_(v.mean(),3),va="center",fontsize=8,bbox=dict(fc="white",ec="none",pad=.6),zorder=5)
        a.set_xticks(range(3),[n_ for _,n_ in CO]); a.grid(axis="y",color=GR,lw=.7); ttl(a,n); a.set_xlabel("higher is better" if q=="ins_auc" else "lower is better")
    ax[0].set_ylabel("Area, Eigen-CAM minus random map"); f.tight_layout(); save(f,"Fig11")
def tests():
    sys.path.insert(0,H); o=T["ols_yolov8n"]; e=lambda k:[E[f"eigencam|all|{k}"]["diff"],*E[f"eigencam|all|{k}"]["ci"]]; hp=E["holm"]; pv=lambda p:"< 0.001" if p<.001 else f"{p:.3f}" if p<.1 else f"{p:.2f}"
    r=[("P1","Average precision, car minus pedestrian",(.271,.191,.423)),("P2","Average precision, car minus cyclist",(.790,.618,.868)),("P3","Correlation of stability with recall",(T["P3_yolov8n"]["rho"],*T["P3_yolov8n"]["ci"])),("P4a","Stability, pedestrian minus car",o["pedestrian"]["adj"][:3]),("P4b","Stability, cyclist minus car",o["cyclist"]["adj"][:3]),("P5","Flip disagreement, AUROC minus 0.5",(.217,.194,.252)),("P6","Insertion area, Eigen-CAM minus random",e("ins_auc")),("P7","Deletion area, Eigen-CAM minus random",e("del_auc"))]
    f,a=plt.subplots(figsize=(W,3.3)); a.axvline(0,color=MUT,lw=1)
    for i,(k,n,(v,lo,hi)) in enumerate(r): s=hp[k][1]<.05; c="#2a78d6" if s and k!="P7" else "#c65a24" if s else "#85837c"; a.plot([lo,hi],[i,i],color=c,lw=2,solid_capstyle="butt"); a.plot(v,i,"o" if s and k!="P7" else "X" if s else "o",ms=7.5,color=c if s else "white",mec=c if not s else "white",mew=1.5 if not s else .8); a.text(.98,i,f"{m_(v,3)} ({m_(lo,3)} to {m_(hi,3)})",va="center",fontsize=8); a.text(1.68,i,pv(hp[k][1]),va="center",fontsize=8)
    a.text(.98,-.95,"Estimate (95% CI)",fontsize=8,fontweight="bold",va="center"); a.text(1.68,-.95,"Adjusted p",fontsize=8,fontweight="bold",va="center"); a.set_yticks(range(8),[f"{k}  {n}" for k,n,_ in r]); a.tick_params(axis="y",length=0); a.set(ylim=(7.6,-1.4),xlim=(-.2,1.9)); a.set_xticks([0,.25,.5,.75],["0","0.25","0.50","0.75"]); a.grid(axis="x",color=GR,lw=.7); a.spines["left"].set_visible(False); a.set_xlabel("Estimate (0 = no difference or no relation)",x=.27)
    for mk,c,fc,l in (("o","white","#2a78d6","Significant"),("X","white","#c65a24","Significant, opposite direction"),("o","#85837c","white","Not significant")): a.plot([],[],mk,ms=7.5,mec=c,color=fc,mew=1.5 if fc=="white" else .8,label=l,ls="none")
    f.tight_layout(rect=(0,.07,1,1)); leg(f,a,3); save(f,"Fig6")
def supp():
    r=pd.read_csv(R+"/resolution.csv"); f,ax=plt.subplots(1,2,figsize=(W,2.9),sharey=True)
    for a,(m,n) in zip(ax,(("yolov8n","a  YOLOv8n"),("yolo26n","b  YOLO26n"))):
        for c in CL: q=r[(r.model==m)&(r.cls==c)]; a.plot(q.imgsz,q.recall25,"-"+MK[c],color=CC[c],lw=1.8,ms=6.5,mec="white",mew=.8,label=NM[c])
        a.set_xticks(SZ); a.set_ylim(0,1); a.grid(axis="y",color=GR,lw=.7); a.set_xlabel("Input size (px)"); ttl(a,n)
    ax[0].set_ylabel("Recall at confidence 0.25"); f.tight_layout(rect=(0,.08,1,1)); leg(f,ax[0],3); save(f,"FigS1")
    f,ax=plt.subplots(1,4,figsize=(W,2.6),sharey=True); q=np.linspace(0,1,201)
    for a,m,t in zip(ax,MN,"abcd"):
        for c in CL: y=np.array(N["pr"][f"{m}|{c}"]); k=y>0; a.plot(q[k],y[k],color=CC[c],lw=1.6); a.plot(*N["pr"][f"{m}|{c}|op"],MK[c],ms=6.5,color=CC[c],mec="white",mew=.8,label=NM[c],ls="none")
        ttl(a,f"{t}  {MN[m]}"); a.set(xlim=(0,1),ylim=(0,1.03),xlabel="Recall"); a.set_xticks([0,.5,1],["0","0.5","1"]); a.grid(color=GR,lw=.7)
    ax[0].set_ylabel("Precision"); f.tight_layout(rect=(0,.09,1,1),w_pad=.8); leg(f,ax[0],3); save(f,"FigS2")
    sq=[f"{i:04d}" for i in range(21)]; Z=np.array([[N["seq_ap"].get(f"{c}|{s}",np.nan) for s in sq] for c in CL[::-1]]); f,a=plt.subplots(figsize=(W,1.9)); heat(a,Z,SQ,[s[2:] for s in sq],[NM[c] for c in CL[::-1]]); a.set_xlabel("KITTI sequence"); f.tight_layout(); save(f,"FigS3")
    P=pd.read_csv(A+"/tss_pairs_yolov8n.csv.gz"); Q=pd.read_csv(R+"/tss_pairs_gt.csv.gz"); f,ax=plt.subplots(1,3,figsize=(W,2.7),sharey=True); b=np.linspace(0,1,41)
    for a,c,t in zip(ax,CL,"abc"):
        for d,co,ls,l in ((P,CC[c],"-","Detector boxes"),(Q,INK,"--","Annotated boxes")): v=d[d.cls==c].iou.values; a.hist(v,b,weights=np.full(len(v),100/len(v)),histtype="step",color=co,ls=ls,lw=1.6,label=l)
        ttl(a,f"{t}  {NM[c]}"); a.grid(color=GR,lw=.7); a.set(xlim=(0,1),xlabel="Overlap between frames")
    ax[0].set_ylabel("Share of pairs (%)"); h=[plt.Line2D([],[],color=MUT,ls=l,lw=1.6) for l in("-","--")]; f.tight_layout(rect=(0,.09,1,1)); f.legend(h,["Detector boxes (class colour)","Annotated boxes"],ncol=2,loc="lower center"); save(f,"FigS4")
    print("GT TSS check",{c:round(Q[Q.cls==c].iou.mean()-T["gt_tss"][c],9) for c in CL})
if __name__=="__main__":
    for g in (perf,recall3d,stab3d,gap,flip,curves,faith,tests,supp): g()
