"""Post hoc numbers quoted in the manuscript that are not in the other scripts (13 Dec 2026)."""
import os,json,numpy as np,pandas as pd,statsmodels.formula.api as smf; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; J={}
F=pd.read_csv(R+"/faithfulness.csv",dtype={"seq":str}); w=F.pivot_table(index=["seq","frame","coco","conf0","h"],columns="saliency",values=["ins_auc","del_auc"]).dropna()
D=pd.DataFrame({k:(w[k].eigencam-w[k].random).values for k in("ins_auc","del_auc")},index=w.index).reset_index(); D["car"]=(D.coco=="car").astype(int); cl=lambda x:dict(cov_type="cluster",cov_kwds=dict(groups=pd.factorize(x.seq)[0]))
for k in("ins_auc","del_auc"):
    for nm,f in(("raw",f"{k}~car"),("adj",f"{k}~car+conf0+np.log(h)")):
        m=smf.ols(f,D).fit(**cl(D)); J[f"{k}_car_minus_vru_{nm}"]=[m.params["car"],*m.conf_int().loc["car"],m.pvalues["car"]]
J["faith_desc"]=D.groupby("coco")[["conf0","h"]].median().to_dict("index"); J["faith_seqs"]=D.groupby("coco").seq.nunique().to_dict()
J["means"]={f"{a}|{b}":v for (a,b),v in F.groupby(["coco","saliency"])[["ins_auc","del_auc"]].mean().round(4).to_dict("index").items()}
for a in("car","person","bicycle"): x=D[D.coco==a]; J["share_eigen_better_"+a]=[float((x.ins_auc>0).mean()),float((x.del_auc<0).mean())]
# cluster bootstrap for P8 and for the P3-style contrast recall/det TSS vs GT TSS
U=pd.read_csv(H+"/units_fixed.csv",dtype={"seq":str}); rs=np.random.RandomState(5)
for m in U.model.unique():
    u=U[(U.model==m)&(U.n_gt>=20)&(U.n_pairs>=10)&U.gt_tss.notna()]; q=u.seq.unique(); r1=stats.spearmanr(u.tss,u.gt_tss)[0]; r2=stats.spearmanr(u.tss,u.recall)[0]; b=[]
    for _ in range(2000): z=pd.concat([u[u.seq==s] for s in rs.choice(q,len(q))]); a_,b_=stats.spearmanr(z.tss,z.gt_tss)[0],stats.spearmanr(z.tss,z.recall)[0]; b.append((a_,a_-b_))
    b=np.array(b); J["rho_motion_"+m]=[r1,*np.nanpercentile(b[:,0],[2.5,97.5]),len(u)]; J["rho_diff_"+m]=[r1-r2,*np.nanpercentile(b[:,1],[2.5,97.5])]
# ins/del curve sanity: full image kept must return the original confidence
c=F.assign(d0=F.curve_del.map(lambda s:json.loads(s)[0]),i1=F.curve_ins.map(lambda s:json.loads(s)[-1])); J["curve_end_abs_err_max"]=[float((c.d0-c.conf0).abs().max()),float((c.i1-c.conf0).abs().max()),float((c.d0-c.conf0).abs().median())]
g=pd.read_csv(R+"/gt.csv.gz",dtype={"seq":str}); v=g[g.valid&g.type.isin(["Car","Pedestrian","Cyclist"])]; J["frames_with_valid"]=int(v.drop_duplicates(["seq","frame"]).shape[0]); J["gt"]=v.groupby("type").agg(boxes=("h","size"),seqs=("seq","nunique"),h=("h","median")).to_dict("index")
json.dump(J,open(H+"/extra.json","w"),indent=1,default=float); print(json.dumps(J,indent=0,default=float))
