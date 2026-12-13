"""P6, P7, P8 from the repeated Eigen-CAM stage, then Holm over all nine tests. Written before the repeat finished (eigencam_fix/FIX_NOTE.md).
Usage: python eigencam.py <faithfulness csv> [out.json]"""
import sys,os,json,numpy as np,pandas as pd,statsmodels.formula.api as smf; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); F=pd.read_csv(sys.argv[1],dtype={"seq":str}); out=sys.argv[2] if len(sys.argv)>2 else H+"/eigencam.json"; J={}; rs=np.random.RandomState(7); K=("ins_auc","del_auc"); CL=("all","car","person","bicycle")
W={s:x.set_index(["seq","frame","coco","conf0"]).sort_index() for s,x in F.groupby("saliency")}; R=W["random"]; E=W["eigencam"]; assert all((x.index==R.index).all() for x in W.values())
def boot(D,c):
    S=[v[c].values for _,v in D.groupby("seq")]; return list(map(float,np.percentile([np.concatenate([S[i] for i in rs.randint(len(S),size=len(S))]).mean() for _ in range(2000)],[2.5,97.5])))
for s,x in W.items():
    D=(x[list(K)]-R[list(K)]).reset_index(); 
    for c in CL:
        q=D if c=="all" else D[D.coco==c]; z=x.reset_index(); z=z if c=="all" else z[z.coco==c]
        for k in K: J[f"{s}|{c}|{k}"]=dict(mean=float(z[k].mean()),median=float(z[k].median()),n=len(q),seqs=int(q.seq.nunique()),**({} if s=="random" else dict(diff=float(q[k].mean()),ci=boot(q,k),p=float(stats.wilcoxon(q[k]).pvalue))))
vru=lambda x:x.reset_index().coco.ne("car").values
a,b=E.ins_auc.values[~vru(E)],E.ins_auc.values[vru(E)]; J["P8"]=dict(car=float(np.median(a)),vru=float(np.median(b)),p=float(stats.mannwhitneyu(a,b).pvalue)); a,b=R.ins_auc.values[~vru(R)],R.ins_auc.values[vru(R)]; J["P8_random"]=dict(car=float(np.median(a)),vru=float(np.median(b)))
for s in W:
    if s=="random": continue
    D=(W[s][list(K)]-R[list(K)]).reset_index(); D["h"]=R.h.values; D["car"]=(D.coco=="car").astype(int)
    for k in K:
        for nm,f in (("raw",f"{k}~car"),("adj",f"{k}~car+conf0+np.log(h)")): m=smf.ols(f,D).fit(cov_type="cluster",cov_kwds=dict(groups=pd.factorize(D.seq)[0])); J[f"contrast|{s}|{k}|{nm}"]=[float(m.params["car"]),*map(float,m.conf_int().loc["car"]),float(m.pvalues["car"])]
T=json.load(open(H+"/tracking.json")); P={k:v[0] for k,v in T["holm"].items()}; P.update(P6=J["eigencam|all|ins_auc"]["p"],P7=J["eigencam|all|del_auc"]["p"],P8=J["P8"]["p"]); run=0; J["holm"]={}
for i,x in enumerate(sorted(P,key=P.get)): run=max(run,(9-i)*P[x]); J["holm"][x]=[P[x],min(1.,run)]
if "yc" in F: 
    st=lambda s:[next((i*5 for i,v in enumerate(json.loads(q)) if v<.5*json.loads(q)[0]),105) for q in W[s].curve_del]; J["drop_vs_y"]={s:{c:float(stats.spearmanr(np.array(st(s))[W[s].reset_index().coco==c],W[s].yc.values[W[s].reset_index().coco==c])[0]) for c in CL[1:]} for s in W}; J["zero_share"]=E.groupby("coco").zero_share.median().to_dict()
json.dump(J,open(out,"w"),indent=1)
for k,v in J.items(): print(k,{a:(np.round(b,4).tolist() if not isinstance(b,dict) else b) for a,b in v.items()} if isinstance(v,dict) else np.round(v,4).tolist())
