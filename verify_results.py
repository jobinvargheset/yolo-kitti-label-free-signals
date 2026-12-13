"""Recompute the main numbers of the article from the saved per-item files. Needs no KITTI files, images or GPU."""
import json, os
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(H, "analysis"); bad = 0
T, E = (json.load(open(os.path.join(A, f + ".json"))) for f in ("tracking", "eigencam"))
def check(name, got, want, tol=1e-6):
    global bad; ok = abs(got - want) <= tol; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f} (saved {want:.4f})")

ap = pd.read_csv(os.path.join(A, "ind_ap.csv")).set_index(["model", "cls"]).ap50
check("P1 AP, car minus pedestrian", ap["yolov8n", "car"] - ap["yolov8n", "pedestrian"], 0.271, 5e-4)
check("P2 AP, car minus cyclist", ap["yolov8n", "car"] - ap["yolov8n", "cyclist"], 0.790, 5e-4)

u = pd.read_csv(os.path.join(A, "units_fixed.csv"), dtype={"seq": str}); u = u[(u.model == "yolov8n") & (u.n_gt >= 20) & (u.n_pairs >= 10)]
check("P3 rank correlation of stability and recall", stats.spearmanr(u.tss, u.recall)[0], T["P3_yolov8n"]["rho"])

p = pd.read_csv(os.path.join(A, "tss_pairs_yolov8n.csv.gz"), dtype={"seq": str}); p = p[p.h > 0]
f = smf.ols("iou~C(cls,Treatment('car'))+np.log(h)", p).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(p.seq)[0]))
for t, c in (("P4a", "pedestrian"), ("P4b", "cyclist")):
    k = f"C(cls, Treatment('car'))[T.{c}]"; w = T["ols_yolov8n"][c]["adj"]
    check(f"{t} stability, {c} minus car", f.params[k], w[0]); check(f"{t} p value", f.pvalues[k], w[3])

t = pd.read_csv(os.path.join(A, "tta_status_fixed.csv.gz")); r = stats.rankdata(t.unc); fp = t.status.values == 0; n = fp.sum(); m = len(t) - n
check("P5 area under the curve of flip disagreement", (r[fp].sum() - n * (n + 1) / 2) / (n * m), 0.717, 5e-4)

z = pd.read_csv(os.path.join(H, "eigencam_fix", "results", "results", "faithfulness_fix.csv"), dtype={"seq": str})
w = {s: x.set_index(["seq", "frame", "coco", "conf0"]).sort_index() for s, x in z.groupby("saliency")}
for t, k in (("P6", "ins_auc"), ("P7", "del_auc")):
    d = w["eigencam"][k] - w["random"][k]; s = E[f"eigencam|all|{k}"]
    check(f"{t} Eigen-CAM minus random, {k}", d.mean(), s["diff"]); check(f"{t} p value", stats.wilcoxon(d).pvalue, s["p"])
e = w["eigencam"].reset_index(); car = e.coco == "car"
check("P8 median insertion area, car", e[car].ins_auc.median(), E["P8"]["car"]); check("P8 median insertion area, person and bicycle", e[~car].ins_auc.median(), E["P8"]["vru"])

raw = {k: v[0] for k, v in E["holm"].items()}; run = 0
for i, k in enumerate(sorted(raw, key=raw.get)): run = max(run, (9 - i) * raw[k]); check(f"{k} Holm-adjusted p", min(1, run), E["holm"][k][1])
print("All checks passed" if not bad else f"{bad} checks FAILED"); raise SystemExit(bool(bad))
