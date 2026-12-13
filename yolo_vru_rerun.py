# %% [markdown]
# # Paper 10 rerun: do label-free reliability signals find where YOLO fails on vulnerable road users?
# Pre-specified design: `DESIGN.md` (fixed 10 Dec 2026, before any result).
# Kaggle settings: **GPU T4** (CPU also works, slower), Internet **On**, input dataset **`leducnhuan/kitti-tracking`**.
# Re-running skips stages whose output files already exist in `results/`.

# %%
import os, sys, glob, json, time, math, traceback, subprocess, urllib.request
ON_KAGGLE = os.path.isdir("/kaggle/working")
if ON_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics>=8.4", "statsmodels"], check=False)
import numpy as np
import pandas as pd
import cv2
import torch
from scipy import stats

SMOKE = os.environ.get("VRU_SMOKE", "0") == "1"
OUT = os.environ.get("VRU_OUT", "/kaggle/working/results" if ON_KAGGLE else "./results")
WORK = os.environ.get("VRU_WORK", "/kaggle/working" if ON_KAGGLE else ".")
os.makedirs(OUT, exist_ok=True)
MODELS = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo26n.pt"]
PRIMARY = "yolov8n.pt"
IMGSZ = 640
RES_SWEEP = [320, 480, 640, 960, 1280]
RES_MODELS = ["yolov8n.pt", "yolo26n.pt"]
COCO = {0: "person", 1: "bicycle", 2: "car"}
CLASSES = ["car", "pedestrian", "cyclist"]
TTA_STRIDE = 3
N_FAITH = 6 if SMOKE else 100
N_BOOT = 200 if SMOKE else 2000
DEVICE = 0 if torch.cuda.is_available() else "cpu"
T0 = time.time()
LOG = open(os.path.join(OUT, "log.txt"), "a", buffering=1)
def log(*a):
    s = time.strftime("%H:%M:%S") + f" [{(time.time()-T0)/3600:.2f}h] " + " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n")

def mname(m): return m.replace(".pt", "")
def done(f): return os.path.exists(os.path.join(OUT, f))

def find_kitti():
    env = os.environ.get("VRU_KITTI")
    if env: return env
    hits = glob.glob("/kaggle/input/**/training/label_02", recursive=True)
    if not hits: raise FileNotFoundError("KITTI tracking not found: add Kaggle dataset leducnhuan/kitti-tracking as input")
    return os.path.dirname(os.path.dirname(hits[0]))

KITTI = find_kitti()
LABEL_DIR = os.path.join(KITTI, "training", "label_02")
IMG_DIR = os.path.join(KITTI, "training", "image_02")
SEQS = sorted(os.path.splitext(f)[0] for f in os.listdir(LABEL_DIR) if f.endswith(".txt"))
if SMOKE: SEQS = SEQS[:4]
log(f"SMOKE={SMOKE} KITTI={KITTI} seqs={len(SEQS)} device={DEVICE} torch={torch.__version__}")

def frames_of(seq):
    fs = sorted(glob.glob(os.path.join(IMG_DIR, seq, "*.png")))
    return fs[:40] if SMOKE else fs

# %% [markdown]
# ## Ground truth

# %%
def load_gt():
    p = os.path.join(OUT, "gt.csv.gz")
    if os.path.exists(p): return pd.read_csv(p, dtype={"seq": str})
    rows = []
    for seq in SEQS:
        for line in open(os.path.join(LABEL_DIR, seq + ".txt")):
            t = line.split()
            if len(t) < 10: continue
            fr, tid, typ, trunc, occ = int(t[0]), int(t[1]), t[2], float(t[3]), int(float(t[4]))
            x1, y1, x2, y2 = map(float, t[6:10])
            rows.append(dict(seq=seq, frame=fr, tid=tid, type=typ, trunc=trunc, occ=occ, x1=x1, y1=y1, x2=x2, y2=y2))
    g = pd.DataFrame(rows)
    nfr = {s: len(frames_of(s)) for s in SEQS}
    g = g[g.frame < g.seq.map(nfr)]
    g["h"] = g.y2 - g.y1
    g["valid"] = (g.h >= 25) & (g.occ <= 1) & (g.trunc <= 1)
    g.to_csv(p, index=False)
    return g

TYPE2CLS = {"Car": "car", "Pedestrian": "pedestrian", "Cyclist": "cyclist"}
IGNORE_FOR = {"car": {"Van", "Truck", "Tram", "Misc", "DontCare"},
              "pedestrian": {"Person_sitting", "Cyclist", "DontCare"},
              "cyclist": {"DontCare"}}

def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)[:, None, :]; b = np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    aa = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]); bb = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(aa + bb - inter, 1e-9)

def ioa_mat(a, b):
    """share of each a-box inside each b-box"""
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)[:, None, :]; b = np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    return iw * ih / np.maximum((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]), 1e-9)

# %% [markdown]
# ## Stage 1: detections, flip-TTA and tracking for each model

# %%
def predict_frames(model, files, conf, imgsz=IMGSZ, batch=16):
    out, lat = [], []
    for i in range(0, len(files), batch):
        rs = model.predict(files[i:i + batch], conf=conf, imgsz=imgsz, classes=[0, 1, 2], max_det=100,
                           device=DEVICE, verbose=False)
        for f, r in zip(files[i:i + batch], rs):
            b = r.boxes
            fr = int(os.path.splitext(os.path.basename(f))[0]) if isinstance(f, str) else i
            for xyxy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                out.append((fr, k, float(c), *map(float, xyxy)))
            lat.append(r.speed.get("inference", np.nan))
    return out, lat

def stage_detect(mfile, imgsz=IMGSZ, tag=None):
    from ultralytics import YOLO
    tag = tag or mname(mfile)
    fn = f"dets_{tag}.csv.gz"
    if done(fn): return
    model = YOLO(mfile); rows, lats = [], []
    for seq in SEQS:
        d, lat = predict_frames(model, frames_of(seq), 0.01, imgsz)
        rows += [(seq, *x) for x in d]; lats += lat
    pd.DataFrame(rows, columns=["seq", "frame", "coco", "conf", "x1", "y1", "x2", "y2"]).to_csv(os.path.join(OUT, fn), index=False)
    pd.DataFrame([dict(model=mname(mfile), imgsz=imgsz, device=str(DEVICE), median_ms=float(np.nanmedian(lats)),
                       mean_ms=float(np.nanmean(lats)), n=len(lats))]).to_csv(
        os.path.join(OUT, "latency.csv"), mode="a", header=not done("latency.csv"), index=False)
    log(f"  dets {tag}: {len(rows)} boxes, median {np.nanmedian(lats):.1f} ms")

def stage_tta(mfile):
    from ultralytics import YOLO
    fn = f"tta_{mname(mfile)}.csv.gz"
    if done(fn): return
    model = YOLO(mfile); rows = []
    for seq in SEQS:
        files = frames_of(seq)[::TTA_STRIDE]
        for f in files:
            im = cv2.imread(f); W = im.shape[1]; fr = int(os.path.splitext(os.path.basename(f))[0])
            r0, r1 = model.predict([im, cv2.flip(im, 1)], conf=0.15, imgsz=IMGSZ, classes=[0, 1, 2], max_det=100,
                                   device=DEVICE, verbose=False)
            for view, r in (("orig", r0), ("flip", r1)):
                for xyxy, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    x1, y1, x2, y2 = map(float, xyxy)
                    if view == "flip": x1, x2 = W - x2, W - x1
                    rows.append((seq, fr, view, k, float(c), x1, y1, x2, y2))
    pd.DataFrame(rows, columns=["seq", "frame", "view", "coco", "conf", "x1", "y1", "x2", "y2"]).to_csv(os.path.join(OUT, fn), index=False)
    log(f"  tta {mname(mfile)}: {len(rows)} boxes")

def track_source(model, source, conf=0.1):
    rows = []
    for i, r in enumerate(model.track(source=source, stream=True, persist=False, tracker="bytetrack.yaml", conf=conf,
                                       imgsz=IMGSZ, classes=[0, 1, 2], device=DEVICE, verbose=False)):
        b = r.boxes
        if b.id is None: continue
        p = getattr(r, "path", "")
        fr = int(os.path.splitext(os.path.basename(p))[0]) if p and p.endswith(".png") else i
        for xyxy, c, k, tid in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.id.cpu().numpy().astype(int)):
            rows.append((fr, int(tid), k, float(c), *map(float, xyxy)))
    return rows

def stage_track(mfile):
    from ultralytics import YOLO
    fn = f"tracks_{mname(mfile)}.csv.gz"
    if done(fn): return
    rows = []
    for seq in SEQS:
        model = YOLO(mfile)  # fresh tracker per sequence
        files = frames_of(seq)
        src = files if SMOKE else os.path.join(IMG_DIR, seq)
        rows += [(seq, *x) for x in track_source(model, src)]
    pd.DataFrame(rows, columns=["seq", "frame", "tid", "coco", "conf", "x1", "y1", "x2", "y2"]).to_csv(os.path.join(OUT, fn), index=False)
    log(f"  tracks {mname(mfile)}: {len(rows)} boxes")

# %% [markdown]
# ## Evaluation against ground truth

# %%
def to_kitti_preds(d):
    """Per frame: car / pedestrian / cyclist predictions from COCO person/bicycle/car boxes (cyclist merge rule)."""
    out = []
    for (seq, fr), g in d.groupby(["seq", "frame"], sort=False):
        P = g[g.coco == 0]; B = g[g.coco == 1]; C = g[g.coco == 2]
        for _, r in C.iterrows(): out.append((seq, fr, "car", r.conf, r.x1, r.y1, r.x2, r.y2))
        used = set()
        if len(B) and len(P):
            pb = P[["x1", "y1", "x2", "y2"]].values; bb = B[["x1", "y1", "x2", "y2"]].values
            iou = iou_mat(bb, pb); ioa = ioa_mat(pb, bb).T  # (nb, np): share of person inside bike
            for i in np.argsort(-B.conf.values):
                ok = (iou[i] >= 0.1) | (ioa[i] >= 0.3)
                ok[list(used)] = False
                if not ok.any(): continue
                j = int(np.argmax(np.where(ok, iou[i] + ioa[i], -1))); used.add(j)
                x1 = min(bb[i, 0], pb[j, 0]); y1 = min(bb[i, 1], pb[j, 1]); x2 = max(bb[i, 2], pb[j, 2]); y2 = max(bb[i, 3], pb[j, 3])
                out.append((seq, fr, "cyclist", B.conf.values[i], x1, y1, x2, y2))
        for j, (_, r) in enumerate(P.iterrows()):
            if j not in used: out.append((seq, fr, "pedestrian", r.conf, r.x1, r.y1, r.x2, r.y2))
    return pd.DataFrame(out, columns=["seq", "frame", "cls", "conf", "x1", "y1", "x2", "y2"])

def match_frame(pred, gt_valid, gt_ignore, thr):
    """pred: array (n,5) [conf,x1,y1,x2,y2]. Returns status per pred (1 TP, 0 FP, -1 ignore) and matched GT index."""
    order = np.argsort(-pred[:, 0]); status = np.zeros(len(pred), int); gidx = -np.ones(len(pred), int)
    taken = np.zeros(len(gt_valid), bool)
    iou_v = iou_mat(pred[:, 1:], gt_valid); iou_i = iou_mat(pred[:, 1:], gt_ignore); ioa_i = ioa_mat(pred[:, 1:], gt_ignore)
    for i in order:
        if len(gt_valid):
            cand = np.where(~taken, iou_v[i], -1); j = int(np.argmax(cand))
            if cand[j] >= thr:
                taken[j] = True; status[i] = 1; gidx[i] = j; continue
        if len(gt_ignore) and (iou_i[i].max() >= 0.5 or ioa_i[i].max() >= 0.5): status[i] = -1
    return status, gidx

def evaluate(kp, gt, thr=0.5):
    """Returns per-prediction status table and n_pos per (seq, cls)."""
    recs, npos = [], {}
    gtg = {k: v for k, v in gt.groupby(["seq", "frame"])}
    kpg = {k: v for k, v in kp.groupby(["seq", "frame"])}
    for seq in SEQS:
        nfr = len(frames_of(seq))
        for fr in range(nfr):
            G = gtg.get((seq, fr)); Pp = kpg.get((seq, fr))
            for c in CLASSES:
                if G is not None:
                    gv = G[(G.type.map(TYPE2CLS) == c) & G.valid]
                    gi = G[((G.type.map(TYPE2CLS) == c) & ~G.valid) | G.type.isin(IGNORE_FOR[c])]
                else:
                    gv = gi = pd.DataFrame(columns=["x1", "y1", "x2", "y2", "tid"])
                npos[(seq, c)] = npos.get((seq, c), 0) + len(gv)
                if Pp is None: continue
                pc = Pp[Pp.cls == c]
                if not len(pc): continue
                st, gi_idx = match_frame(pc[["conf", "x1", "y1", "x2", "y2"]].values.astype(float),
                                         gv[["x1", "y1", "x2", "y2"]].values.astype(float), gi[["x1", "y1", "x2", "y2"]].values.astype(float), thr)
                tids = gv.tid.values
                for k in range(len(pc)):
                    recs.append((seq, fr, c, float(pc.conf.values[k]), int(st[k]), int(tids[gi_idx[k]]) if gi_idx[k] >= 0 else -1,
                                 float(pc.y2.values[k] - pc.y1.values[k])))
    return pd.DataFrame(recs, columns=["seq", "frame", "cls", "conf", "status", "gt_tid", "h"]), npos

def ap_from(st, n_pos):
    st = st[st.status >= 0].sort_values("conf", ascending=False)
    if n_pos == 0: return np.nan
    tp = st.status.values.cumsum(); fp = (1 - st.status.values).cumsum()
    rec = tp / n_pos; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))

def ap_table(st, npos, seqs=None):
    seqs = seqs if seqs is not None else SEQS
    out = {}
    for c in CLASSES:
        n = sum(npos.get((s, c), 0) for s in seqs)
        out[c] = ap_from(st[(st.cls == c) & st.seq.isin(seqs)], n)
    return out

def recall_at(st, npos, c, seqs, conf=0.25):
    n = sum(npos.get((s, c), 0) for s in seqs)
    if n == 0: return np.nan
    return float(((st.cls == c) & st.seq.isin(seqs) & (st.status == 1) & (st.conf >= conf)).sum() / n)

def cluster_boot_diff(st, npos, c1, c2, n_boot=N_BOOT, seed=0):
    rs = np.random.RandomState(seed); seqs = np.array(SEQS); vals = []
    base = ap_table(st, npos); obs = base[c1] - base[c2]
    for _ in range(n_boot):
        samp = list(rs.choice(seqs, len(seqs), replace=True))
        # duplicate sequences by renaming
        parts, np2 = [], {}
        for k, s in enumerate(samp):
            parts.append(st[st.seq == s].assign(seq=f"{s}_{k}"))
            for c in CLASSES: np2[(f"{s}_{k}", c)] = npos.get((s, c), 0)
        bst = pd.concat(parts) if parts else st.iloc[:0]
        a = ap_table(bst, np2, [f"{s}_{k}" for k, s in enumerate(samp)])
        if not (np.isnan(a[c1]) or np.isnan(a[c2])): vals.append(a[c1] - a[c2])
    vals = np.array(vals)
    if len(vals) < 10: return obs, np.nan, np.nan, np.nan
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return obs, np.percentile(vals, 2.5), np.percentile(vals, 97.5), max(p, 1 / len(vals))

# %% [markdown]
# ## Temporal stability (detector tracks and ground-truth tracks)

# %%
def track_pairs(tr):
    m = {0: "pedestrian", 1: "cyclist", 2: "car"}
    rows = []
    for (seq, tid), g in tr.groupby(["seq", "tid"]):
        g = g.sort_values("frame"); f = g.frame.values; B = g[["x1", "y1", "x2", "y2"]].values
        cls = m[int(g.coco.mode().iloc[0])]
        for i in range(len(g) - 1):
            if f[i + 1] - f[i] == 1:
                rows.append((seq, cls, float(iou_mat(B[i:i + 1], B[i + 1:i + 2])[0, 0]),
                             float((B[i, 3] - B[i, 1] + B[i + 1, 3] - B[i + 1, 1]) / 2)))
    return pd.DataFrame(rows, columns=["seq", "cls", "iou", "h"])

def gt_pairs(gt):
    rows = []
    g2 = gt[gt.valid & gt.type.isin(TYPE2CLS.keys())]
    for (seq, tid), g in g2.groupby(["seq", "tid"]):
        g = g.sort_values("frame"); f = g.frame.values; B = g[["x1", "y1", "x2", "y2"]].values; cls = TYPE2CLS[g.type.iloc[0]]
        for i in range(len(g) - 1):
            if f[i + 1] - f[i] == 1:
                rows.append((seq, cls, float(iou_mat(B[i:i + 1], B[i + 1:i + 2])[0, 0]), float((B[i, 3] - B[i, 1] + B[i + 1, 3] - B[i + 1, 1]) / 2)))
    return pd.DataFrame(rows, columns=["seq", "cls", "iou", "h"])

def gt_flicker(st, gt, conf=0.25):
    det = st[(st.status == 1) & (st.conf >= conf)][["seq", "frame", "cls", "gt_tid"]].drop_duplicates()
    hit = set(zip(det.seq, det.frame, det.gt_tid))
    rows = []
    g2 = gt[gt.valid & gt.type.isin(TYPE2CLS.keys())]
    for (seq, tid), g in g2.groupby(["seq", "tid"]):
        f = np.sort(g.frame.values); s = np.array([(seq, x, tid) in hit for x in f])
        cons = np.diff(f) == 1
        if cons.sum() == 0: continue
        rows.append((seq, TYPE2CLS[g.type.iloc[0]], tid, float((s[1:] != s[:-1])[cons].mean()), float(s.mean()), float(g.h.mean())))
    return pd.DataFrame(rows, columns=["seq", "cls", "tid", "flicker", "hit_rate", "h"])

# %% [markdown]
# ## Flip-TTA uncertainty vs ground-truth status

# %%
def tta_status(tta, gt):
    rows = []
    gtg = {k: v for k, v in gt.groupby(["seq", "frame"])}
    for (seq, fr), g in tta.groupby(["seq", "frame"]):
        o = g[(g.view == "orig")]; f = g[g.view == "flip"]
        G = gtg.get((seq, fr))
        for k in (0, 1, 2):
            ok = o[o.coco == k]; fk = f[f.coco == k]
            if not len(ok): continue
            ob = ok[["x1", "y1", "x2", "y2"]].values; fb = fk[["x1", "y1", "x2", "y2"]].values
            iou = iou_mat(ob, fb); unc = np.ones(len(ok)); used = set()
            for i in np.argsort(-ok.conf.values):
                cand = np.where([j not in used for j in range(len(fk))], iou[i], -1) if len(fk) else np.array([-1])
                j = int(np.argmax(cand))
                if len(fk) and cand[j] > 0.5: unc[i] = abs(ok.conf.values[i] - fk.conf.values[j]); used.add(j)
            # GT status at conf >= 0.25
            typ = {0: "Pedestrian", 1: "Cyclist", 2: "Car"}[k]
            gv = G[(G.type == typ) & G.valid] if G is not None else None
            gign = G[(G.type == typ) & ~G.valid | G.type.isin({0: {"Person_sitting", "Cyclist", "DontCare"}, 1: {"DontCare"},
                                                               2: {"Van", "Truck", "Tram", "Misc", "DontCare"}}[k])] if G is not None else None
            sel = ok.conf.values >= 0.25
            if not sel.any(): continue
            pr = np.c_[ok.conf.values[sel], ob[sel]]
            if k == 1:  # bicycle vs Cyclist GT: >= 50 % of bicycle box inside a Cyclist box
                st = np.zeros(sel.sum(), int)
                if gv is not None and len(gv):
                    a = ioa_mat(ob[sel], gv[["x1", "y1", "x2", "y2"]].values); st = (a.max(1) >= 0.5).astype(int)
            else:
                empty = np.zeros((0, 4))
                st, _ = match_frame(pr, gv[["x1", "y1", "x2", "y2"]].values if gv is not None else empty,
                                    gign[["x1", "y1", "x2", "y2"]].values if gign is not None else empty, 0.5)
            for c, u, s, h in zip(ok.conf.values[sel], unc[sel], st, ob[sel, 3] - ob[sel, 1]):
                rows.append((seq, fr, COCO[k], float(c), float(u), int(s), float(h)))
    return pd.DataFrame(rows, columns=["seq", "frame", "coco", "conf", "unc", "status", "h"])

def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan

# %% [markdown]
# ## Eigen-CAM faithfulness (YOLOv8n) with a random-saliency control

# %%
def eigen_cam_map(yolo, img):
    """Eigen-CAM on the SPPF output for a 1242x375-type image; returns a map at image resolution in [0,1]."""
    net = yolo.model; net.eval()
    sppf = [m for m in net.model if type(m).__name__ == "SPPF"][0]
    H, W = img.shape[:2]; r = IMGSZ / max(H, W); nh, nw = int(round(H * r)), int(round(W * r))
    ph, pw = int(math.ceil(nh / 32) * 32), int(math.ceil(nw / 32) * 32)
    canvas = np.full((ph, pw, 3), 114, np.uint8); canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    x = torch.from_numpy(canvas[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    dev = next(net.parameters()).device; x = x.to(dev).to(next(net.parameters()).dtype)
    act = {}
    h = sppf.register_forward_hook(lambda m, i, o: act.__setitem__("a", o.detach()))
    with torch.no_grad(): net(x)
    h.remove()
    A = act["a"][0].float().cpu().numpy(); C, hh, ww = A.shape
    M = A.reshape(C, -1).T; Mc = M - M.mean(0)
    _, _, vt = np.linalg.svd(Mc, full_matrices=False)
    proj = Mc @ vt[0]
    if np.corrcoef(proj, M.sum(1))[0, 1] < 0: proj = -proj
    cam = proj.reshape(hh, ww); cam = np.maximum(cam, 0); cam = cam / (cam.max() + 1e-9)
    cam = cv2.resize(cam, (pw, ph))[:nh, :nw]
    return cv2.resize(cam, (W, H)), (hh, ww)

def faith_curves(yolo, img, box, coco, sal, steps=20):
    H, W = img.shape[:2]
    blur = cv2.GaussianBlur(img, (51, 51), 0)
    order = np.argsort(-sal.ravel(), kind="stable")
    n = order.size; ks = [int(round(n * s / steps)) for s in range(steps + 1)]
    imgs = []
    for mode in ("del", "ins"):
        for k in ks:
            m = np.zeros(n, bool); m[order[:k]] = True; m = m.reshape(H, W)[..., None]
            imgs.append(np.where(m, blur, img) if mode == "del" else np.where(m, img, blur))
    rs = yolo.predict(imgs, conf=0.01, imgsz=IMGSZ, classes=[coco], max_det=100, device=DEVICE, verbose=False, batch=len(imgs))
    sc = []
    for r in rs:
        b = r.boxes
        if len(b) == 0: sc.append(0.0); continue
        iou = iou_mat(b.xyxy.cpu().numpy(), np.array([box]))[:, 0]
        ok = iou >= 0.3
        sc.append(float(b.conf.cpu().numpy()[ok].max()) if ok.any() else 0.0)
    sc = np.array(sc).reshape(2, steps + 1); xs = np.linspace(0, 1, steps + 1)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return trap(sc[0], xs), trap(sc[1], xs), sc

def stage_faithfulness(gt):
    from ultralytics import YOLO
    if done("faithfulness.csv"): return
    yolo = YOLO(PRIMARY)
    d = pd.read_csv(os.path.join(OUT, f"dets_{mname(PRIMARY)}.csv.gz"), dtype={"seq": str})
    d = d[(d.frame % TTA_STRIDE == 0) & (d.conf >= 0.25)]
    tta = tta_status(d.assign(view="orig"), gt)  # reuse status logic on original view
    tp = tta[tta.status == 1]
    rs = np.random.RandomState(0); rows = []
    for coco_name, k in (("car", 2), ("person", 0), ("bicycle", 1)):
        pool = tp[tp.coco == coco_name]
        if not len(pool): continue
        # spread over sequences: round-robin sample
        pool = pool.sample(frac=1, random_state=1)
        pool = pool.assign(rk=pool.groupby("seq").cumcount()).sort_values("rk", kind="stable").head(N_FAITH)
        for _, r in pool.iterrows():
            f = os.path.join(IMG_DIR, r.seq, f"{int(r.frame):06d}.png"); img = cv2.imread(f)
            dd = d[(d.seq == r.seq) & (d.frame == r.frame) & (d.coco == k) & np.isclose(d.conf, r.conf)]
            if not len(dd): continue
            box = dd[["x1", "y1", "x2", "y2"]].values[0]
            cam, grid = eigen_cam_map(yolo, img)
            rnd = cv2.resize(rs.rand(*grid).astype(np.float32), (img.shape[1], img.shape[0]))
            for name, sal in (("eigencam", cam), ("random", rnd)):
                dele, ins, sc = faith_curves(yolo, img, box, k, sal)
                rows.append(dict(seq=r.seq, frame=int(r.frame), coco=coco_name, conf0=float(r.conf), h=float(r.h), saliency=name,
                                 del_auc=dele, ins_auc=ins, del_auc_norm=dele / max(r.conf, 1e-6), ins_auc_norm=ins / max(r.conf, 1e-6),
                                 curve_del=json.dumps(np.round(sc[0], 4).tolist()), curve_ins=json.dumps(np.round(sc[1], 4).tolist())))
        log(f"  faithfulness {coco_name}: {len(pool)} detections")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "faithfulness.csv"), index=False)

# %% [markdown]
# ## Intel video (label-free, as in the original paper) and CPU latency

# %%
def stage_intel():
    from ultralytics import YOLO
    if done("intel_tss.csv"): return
    vp = os.path.join(WORK, "person-bicycle-car-detection.mp4")
    if not os.path.exists(vp):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4", vp)
    rows = []
    for mf in MODELS:
        tr = pd.DataFrame([("intel", *x) for x in track_source(YOLO(mf), vp, conf=0.25)],
                          columns=["seq", "frame", "tid", "coco", "conf", "x1", "y1", "x2", "y2"])
        pr = track_pairs(tr)
        for c, g in pr.groupby("cls"):
            bs = [g.iou.sample(len(g), replace=True, random_state=b).mean() for b in range(N_BOOT)]
            rows.append(dict(model=mname(mf), cls=c, tss=g.iou.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                             n_pairs=len(g), median_h=g.h.median()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "intel_tss.csv"), index=False)
    log("Intel video done")

def stage_cpu_latency():
    from ultralytics import YOLO
    if done("latency_cpu.csv"): return
    files = frames_of(SEQS[0])[:20 if SMOKE else 100]; rows = []
    for mf in MODELS:
        m = YOLO(mf); m.predict(files[:3], device="cpu", verbose=False, imgsz=IMGSZ)
        lat = [r.speed["inference"] for f in files for r in m.predict(f, device="cpu", verbose=False, imgsz=IMGSZ)]
        rows.append(dict(model=mname(mf), imgsz=IMGSZ, device="cpu", median_ms=float(np.median(lat)), n=len(lat), threads=torch.get_num_threads()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "latency_cpu.csv"), index=False)

# %% [markdown]
# ## Analysis (pre-specified tests) — also runnable alone: `python yolo_vru_rerun.py --analyse`

# %%
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def md(df, index=False):
    try: return df.to_markdown(index=index)
    except ImportError: return "```\n" + df.to_string(index=index) + "\n```"

def analyse():
    import statsmodels.formula.api as smf
    gt = load_gt(); summary = {}
    ap_rows, seq_rows, unit_rows, flick_all = [], [], [], []
    st_by_model = {}
    for mf in MODELS:
        p = os.path.join(OUT, f"dets_{mname(mf)}.csv.gz")
        if not os.path.exists(p): continue
        kp = to_kitti_preds(pd.read_csv(p, dtype={"seq": str}))
        st, npos = evaluate(kp, gt, 0.5); st_by_model[mf] = (st, npos)
        a = ap_table(st, npos)
        st7, npos7 = evaluate(kp[kp.cls == "car"], gt, 0.7)
        for c in CLASSES:
            ap_rows.append(dict(model=mname(mf), cls=c, ap50=a[c], recall25=recall_at(st, npos, c, SEQS),
                                precision25=float(((st.cls == c) & (st.conf >= .25) & (st.status == 1)).sum() /
                                                  max(((st.cls == c) & (st.conf >= .25) & (st.status >= 0)).sum(), 1)),
                                n_gt=sum(npos.get((s, c), 0) for s in SEQS), car_ap70=ap_table(st7, npos7)["car"] if c == "car" else np.nan))
            for s in SEQS:
                if npos.get((s, c), 0) > 0:
                    seq_rows.append(dict(model=mname(mf), seq=s, cls=c, n_gt=npos[(s, c)], ap50=ap_table(st, npos, [s])[c],
                                         recall25=recall_at(st, npos, c, [s])))
        fl = gt_flicker(st, gt).assign(model=mname(mf)); flick_all.append(fl)
        tp_ = os.path.join(OUT, f"tracks_{mname(mf)}.csv.gz")
        if os.path.exists(tp_):
            pr = track_pairs(pd.read_csv(tp_, dtype={"seq": str})).assign(model=mname(mf), source="detector")
            pr.to_csv(os.path.join(OUT, f"tss_pairs_{mname(mf)}.csv.gz"), index=False)
            for (s, c), g in pr.groupby(["seq", "cls"]):
                n = npos.get((s, c), 0)
                unit_rows.append(dict(model=mname(mf), seq=s, cls=c, tss=g.iou.mean(), n_pairs=len(g), n_gt=n,
                                      recall25=recall_at(st, npos, c, [s]) if n else np.nan,
                                      flicker=fl[(fl.seq == s) & (fl.cls == c)].flicker.mean()))
    AP = pd.DataFrame(ap_rows); AP.to_csv(os.path.join(OUT, "ap.csv"), index=False)
    pd.DataFrame(seq_rows).to_csv(os.path.join(OUT, "ap_by_seq.csv"), index=False)
    U = pd.DataFrame(unit_rows); U.to_csv(os.path.join(OUT, "units.csv"), index=False)
    if flick_all: pd.concat(flick_all).to_csv(os.path.join(OUT, "gt_flicker.csv"), index=False)
    gp = gt_pairs(gt).assign(model="ground_truth", source="gt"); gp.to_csv(os.path.join(OUT, "tss_pairs_gt.csv.gz"), index=False)

    T = []
    pm = mname(PRIMARY)
    if PRIMARY in st_by_model:
        st, npos = st_by_model[PRIMARY]
        for c2, lab in (("pedestrian", "P1"), ("cyclist", "P2")):
            obs, lo, hi, p = cluster_boot_diff(st, npos, "car", c2)
            T.append(dict(id=lab, test=f"AP50 car - {c2} ({pm}, cluster bootstrap over sequences)", estimate=obs, ci_lo=lo, ci_hi=hi, p=p))
    u = U[(U.model == pm) & (U.n_gt >= 20) & (U.n_pairs >= 10)]
    if len(u) >= 3:
        r, p = stats.spearmanr(u.tss, u.recall25)
        T.append(dict(id="P3", test=f"Spearman TSS vs GT recall@0.25 over seq x class units (n={len(u)})", estimate=r, p=p))
    pp = os.path.join(OUT, f"tss_pairs_{pm}.csv.gz")
    if os.path.exists(pp):
        pr = pd.read_csv(pp, dtype={"seq": str}); pr = pr[pr.h > 0]
        if pr.cls.nunique() == 3 and pr.seq.nunique() > 1:
            fit = smf.ols("iou ~ C(cls, Treatment('car')) + np.log(h)", data=pr).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(pr.seq)[0]})
            for c, lab in (("pedestrian", "P4a"), ("cyclist", "P4b")):
                k = f"C(cls, Treatment('car'))[T.{c}]"
                T.append(dict(id=lab, test=f"detector TSS: {c} vs car, adjusted for log(box height) (cluster-robust)",
                              estimate=fit.params[k], ci_lo=fit.conf_int().loc[k, 0], ci_hi=fit.conf_int().loc[k, 1], p=fit.pvalues[k]))
            fitg = smf.ols("iou ~ C(cls, Treatment('car')) + np.log(h)", data=gp).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(gp.seq)[0]})
            summary["gt_tss_model"] = fitg.summary().as_text()
            summary["det_tss_model"] = fit.summary().as_text()
    tp = os.path.join(OUT, f"tta_{pm}.csv.gz")
    if os.path.exists(tp):
        ts = tta_status(pd.read_csv(tp, dtype={"seq": str}), gt); ts.to_csv(os.path.join(OUT, f"tta_status_{pm}.csv.gz"), index=False)
        ts = ts[ts.status >= 0]
        obs = auroc(1 - ts.status.values, ts.unc.values)
        rs = np.random.RandomState(1); seqs = ts.seq.unique(); bs = []
        for _ in range(N_BOOT):
            samp = rs.choice(seqs, len(seqs), replace=True)
            b = pd.concat([ts[ts.seq == s] for s in samp]); v = auroc(1 - b.status.values, b.unc.values)
            if not np.isnan(v): bs.append(v)
        bs = np.array(bs) if len(bs) else np.array([np.nan])
        T.append(dict(id="P5", test="AUROC of flip-TTA uncertainty for FP vs TP (cluster bootstrap)", estimate=obs,
                      ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p=max(2 * min((bs <= .5).mean(), (bs >= .5).mean()), 1 / len(bs))))
    if done("faithfulness.csv"):
        Fa = pd.read_csv(os.path.join(OUT, "faithfulness.csv"))
        w = Fa.pivot_table(index=["seq", "frame", "coco", "conf0"], columns="saliency", values=["ins_auc", "del_auc"]).dropna()
        if len(w) >= 3:
            T.append(dict(id="P6", test=f"insertion AUC Eigen-CAM - random (Wilcoxon, n={len(w)})",
                          estimate=float((w["ins_auc"]["eigencam"] - w["ins_auc"]["random"]).median()),
                          p=stats.wilcoxon(w["ins_auc"]["eigencam"], w["ins_auc"]["random"]).pvalue))
            T.append(dict(id="P7", test=f"deletion AUC Eigen-CAM - random (Wilcoxon, n={len(w)})",
                          estimate=float((w["del_auc"]["eigencam"] - w["del_auc"]["random"]).median()),
                          p=stats.wilcoxon(w["del_auc"]["eigencam"], w["del_auc"]["random"]).pvalue))
        e = Fa[Fa.saliency == "eigencam"]
        a, b = e[e.coco == "car"].ins_auc, e[e.coco != "car"].ins_auc
        if len(a) > 1 and len(b) > 1:
            T.append(dict(id="P8", test="Eigen-CAM insertion AUC car vs VRU (Mann-Whitney)", estimate=float(a.median() - b.median()),
                          p=stats.mannwhitneyu(a, b).pvalue))
    T = pd.DataFrame(T)
    if len(T): T = T[T.p.notna()].reset_index(drop=True) if T.p.notna().any() else T
    if len(T) and T.p.notna().all(): T["p_holm"] = holm(T.p.values); T["significant_holm"] = T.p_holm < 0.05
    T.to_csv(os.path.join(OUT, "primary_tests.csv"), index=False)
    with open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# VRU reliability rerun summary ({time.strftime('%Y-%m-%d %H:%M')})\n\n## Primary tests (Holm)\n\n{md(T.round(4))}\n\n")
        fh.write(f"## AP and recall by model and class\n\n{md(AP.round(3))}\n\n")
        if len(U): fh.write(f"## Detector TSS by model and class\n\n{md(U.groupby(['model','cls']).tss.agg(['mean','count']).round(3).reset_index())}\n\n")
        fh.write(f"## Ground-truth TSS by class\n\n{md(gp.groupby('cls').iou.agg(['mean','count']).round(3).reset_index())}\n\n")
        for f in ("latency.csv", "latency_cpu.csv", "intel_tss.csv", "resolution.csv"):
            if done(f): fh.write(f"## {f}\n\n{md(pd.read_csv(os.path.join(OUT, f)).round(3))}\n\n")
        for k, v in summary.items(): fh.write(f"## {k}\n\n```\n{v}\n```\n\n")
    log("analysis written")
    return T

def stage_resolution():
    if done("resolution.csv"): return
    gt = load_gt(); rows = []
    for mf in RES_MODELS:
        for sz in RES_SWEEP:
            tag = f"{mname(mf)}_{sz}"
            if sz == IMGSZ: tag = mname(mf)
            stage_detect(mf, sz, tag)
            kp = to_kitti_preds(pd.read_csv(os.path.join(OUT, f"dets_{tag}.csv.gz"), dtype={"seq": str}))
            st, npos = evaluate(kp, gt); a = ap_table(st, npos)
            for c in CLASSES: rows.append(dict(model=mname(mf), imgsz=sz, cls=c, ap50=a[c], recall25=recall_at(st, npos, c, SEQS)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "resolution.csv"), index=False)

# %% [markdown]
# ## Main

# %%
def main():
    info = dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=SMOKE, device=str(DEVICE), torch=torch.__version__, seqs=SEQS)
    import ultralytics; info["ultralytics"] = ultralytics.__version__
    gt = load_gt(); log(f"GT: {len(gt)} boxes, valid {int(gt.valid.sum())}; by type {gt[gt.valid].type.value_counts().to_dict()}")
    for mf in MODELS:
        for stage in (stage_detect, stage_tta, stage_track):
            try: stage(mf)
            except Exception: log(f"{stage.__name__} {mf} failed:\n" + traceback.format_exc())
    for stage in (lambda: stage_faithfulness(gt), stage_resolution, stage_intel, stage_cpu_latency):
        try: stage()
        except Exception: log("stage failed:\n" + traceback.format_exc())
    analyse()
    info["end"] = time.strftime("%Y-%m-%d %H:%M:%S"); info["hours"] = (time.time() - T0) / 3600
    json.dump(info, open(os.path.join(OUT, "run_info.json"), "w"), indent=1)
    log("ALL DONE")

if __name__ == "__main__":
    if "--analyse" in sys.argv: analyse()
    else: main()
