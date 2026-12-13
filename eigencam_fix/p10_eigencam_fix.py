# %% [markdown]
# # Paper 10: repeat of the Eigen-CAM stage only (CPU)
# Version 1 ranked tied zero pixels from top to bottom. Change: ties are broken at random. See FIX_NOTE.md.
# %%
import os, sys, glob, time, json, math, io, subprocess
if __name__ == "__main__": subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics==8.4.236"], check=True)
import numpy as np, pandas as pd
IMGSZ = 640; STEPS = 20; K = dict(person=0, bicycle=1, car=2); T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/3600:.2f}h]", *a, flush=True)
DETS = """@@DETS@@"""
# %%
def rank(sal, rng=None):
    """Pixel order, highest saliency first. rng: break ties at random. None: version 1 (ties in reading order)."""
    s = sal.ravel()
    return np.argsort(-s, kind="stable") if rng is None else np.lexsort((rng.random(s.size), -s))
def box_map(shape, b):
    y, x = np.mgrid[:shape[0], :shape[1]]; dx = np.maximum(np.maximum(b[0] - x, x - b[2]), 0); dy = np.maximum(np.maximum(b[1] - y, y - b[3]), 0)
    return -np.hypot(dx, dy)
def iou1(b, t):
    w = np.clip(np.minimum(b[:, 2], t[2]) - np.maximum(b[:, 0], t[0]), 0, None) * np.clip(np.minimum(b[:, 3], t[3]) - np.maximum(b[:, 1], t[1]), 0, None)
    return w / np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (t[2] - t[0]) * (t[3] - t[1]) - w, 1e-9)
def cams(yolo, img):
    """Eigen-CAM on the SPPF output exactly as in version 1; returns clipped map, signed map, grid size."""
    import torch, cv2
    net = yolo.model; net.eval(); sppf = [m for m in net.model if type(m).__name__ == "SPPF"][0]
    H, W = img.shape[:2]; r = IMGSZ / max(H, W); nh, nw = int(round(H * r)), int(round(W * r)); ph, pw = int(math.ceil(nh / 32) * 32), int(math.ceil(nw / 32) * 32)
    c = np.full((ph, pw, 3), 114, np.uint8); c[:nh, :nw] = cv2.resize(img, (nw, nh))
    p = next(net.parameters()); x = (torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255).to(p.device).to(p.dtype)
    act = {}; h = sppf.register_forward_hook(lambda m, i, o: act.__setitem__("a", o.detach()))
    with torch.no_grad(): net(x)
    h.remove(); A = act["a"][0].float().cpu().numpy(); C, hh, ww = A.shape; M = A.reshape(C, -1).T; Mc = M - M.mean(0)
    proj = Mc @ np.linalg.svd(Mc, full_matrices=False)[2][0]
    if np.corrcoef(proj, M.sum(1))[0, 1] < 0: proj = -proj
    up = lambda q: cv2.resize(cv2.resize(q, (pw, ph))[:nh, :nw], (W, H)); q = proj.reshape(hh, ww); z = np.maximum(q, 0)
    return up(z / (z.max() + 1e-9)), up(q), (hh, ww)
def curves(yolo, img, blur, box, coco, order):
    H, W = img.shape[:2]; n = order.size; imgs = []
    for mode in ("del", "ins"):
        for s in range(STEPS + 1):
            m = np.zeros(n, bool); m[order[:int(round(n * s / STEPS))]] = True; m = m.reshape(H, W)[..., None]; imgs.append(np.where(m, blur, img) if mode == "del" else np.where(m, img, blur))
    sc = []
    for r in yolo.predict(imgs, conf=0.01, imgsz=IMGSZ, classes=[coco], max_det=100, device="cpu", verbose=False, batch=len(imgs)):
        b = r.boxes; ok = iou1(b.xyxy.cpu().numpy(), box) >= .3 if len(b) else np.zeros(0, bool); sc.append(float(b.conf.cpu().numpy()[ok].max()) if ok.any() else 0.0)
    sc = np.array(sc).reshape(2, STEPS + 1); return np.trapezoid(sc, np.linspace(0, 1, STEPS + 1), axis=1), sc
# %%
def main():
    import cv2, torch, ultralytics; from ultralytics import YOLO
    assert ultralytics.__version__ == "8.4.236"; OUT = "/kaggle/working/results"; os.makedirs(OUT, exist_ok=True)
    hits = glob.glob("/kaggle/input/**/training/label_02", recursive=True); assert hits; IMG = os.path.join(os.path.dirname(hits[0]), "image_02")
    D = pd.read_csv(io.StringIO(DETS), dtype={"seq": str}); assert len(D) == 300; yolo = YOLO("yolov8n.pt"); rs = np.random.RandomState(0); rows = []
    def check(R, final):
        e = R[R.saliency == "eigencam_v1"]; r = R[R.saliency == "random"]
        c = dict(n=len(e), full_image_ok=float(((e.c_full - e.conf0).abs() < .02).mean()), v1_ins=float((e.ins_auc - e.v1_ins).abs().median()), v1_del=float((e.del_auc - e.v1_del).abs().median()), rand_ins=float((r.ins_auc - r.v1_rins).abs().median()), rand_del=float((r.del_auc - r.v1_rdel).abs().median()), zero_share=float(e.zero_share.median()))
        json.dump(dict(ultralytics=ultralytics.__version__, torch=torch.__version__, check=c, final=final), open(f"{OUT}/eigencam_info.json", "w"), indent=1); log(c)
        assert c["full_image_ok"] >= .95 and max(c["v1_ins"], c["v1_del"]) < .01, "set-up check failed"
    for i, r in enumerate(D.itertuples()):
        img = cv2.imread(os.path.join(IMG, r.seq, f"{r.frame:06d}.png")); assert img is not None; blur = cv2.GaussianBlur(img, (51, 51), 0); b = np.array([r.x1, r.y1, r.x2, r.y2])
        cam, signed, grid = cams(yolo, img); rnd = cv2.resize(rs.rand(*grid).astype(np.float32), (img.shape[1], img.shape[0])); g = np.random.default_rng(1000 + i)
        for n, o in (("eigencam", rank(cam, g)), ("random", rank(rnd)), ("eigencam_v1", rank(cam)), ("eigencam_signed", rank(signed, g)), ("box", rank(box_map(img.shape[:2], b), g))):
            (dl, ins), sc = curves(yolo, img, blur, b, K[r.coco], o)
            rows.append(dict(seq=r.seq, frame=r.frame, coco=r.coco, conf0=r.conf0, h=r.y2 - r.y1, yc=(r.y1 + r.y2) / 2 / img.shape[0], saliency=n, del_auc=dl, ins_auc=ins, c_full=sc[0, 0], zero_share=float((cam <= 0).mean()), v1_ins=r.v1_ins, v1_del=r.v1_del, v1_rins=r.v1_rins, v1_rdel=r.v1_rdel, curve_del=json.dumps(np.round(sc[0], 4).tolist()), curve_ins=json.dumps(np.round(sc[1], 4).tolist())))
        if i + 1 in (20, 100, 200, 300): R = pd.DataFrame(rows); R.to_csv(f"{OUT}/faithfulness_fix.csv", index=False); check(R, i == 299)
    log("ALL DONE")
# %%
if __name__ == "__main__": main()
