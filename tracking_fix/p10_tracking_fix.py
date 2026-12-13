# %% [markdown]
# # Paper 10: repeat of the tracking stage only (CPU)
# Version 1 reset ByteTrack on every frame. Only change: `persist=True`. See FIX_NOTE.md.
# %%
import os, sys, glob, time, json, subprocess
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics==8.4.236", "lap"], check=True)
import numpy as np, pandas as pd, torch, ultralytics
from ultralytics import YOLO
assert ultralytics.__version__ == "8.4.236", ultralytics.__version__
OUT = "/kaggle/working/results"; os.makedirs(OUT, exist_ok=True); T0 = time.time()
hits = glob.glob("/kaggle/input/**/training/label_02", recursive=True); assert hits, "add dataset leducnhuan/kitti-tracking"
IMG = os.path.join(os.path.dirname(hits[0]), "image_02"); SEQS = sorted(f[:-4] for f in os.listdir(hits[0]) if f.endswith(".txt")); assert len(SEQS) == 21
MODELS = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo26n.pt"]; DEVICE = 0 if torch.cuda.is_available() else "cpu"
def log(*a): print(f"[{(time.time()-T0)/3600:.2f}h]", *a, flush=True)
# %%
def iou(a, b):
    w = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None) * np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]); return w / np.maximum(ar(a) + ar(b) - w, 1e-9)
def guard(t):
    """Stops if the IDs look like per-frame ranks. Tests the tracker, not a hypothesis."""
    g = t.groupby(["seq", "frame"]); ranked = float((g.tid.max() == g.tid.size()).mean()); length = float(t.groupby(["seq", "tid"]).size().median())
    s = t.sort_values(["seq", "tid", "frame"]); n = s.shift(-1); ok = ((n.seq == s.seq) & (n.tid == s.tid) & (n.frame - s.frame == 1)).values; C = ["x1", "y1", "x2", "y2"]
    med = float(np.median(iou(s[C].values[ok], n[C].values[ok].astype(float)))); r = dict(ranked=ranked, median_length=length, median_iou=med, tracks=int(t.groupby("seq").tid.nunique().sum()))
    return r, (ranked < 0.5 and med > 0.5)   # track length is reported only: short tracks are normal
# %%
def track(mfile):
    rows = []
    for seq in SEQS:
        model = YOLO(mfile)          # new model object = new tracker for each sequence
        last = -1
        for r in model.track(source=os.path.join(IMG, seq), stream=True, persist=True, tracker="bytetrack.yaml", conf=0.1, imgsz=640, classes=[0, 1, 2], device=DEVICE, verbose=False):
            fr = int(os.path.splitext(os.path.basename(r.path))[0]); assert fr > last, "frames out of order"; last = fr; b = r.boxes
            if b.id is None: continue
            for x, c, k, i in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.id.cpu().numpy().astype(int)): rows.append((seq, fr, int(i), int(k), float(c), *map(float, x)))
    return pd.DataFrame(rows, columns=["seq", "frame", "tid", "coco", "conf", "x1", "y1", "x2", "y2"])
def main():
    info = {}
    for m in MODELS:
        t = track(m); n = m[:-3]; t.to_csv(f"{OUT}/tracks_{n}.csv.gz", index=False); info[n], good = guard(t); log(n, len(t), "boxes", info[n])
        json.dump(dict(ultralytics=ultralytics.__version__, torch=torch.__version__, device=str(DEVICE), guard=info), open(f"{OUT}/track_info.json", "w"), indent=1)
        assert good, f"{n}: tracker check failed {info[n]}"
    log("ALL DONE")
# %%
if __name__ == "__main__": main()
