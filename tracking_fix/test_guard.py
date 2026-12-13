"""The check must reject version 1's tracks and accept true tracks (KITTI ground truth, IDs renumbered as a tracker would)."""
import re,numpy as np,pandas as pd
s=open("p10_tracking_fix.py",encoding="utf-8").read(); ns=dict(np=np,pd=pd); exec(s[s.index("def iou"):s.index("# %%\ndef track")],ns)
for m in("yolov8n","yolov8s","yolo11n","yolo26n"): r,ok=ns["guard"](pd.read_csv(f"../results/tracks_{m}.csv.gz",dtype={"seq":str})); print(m,r,ok); assert not ok
g=pd.read_csv("../results/gt.csv.gz",dtype={"seq":str}); g=g[g.valid&g.type.isin(["Car","Pedestrian","Cyclist"])]; r,ok=ns["guard"](g.assign(tid=g.tid+1)); print("ground truth",r,ok); assert ok; print("PASS")
