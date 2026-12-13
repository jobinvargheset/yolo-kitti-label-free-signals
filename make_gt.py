"""Build results/gt.csv.gz from the KITTI tracking labels, which are not included here.
Usage: python make_gt.py <folder that holds 0000.txt ... 0020.txt, normally training/label_02>"""
import os, sys, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
# frames per training sequence (8,008 in total)
LEN = [154, 447, 233, 144, 314, 297, 270, 800, 390, 803, 294, 373, 78, 340, 106, 376, 209, 145, 339, 1059, 837]
rows = []
for q, n in enumerate(LEN):
    seq = f"{q:04d}"
    for line in open(os.path.join(sys.argv[1], seq + ".txt")):
        t = line.split()
        if len(t) < 10 or int(t[0]) >= n: continue
        x1, y1, x2, y2 = map(float, t[6:10])
        rows.append(dict(seq=seq, frame=int(t[0]), tid=int(t[1]), type=t[2], trunc=float(t[3]), occ=int(float(t[4])), x1=x1, y1=y1, x2=x2, y2=y2))
g = pd.DataFrame(rows); g["h"] = g.y2 - g.y1
g["valid"] = (g.h >= 25) & (g.occ <= 1) & (g.trunc <= 1)
# The Kaggle copy used for the article names sitting people "Person"; the official labels may use "Person_sitting".
# The analysis scripts treat both names in the same way.
g.to_csv(os.path.join(H, "results", "gt.csv.gz"), index=False)
v = g[g.valid & g.type.isin(["Car", "Pedestrian", "Cyclist"])].groupby("type").size().to_dict()
print(len(g), "annotations; valid boxes:", v); want = {"Car": 17837, "Cyclist": 1795, "Pedestrian": 9668}
print("Same counts as in the article" if v == want else f"WARNING: the article has {want}")
