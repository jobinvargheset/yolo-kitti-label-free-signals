"""Loads the functions of yolo_vru_rerun.py without torch/cv2/KITTI images, so saved results can be re-analysed offline."""
import os,re,sys,types
import numpy as np,pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results")
LEN=[154,447,233,144,314,297,270,800,390,803,294,373,78,340,106,376,209,145,339,1059,837]; assert sum(LEN)==8008   # frames per KITTI tracking training sequence
def load():
    s=open(os.path.join(H,"..","yolo_vru_rerun.py"),encoding="utf-8").read(); i=s.index("TYPE2CLS ="); j=s.index("# ## Eigen-CAM faithfulness"); k=s.index("def holm(p)"); l=s.index("def md(df")
    ns=dict(IMGSZ=640,np=np,pd=pd,stats=stats,os=os,COCO={0:"person",1:"bicycle",2:"car"},CLASSES=["car","pedestrian","cyclist"],SEQS=[f"{q:04d}" for q in range(21)],N_BOOT=2000,TTA_STRIDE=3)
    ns["frames_of"]=lambda q:range(LEN[int(q)]); exec(compile(s[i:j]+"\n"+s[k:l],"yolo_vru_rerun.py","exec"),ns); return ns
