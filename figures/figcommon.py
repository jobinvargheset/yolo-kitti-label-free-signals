"""Shared style and save function of the figure scripts. The Arial font is used if installed. DRAFT=1 writes PNG files only."""
import os,json,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../results"; A=H+"/../analysis"; F=H; DRAFT=bool(os.environ.get("DRAFT"))
CC=dict(car="#2a78d6",pedestrian="#eb6834",cyclist="#1baf7a"); MK=dict(car="o",pedestrian="s",cyclist="^"); NM=dict(car="Car",pedestrian="Pedestrian",cyclist="Cyclist"); CL=list(CC); INK,MUT,GR="#1f1f1e","#5f5e5a","#e4e3df"; W=174/25.4
MN=dict(yolov8n="YOLOv8n",yolov8s="YOLOv8s",yolo11n="YOLO11n",yolo26n="YOLO26n")
plt.rcParams.update({"font.family":"Arial","font.size":8.5,"axes.titlesize":9,"axes.edgecolor":"#b5b4ae","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"text.color":INK,"pdf.fonttype":42,"ps.fonttype":42,"legend.frameon":False,"axes.unicode_minus":True})
def save(f,n):
    f.savefig(f"{F}/{n}.png",dpi=150 if DRAFT else 300)
    if not DRAFT:
        f.savefig(f"{F}/{n}.eps"); f.savefig(f"{F}/{n}.pdf"); f.savefig(f"{F}/{n}.tif",dpi=1200,pil_kwargs={"compression":"tiff_lzw"}); x=Image.open(f"{F}/{n}.tif").convert("RGB"); x.save(f"{F}/{n}.tif",compression="tiff_lzw",dpi=(1200,1200))
    plt.close(f)
ttl=lambda a,t:a.set_title(t,loc="left",fontweight="bold")
