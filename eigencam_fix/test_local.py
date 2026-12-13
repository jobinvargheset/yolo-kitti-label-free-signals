"""Local tests without torch: tie-breaking, box map, and the curve code with a fake detector."""
import numpy as np, p10_eigencam_fix as m
from types import SimpleNamespace as N
from scipy import stats
H,W=375,1242; s=np.zeros((H,W)); s[100:200,300:700]=np.random.default_rng(0).random((100,400))+.1; pos=(s>0).sum(); row=np.repeat(np.arange(H),W)
for nm,rng in (("v1",None),("fixed",np.random.default_rng(1))):
    o=m.rank(s,rng); assert sorted(o[:50])==sorted(np.argsort(-s.ravel())[:50]) and len(np.unique(o))==H*W and (s.ravel()[o[:pos]]>0).all(); print(nm,"rank vs row among ties:",round(stats.spearmanr(np.arange(H*W-pos),row[o[pos:]])[0],3))
b=np.array([600.,150,700,250]); bm=m.box_map((H,W),b); assert (bm[150:251,600:701]==0).all() and bm[0,0]<0
class T:
    def __init__(s,a): s.a=np.asarray(a,float)
    def cpu(s): return s
    def numpy(s): return s.a
class B:
    def __init__(s,c): s.xyxy=T([b]); s.conf=T([c])
    def __len__(s): return 1
class Y:  # fake detector: confidence = share of the box that is still sharp
    def predict(s,imgs,**k): return [N(boxes=B(float((i[150:250,600:700]==255).mean()))) for i in imgs]
img=np.full((H,W,3),255,np.uint8); blur=np.zeros_like(img); R={}
for nm,o in (("box",m.rank(bm,np.random.default_rng(2))),("random",m.rank(np.random.default_rng(3).random((H,W)))),("anti-box",m.rank(-bm,np.random.default_rng(2)))):
    (d,i),sc=m.curves(Y(),img,blur,b,2,o); R[nm]=(d,i); print(nm,"del",round(d,3),"ins",round(i,3)); assert sc[0,0]==1 and sc[1,-1]==1 and sc[0,-1]==0 and sc[1,0]==0
assert R["box"][0]<R["random"][0]<R["anti-box"][0] and R["box"][1]>R["random"][1]>R["anti-box"][1]; print("PASS")
