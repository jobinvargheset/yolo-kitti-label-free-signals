"""Figures 1-3: drawn diagrams (matplotlib vector drawing; the road scenes and the numbers inside Fig. 3 are invented examples, not data)."""
import os,numpy as np,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,FancyArrowPatch,Rectangle
from figcommon import *
def sh(c,k): r=np.array(matplotlib.colors.to_rgb(c)); return tuple(r*k if k<=1 else r+(1-r)*(k-1))
class Board:
    def __init__(s,h,w=174): s.f=plt.figure(figsize=(w/25.4,h/25.4)); s.a=s.f.add_axes([0,0,1,1]); s.a.set_xlim(0,w); s.a.set_ylim(0,h); s.a.axis("off")
    def poly(s,p,c,ec="white",lw=.6,z=2): s.a.add_patch(Polygon(p,closed=True,fc=c,ec=ec,lw=lw,zorder=z,joinstyle="round"))
    def text(s,x,y,t,fs=8,c=INK,z=9,**k): k={"ha":"center","va":"center","linespacing":1.2,**k}; s.a.text(x,y,t,fontsize=fs,color=c,zorder=z,**k)
    def block(s,x,y,w,h,d,c,t="",fs=8,tc=INK,z=2,b=False):
        """box with front face w x h and depth d (oblique view)"""
        e=d*.62; s.poly([(x,y+h),(x+w,y+h),(x+w+d,y+h+e),(x+d,y+h+e)],sh(c,1.4),z=z); s.poly([(x+w,y),(x+w,y+h),(x+w+d,y+h+e),(x+w+d,y+e)],sh(c,.72),z=z); s.poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],c,z=z)
        if t: s.text(x+w/2,y+h/2,t,fs,tc,fontweight="bold" if b else None)
    def arrow(s,*p,c="#4a4946",lw=1.2,z=7,ls="-"):
        for q,r in zip(p[:-2],p[1:-1]): s.a.plot([q[0],r[0]],[q[1],r[1]],color=c,lw=lw,zorder=z,ls=ls,solid_capstyle="round")
        s.a.add_patch(FancyArrowPatch(p[-2],p[-1],arrowstyle="-|>",mutation_scale=9,lw=lw,color=c,shrinkA=0,shrinkB=0,zorder=z,ls=ls))
    def card(s,x,y,w,h,sk=.0,objs=(),boxes=(),z=3,flip=False,blur=None):
        """Drawn road scene on a slanted card. objs/boxes in card units 0..1; sk = vertical slant of the right edge."""
        T=lambda u,v:(x+(1-u if flip else u)*w,y+v*h+(1-u if flip else u)*sk); P=lambda p,c,ec="none",lw=0,dz=0: s.poly([T(*q) for q in p],c,ec,lw,z+dz)
        P([(0,0),(1,0),(1,1),(0,1)],"#dcebf7"); P([(0,0),(1,0),(1,.5),(0,.5)],"#cfdcc3",dz=.01); P([(0,.5),(.16,.5),(.16,.86),(0,.86)],"#c9c2b4",dz=.02); P([(.84,.5),(1,.5),(1,.8),(.84,.8)],"#bdb6a8",dz=.02); P([(.1,0),(.95,0),(.56,.5),(.46,.5)],"#9b9b99",dz=.03)
        for k in (0,.2,.36): P([(.515,k),(.535,k),(.525,k+.1),(.515,k+.1)],"#f4f4f0",dz=.04)
        for o,u,v,q in objs:
            R=lambda a,b,c_,d: [(u+a*q,v+b*q),(u+c_*q,v+b*q),(u+c_*q,v+d*q),(u+a*q,v+d*q)]
            ell=lambda a,b,r: [(u+a*q+r*q*np.cos(t)*h/w*1.0,v+b*q+r*q*np.sin(t)) for t in np.linspace(0,2*np.pi,24)]
            if o=="car": P(R(0,.1,.3,.5),"#31577f",dz=.1); P([(u+.04*q,v+.5*q),(u+.26*q,v+.5*q),(u+.22*q,v+.8*q),(u+.08*q,v+.8*q)],"#5d86b0",dz=.1); P(R(.02,0,.07,.12),"#222",dz=.1); P(R(.23,0,.28,.12),"#222",dz=.1)
            if o=="ped": P(R(.0,.0,.035,.45),"#3b3b52",dz=.2); P(R(.055,.0,.09,.45),"#3b3b52",dz=.2); P(R(-.01,.42,.1,.82),"#8c3f2b",dz=.2); P(ell(.045,.92,.1),"#d9a37c",dz=.21)
            if o=="cyc": 
                for a in (.03,.2): P(ell(a,.17,.17),"#222",dz=.2); P(ell(a,.17,.11),"#b8b8b4",dz=.21)
                P(R(.03,.2,.2,.25),"#2f6b50",dz=.22); P(R(.08,.25,.15,.72),"#2f6b50",dz=.22); P(ell(.13,.83,.1),"#d9a37c",dz=.23)
        for (a,b,c_,d),c in boxes: q=[T(a,b),T(c_,b),T(c_,d),T(a,d)]; s.a.add_patch(Polygon(q,closed=True,fc="none",ec=c,lw=1.5,zorder=z+.4))
        P([(0,0),(1,0),(1,1),(0,1)],"none","#55544f",.8,.5); return T
CAR,PED,CYC=CC["car"],CC["pedestrian"],CC["cyclist"]; BL,OR,GN,VI,GY="#a9cdf3","#f6c2a6","#a6dfc6","#c8c0ee","#e3e1da"
OB=[("car",.50,.22,.30),("ped",.27,.10,.52),("cyc",.72,.08,.5)]; BX=[((.49,.2,.60,.49),CAR),((.255,.08,.33,.63),PED),((.715,.06,.84,.57),CYC)]
def overview():
    b=Board(102); hd=lambda x,t,u: (b.text(x,97.5,t,8.5,fontweight="bold"),b.text(x,93.3,u))
    hd(21,"KITTI tracking","21 sequences, 8,008 frames"); hd(63,"Detectors","pretrained on COCO"); hd(105,"Measures","three need no labels"); hd(153,"Planned tests","on YOLOv8n")
    for i in range(3): b.card(3+i*3.2,56+(2-i)*3.4-3,32,20,1.5,OB,BX if i==2 else (),z=1+i)
    for i,n in enumerate(("YOLOv8n (primary)","YOLOv8s","YOLO11n","YOLO26n")): b.block(48,76.5-i*13.5,29,9,3.4,BL if i else "#6fb0f2",n,b=i==0)
    rows=((BL,"Performance: average\nprecision and recall","P1, P2  Cars against\npedestrians, cyclists"),(OR,"Temporal stability\nof tracked boxes","P3, P4a, P4b  Link with\nrecall; class gap"),(VI,"Disagreement after\nhorizontal flipping","P5  False against\ntrue detections"),(GN,"Eigen-CAM maps:\ninsertion, deletion","P6, P7, P8  Faithful-\nness of the maps"))
    b.a.plot([83.5,83.5],[81-3*16,81],color="#4a4946",lw=1.2,zorder=7); b.a.plot([80.2,83.5],[60,60],color="#4a4946",lw=1.2,zorder=7); b.a.plot([132.5,132.5],[21.2,81],color="#c65a24",lw=1.5,zorder=6)
    for k,(c,s,t) in enumerate(rows): y=75.2-k*16; b.block(88,y,35,11.6,3.4,c,s); b.block(137,y,32.5,11.6,3.4,c,t); b.arrow((83.5,y+5.8),(87.3,y+5.8)); b.arrow((126.8,y+5.8),(136.3,y+5.8))
    b.arrow((45,62),(47.3,62)); b.block(6,5,122,12.5,4,"#f6dccb","Annotated boxes: 29,300 valid boxes with track identities. They give the true, false and missed\ndetections, the recall, and the motion of each object in the image without any detector.")
    b.arrow((20,48.5),(20,21)); b.a.plot([130.5,132.5],[14,14],color="#c65a24",lw=1.5,zorder=6); b.a.plot([132.5,132.5],[14,22],color="#c65a24",lw=1.5,zorder=6)
    b.block(137,5,32.5,12.5,3.4,"#f3dc9a","Whole sequences as\nclusters; Holm\nadjustment"); b.arrow((153,26.3),(153,20.3)); save(b.f,"Fig1")
def detector():
    b=Board(112); b.text(45,107.5,"Backbone",8.5,fontweight="bold"); b.text(109,107.5,"Neck",8.5,fontweight="bold"); b.text(154,107.5,"Heads",8.5,fontweight="bold")
    b.card(2,60,25,13,0,OB,()); b.text(14.5,56.5,"Input\n224 × 640 × 3",va="top")
    S=[("112 × 320 × 16",4.2,30,1.6,32,91),("56 × 160 × 32",4.2,23,2.4,42,0),("28 × 80 × 64",4.2,17,3.4,53,0),("14 × 40 × 128",4.2,11.5,4.8,65,0),("7 × 20 × 256",4.2,7.5,7,78,0)]
    for i,(t,w,h,d,x,_) in enumerate(S):
        b.block(x,66.5-h/2,w,h,d,["#d3e6fa","#b7d6f7","#8fc0f3","#62a6ec","#3b8ae0"][i]); b.text(*[(32,87.5),(45.6,83.5),(52,52.5),(66.5,55.5),(88,77.5)][i],f"{t.split(' × ')[0]} × {t.split(' × ')[1]}\n× {t.split(' × ')[2]}",8,va="bottom" if i in(0,1,4) else "top",ha="left" if i==4 else "center")
        if i: b.arrow((S[i-1][4]+S[i-1][1]+S[i-1][3]+.3,66.5),(x-.3,66.5))
    b.arrow((27.4,66.5),(31.6,66.5)); b.text(44,42,"Convolutions with stride 2\nand C2f blocks",8,c=MUT)
    b.block(78,38,8,8,7,"#f0945f"); b.text(87,36.3,"SPPF, 7 × 20 × 256",va="top",ha="left"); b.arrow((82.5,62),(82.5,51.2))
    Y=(92,66.5,41); 
    for y,h,t,d in ((92,11,"28 × 80 × 64",3),(66.5,8,"14 × 40 × 128",4),(41,6,"7 × 20 × 256",6)): b.block(120,y-h/2,5,h,d,"#8ad3b4"); b.block(145,y-h/2,5,h,2.5,"#c8c0ee"); b.block(155,y-h/2,5,h,2.5,"#9d90df"); b.text(127.5,y-h/2-1.6,t,va="top",ha="left"); b.arrow((126+d,y),(144.3,y))
    b.block(101,62.5,5,8,4,"#c9ebdd"); b.arrow((93.8,42),(119.3,42)); b.arrow((103.5,42),(103.5,61.8)); b.arrow((75,71),(75,76),(97,76),(97,68),(100.3,68)); b.arrow((106,73.6),(106,92),(119.3,92)); b.arrow((58,78),(58,98),(98,98),(98,95),(119.3,95))
    b.arrow((122.5,85),(122.5,85),(122.5,73.6)); b.arrow((110.6,66.5),(119.3,66.5)); b.arrow((122.5,61),(122.5,61),(122.5,48.6))
    b.text(147.5,101.5,"Box",8); b.text(158.5,101.5,"Class",8); b.a.plot([166,166],[41,92],color="#4a4946",lw=1.2,zorder=7)
    for y in Y: b.a.plot([163,166],[y,y],color="#4a4946",lw=1.2,zorder=7)
    b.arrow((166,41),(166,29)); b.text(156.3,22.5,"Decoding, Eqs. (1), (2),\nthen non-maximum\nsuppression",8,ha="center")
    # Eigen-CAM branch
    b.poly([(1.5,1.5),(138,1.5),(138,29),(1.5,29)],"#fdf1e8","#f0b592",.9,.5); b.text(8,25.8,"Eigen-CAM, Eqs. (10) and (11)",8.5,ha="left",fontweight="bold"); b.arrow((81,37.2),(81,32.5),(5,32.5),(5,15),(7.6,15),c="#c65a24")
    r=np.random.default_rng(3); g=np.abs(np.add.outer(np.arange(7)-4,np.zeros(20)))*.12+np.abs(np.add.outer(np.zeros(7),np.arange(20)-12))*.07; g=np.clip(1-g+r.normal(0,.06,(7,20)),0,1)
    for i in range(8):
        for j in range(10): b.poly([(8+j*1.7,7+i*1.7),(9.7+j*1.7,7+i*1.7),(9.7+j*1.7,8.7+i*1.7),(8+j*1.7,8.7+i*1.7)],plt.cm.Blues(.15+.6*r.random()),lw=.3)
    b.text(16.5,4.3,"140 × 256 matrix"); b.arrow((26.5,13.5),(37,13.5)); b.text(31.7,17.6,"centre,\nSVD",8)
    for i in range(14): b.poly([(40,6.6+i),(43,6.6+i),(43,7.6+i),(40,7.6+i)],plt.cm.Oranges(.15+.7*g.ravel()[i*9]),lw=.3)
    b.text(44.5,4.3,"First component"); b.arrow((44.6,13.5),(56,13.5)); b.text(50.3,17.6,"clip,\nreshape",8)
    for i in range(7):
        for j in range(20): b.poly([(58+j*1.5,8+i*1.6),(59.5+j*1.5,8+i*1.6),(59.5+j*1.5,9.6+i*1.6),(58+j*1.5,9.6+i*1.6)],plt.cm.Oranges(.05+.8*g[i,j]),lw=.3)
    b.text(73,4.3,"7 × 20 map"); b.arrow((89.2,13.5),(99,13.5)); b.text(94,17.6,"enlarge",8)
    from scipy.ndimage import zoom; b.a.imshow(np.clip(zoom(g,8,order=1),0,1),extent=(101,135,7.5,19.5),cmap="Oranges",vmin=-.06,vmax=1.2,zorder=3,aspect="auto",origin="lower"); b.a.set_xlim(0,174); b.a.set_ylim(0,112); b.text(118,4.3,"Map at image size"); save(b.f,"Fig2")
def signals():
    b=Board(158)
    b.text(2,154,"a  Temporal stability",9,ha="left",fontweight="bold")
    for i,(o,bx) in enumerate(((.03,(.015,.08,.12,.63)),(.10,(.085,.08,.19,.63)),(.19,(.175,.08,.28,.63)))):
        b.card(6+i*13,118-i*3.2+6,46,24,3.5,[("ped",o,.10,.52),("car",.55,.22,.30)],[(bx,PED)],z=1+i*2); b.text(8+i*13+1,117.3-i*3.2+5.3,["t − 1","t","t + 1"][i],8,ha="left",va="top",z=20)
    b.arrow((14,108),(50,99.8)); b.text(24,101.6,"time",8)
    b.arrow((80,131),(91,131)); b.poly([(95,119),(105,119),(105,143),(95,143)],"#f9d8c6",PED,1.4,3); b.poly([(99,120),(109.5,120),(109.5,144),(99,144)],"#f9d8c6",PED,1.4,3.1); b.poly([(99,120),(105,120),(105,143),(99,143)],"#eb6834","none",0,4); b.text(102,114.6,"Same track,\nframes t and t + 1",va="top")
    b.text(116,137,"Overlap (IoU) = shared area\ndivided by total area",ha="left"); b.text(116,127,"Stability = mean overlap over\nall consecutive pairs, Eq. (6)",ha="left"); b.text(116,117,"The same score for annotated\nboxes shows motion alone",ha="left",c="#b04416")
    b.a.plot([2,172],[95.5,95.5],color="#cfcdc5",lw=.8)
    b.text(2,91,"b  Flip disagreement",9,ha="left",fontweight="bold"); ob=[("ped",.22,.10,.52),("car",.55,.22,.30)]; bb=[((.205,.08,.285,.63),PED),((.54,.2,.65,.49),CAR)]
    b.card(4,61,43,22,0,ob,bb); b.card(62,61,43,22,0,ob,bb[:1],flip=True); b.arrow((48.5,72),(60.5,72)); b.text(54.5,75.5,"flip",8)
    b.text(14.5,79.6,"0.80",8,z=20,bbox=dict(fc="white",ec=PED,lw=.8,pad=1)); b.text(29.5,76,"0.35",8,z=20,bbox=dict(fc="white",ec=CAR,lw=.8,pad=1)); b.text(94.5,79.6,"0.65",8,z=20,bbox=dict(fc="white",ec=PED,lw=.8,pad=1)); b.text(25.5,57.5,"Original view"); b.text(83.5,57.5,"Flipped view")
    b.block(116,73,50,8,3,OR,"Matched: |0.80 − 0.65| = 0.15"); b.block(116,60,50,8,3,BL,"No match: disagreement = 1"); b.arrow((106.5,72),(114.5,72))
    b.a.plot([2,172],[53.5,53.5],color="#cfcdc5",lw=.8)
    b.text(2,49,"c  Insertion and deletion",9,ha="left",fontweight="bold")
    nx,ny=10,6; Y,X=np.mgrid[:ny,:nx]; s=np.exp(-((X-3)**2/4+(Y-2.5)**2/3))+.35*np.exp(-((X-7.5)**2/3+(Y-3)**2/3)); s/=s.max(); pr=lambda x,y,z:(5+x*3.1+y*1.55,9+y*2.0+z*15)
    for j in range(ny)[::-1]:
        for i in range(nx):
            h=s[j,i]; c=plt.cm.Oranges(.12+.75*h); q=lambda x,y,z:pr(x,y,z); x0,x1,y0,y1=i+.05,i+.95,j+.05,j+.95; z=3+(ny-j)*.1+i*.005
            b.poly([q(x0,y0,0),q(x1,y0,0),q(x1,y0,h),q(x0,y0,h)],c,lw=.3,z=z); b.poly([q(x1,y0,0),q(x1,y1,0),q(x1,y1,h),q(x1,y0,h)],sh(c[:3],.75),lw=.3,z=z); b.poly([q(x0,y0,h),q(x1,y0,h),q(x1,y1,h),q(x0,y1,h)],sh(c[:3],1.3),lw=.3,z=z)
    b.text(23,4.5,"Saliency gives the pixel order"); b.arrow((47,22),(55,22)); o=np.argsort(-s.ravel())
    for r,(lab,y) in enumerate((("Deletion",31),("Insertion",10))):
        for k,n in enumerate((0,12,60)):
            x=58+k*23; b.card(x,y,20,11.5,0,ob,()); m=np.zeros(nx*ny,bool); m[o[:n]]=1; m=m if r==0 else ~m
            for i in np.where(m)[0]: a_,c_=i%nx,i//nx; b.poly([(x+a_*2,y+c_*11.5/ny),(x+a_*2+2,y+c_*11.5/ny),(x+a_*2+2,y+(c_+1)*11.5/ny),(x+a_*2,y+(c_+1)*11.5/ny)],"#c4c8c2","#c4c8c2",.3,5)
        b.text(58,y+14,lab+(": most salient pixels blurred first" if r==0 else ": most salient pixels restored first"),8,ha="left")
    for k,t in enumerate(("0%","20%","100%")): b.text(68+k*23,6.5,t)
    b.arrow((125.5,22),(132,22)); x=np.linspace(0,1,40); X0,Y0,w,h=139,12,30,28; d=.08+.72*np.exp(-5*x); n=.08+.72/(1+np.exp(-11*(x-.3)))
    b.poly([(X0+u*w,Y0+v*h) for u,v in zip(x,d)]+[(X0+w,Y0),(X0,Y0)],"#e9f2fc","none",0,2); b.a.plot([X0,X0,X0+w],[Y0+h,Y0,Y0],color="#4a4946",lw=1,zorder=6); b.a.plot(X0+x*w,Y0+d*h,color=CAR,lw=1.8,zorder=6); b.a.plot(X0+x*w,Y0+n*h,color=PED,lw=1.8,ls="--",zorder=6)
    b.text(X0+21,Y0+h*.89+1.5,"insertion",8,va="bottom"); b.text(X0+20,Y0+6.3,"deletion",8); b.text(X0+w/2,8,"Pixels changed"); b.text(X0-3,Y0+h/2,"Confidence",rotation=90); b.text(X0+w/2,2.8,"Area, Eq. (13)"); save(b.f,"Fig3")
if __name__=="__main__": overview(); detector(); signals()
