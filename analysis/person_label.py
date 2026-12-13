"""This copy of KITTI tracking labels sitting people 'Person', not 'Person_sitting', so the planned ignore rule never applied to them.
Apply the plan as written and compare AP, recall, precision (all models)."""
import sys; from load_rerun import *
N=load(); gt=pd.read_csv(os.path.join(R,"gt.csv.gz"),dtype={"seq":str}); fx=gt.assign(type=gt.type.replace({"Person":"Person_sitting"})); old=pd.read_csv(os.path.join(R,"ap.csv")).set_index(["model","cls"]); out=[]; import pickle; keep={}
for m in("yolov8n","yolov8s","yolo11n","yolo26n"):
    kp=N["to_kitti_preds"](pd.read_csv(os.path.join(R,f"dets_{m}.csv.gz"),dtype={"seq":str}))
    for nm,g in (("as_run",gt),("fixed",fx)):
        if nm=="as_run" and m!="yolov8n": continue
        st,npos=N["evaluate"](kp,g); a=N["ap_table"](st,npos); keep[m,nm]=(st,npos)
        for c in N["CLASSES"]:
            q=st[(st.cls==c)&(st.conf>=.25)&(st.status>=0)]; out.append(dict(model=m,rule=nm,cls=c,ap50=a[c],run_ap50=old.ap50[m,c],recall25=N["recall_at"](st,npos,c,N["SEQS"]),precision25=q.status.mean(),run_prec=old.precision25[m,c],n_gt=sum(npos[s,c] for s in N["SEQS"])))
D=pd.DataFrame(out); D.to_csv(os.path.join(H,"ap_person_fixed.csv"),index=False); print(D.round(4).to_string()); pickle.dump(keep,open(os.path.join(H,"_status.pkl"),"wb"))
