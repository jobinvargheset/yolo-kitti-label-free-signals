"""Repeat the whole analysis from the saved detections and tracks. Needs results/gt.csv.gz (see make_gt.py). No GPU or images."""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(H, "analysis")
STEPS = [["person_label.py"], ["recheck_untracked.py"], ["independent.py"], ["secondary.py"],
         ["tracking.py", os.path.join(H, "tracking_fix", "results", "results")], ["track_check.py"], ["extra.py"],
         ["eigencam.py", os.path.join(H, "eigencam_fix", "results", "results", "faithfulness_fix.csv")],
         ["extra_figures.py"], ["check_equations.py"]]
if not os.path.exists(os.path.join(H, "results", "gt.csv.gz")): sys.exit("results/gt.csv.gz is missing: run make_gt.py first")
for s in STEPS:
    print("==", s[0], flush=True)
    subprocess.run([sys.executable, os.path.join(A, s[0]), *s[1:]], check=True, cwd=A, env={**os.environ, "PYTHONUTF8": "1"})
