# Paper 10 rerun: pre-specified design (VRU reliability with ground truth)

Fixed on 10 Dec 2026, before any rerun result. Code: `yolo_vru_rerun.py` → notebook `yolo_vru_rerun.ipynb`.

## Question
Do label-free reliability signals — tracking-based temporal stability (TSS), flip-TTA disagreement and Eigen-CAM faithfulness — identify where COCO-pretrained YOLO detectors actually fail on vulnerable road users (pedestrians, cyclists) compared with cars? And is the VRU "instability" a property of the detector, or of small moving boxes?

## Data
- **KITTI tracking, training split** (Kaggle `leducnhuan/kitti-tracking`): 21 sequences, 8,008 frames (1242×375), `label_02` ground truth with track IDs. Sequences are the unit of resampling.
- **Intel `person-bicycle-car-detection.mp4`** (the original paper's video, 647 frames, no ground truth): label-free TSS only, to compare with the original numbers.

## Models (COCO-pretrained, no fine-tuning; Ultralytics)
YOLOv8n (primary, as in the paper), YOLOv8s, YOLO11n, YOLO26n (the trainer's notebook). imgsz 640, NMS IoU 0.7 (default), max_det 100, COCO classes person / bicycle / car.

## Ground-truth rules (fixed)
- Classes: Car → car; Pedestrian → pedestrian; Cyclist → cyclist. Van, Truck, Tram, Misc are *ignore* regions for car predictions; Person_sitting for pedestrian predictions; Cyclist boxes are ignore regions for pedestrian predictions; DontCare for all.
- **Valid** GT: box height ≥ 25 px, occluded ≤ 1, truncated ≤ 1 (KITTI "moderate"). Other GT of the class are ignored.
- Matching: greedy by confidence, IoU ≥ 0.5 (car also at 0.7, secondary). Unmatched predictions overlapping an ignore box (IoU ≥ 0.5 or ≥ 50 % of the prediction inside it) are ignored, not FP.
- **Cyclist predictions**: a COCO *bicycle* box merged with the best-overlapping *person* box (IoU ≥ 0.1 or ≥ 30 % of the person inside the bicycle box), union box, confidence = bicycle confidence. Persons used in a merge are removed from pedestrian predictions. Unpaired bicycles are dropped.
- AP: all-point interpolated, over all frames (detections at conf ≥ 0.01). Recall / precision at conf ≥ 0.25.

## Measures
- **Detector TSS**: ByteTrack (Ultralytics `bytetrack.yaml`, conf 0.1, reset per sequence); IoU of the same track ID in consecutive frames; person → pedestrian, bicycle → cyclist, car → car (as in the paper).
- **GT TSS**: the same IoU on consecutive valid GT boxes of the same GT track (what TSS would be for a perfect detector).
- **GT flicker**: for each valid GT track, the share of consecutive frame pairs whose detected/missed status (conf ≥ 0.25) changes.
- **Flip-TTA uncertainty** (every 3rd frame): original vs horizontally flipped view at conf ≥ 0.15, matched by class and IoU > 0.5; uncertainty = |Δconf|, 1 if unmatched. Status of each original detection (conf ≥ 0.25): TP/FP against GT (person → Pedestrian; car → Car; bicycle → Cyclist if ≥ 50 % of the bicycle box lies inside a Cyclist box).
- **Eigen-CAM faithfulness** (YOLOv8n, SPPF output; first principal component, sign fixed to correlate positively with activation magnitude): up to 100 TP detections per class (conf ≥ 0.25, every 3rd frame, spread over sequences). Deletion and insertion curves, 20 steps of 5 % of pixels, blurred baseline (Gaussian 51×51); score = confidence of the best same-class detection with IoU ≥ 0.3 to the original box (0 if none); AUC over the pixel fraction. **Control:** the same curves with a random saliency map (uniform noise on the CAM grid, upsampled).
- Latency: median ms/frame per model on the run's hardware (GPU), plus 100 frames on CPU.

## Primary tests (YOLOv8n; one family, Holm, α = 0.05)
- P1: AP50 car − pedestrian > 0; P2: AP50 car − cyclist > 0 (cluster bootstrap over sequences, 2,000 resamples; two-sided p).
- P3: Spearman ρ between detector TSS and GT recall@0.25 over (sequence × class) units with ≥ 20 valid GT boxes and ≥ 10 track pairs (pooled classes).
- P4a / P4b: in detector track pairs, OLS IoU ~ class + log(box height), cluster-robust SEs by sequence: pedestrian and cyclist coefficients (vs car) — is the VRU stability gap still there once size is accounted for?
- P5: AUROC of flip-TTA uncertainty for FP vs TP detections > 0.5 (cluster bootstrap).
- P6 / P7: Eigen-CAM vs random-map insertion AUC (higher) and deletion AUC (lower), paired Wilcoxon over detections.
- P8: Eigen-CAM insertion AUC, car vs VRU (Mann–Whitney).

Reading rules: the original paper's claim "VRUs are less reliable" is supported with ground truth only if P1/P2 are significant; "TSS measures reliability" only if P3 is significant and positive; "the VRU TSS gap is a detector property" only if P4a/P4b remain significant after the size adjustment; "Eigen-CAM is causally faithful" only if P6/P7 are significant.

## Secondary (reported, not used for claims)
All measures for YOLOv8s, YOLO11n and YOLO26n; per-class AP at IoU 0.7 for cars; size-stratified recall; GT-TSS vs detector TSS; GT flicker by class; resolution sweep (YOLOv8n and YOLO26n at 320 / 480 / 640 / 960 / 1280: per-class AP50 and latency); confidence-threshold sweep from the PR curves; Intel-video TSS with bootstrap CIs (replicating the original Table 5); normalised (conf/conf₀) faithfulness curves.

## Outputs (`results/`)
`dets_<model>.csv.gz`, `tta_<model>.csv.gz`, `tracks_<model>.csv.gz`, `gt.csv.gz`, `ap.csv`, `ap_by_seq.csv`, `tss_pairs.csv.gz`, `units.csv`, `tta_status.csv.gz`, `faithfulness.csv`, `resolution.csv`, `latency.csv`, `intel_tss.csv`, `primary_tests.csv`, `SUMMARY.md`, `log.txt`, `run_info.json`.
