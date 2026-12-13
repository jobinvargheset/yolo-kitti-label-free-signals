# Paper 10: tracking repeat (written 13 Dec 2026, before any result of the repeat)

**Fault in `p10-yolo-vru-rerun` (version 1):** `track_source` passed a folder of PNG frames to `model.track(..., persist=False)`. Ultralytics then resets the tracker whenever the file path changes, that is, on every frame. The saved track IDs are only the confidence rank inside each frame (checked: IDs are 1..n in 100% of frames). So `tracks_*`, `tss_pairs_<model>`, `units.csv` and tests **P3, P4a and P4b are invalid** and must not be used.
**Not affected:** detections, AP, flip-TTA, Eigen-CAM, latency, resolution, GT stability, GT flicker. The Intel video is one file, so its tracker was not reset.

**Repeat:** only the tracking stage, all four models, all 21 sequences. The single change is `persist=True`; a new model object per sequence still gives each sequence a new tracker. Same weights, ByteTrack settings, confidence 0.1, image size 640; Ultralytics pinned to 8.4.236. Runs on CPU, so no GPU quota is used; boxes can differ from the GPU run in the last decimals.
**Guards (the run stops if one fails):** IDs must not equal the confidence rank in most frames; median overlap of consecutive boxes must be above 0.5. Track length is reported only. These guards test the tracker only, not any hypothesis.
**Analysis:** P3, P4a and P4b exactly as in `DESIGN.md`, then Holm again over all nine tests. The invalid values were seen before this repeat; the test definitions were not changed.
**Second correction (offline, no run):** this KITTI copy labels sitting people `Person`, not `Person_sitting`, so the planned ignore rule was not applied. It is applied in the re-analysis (`../analysis/person_label.py`).
