# Paper 10: Eigen-CAM repeat (written 13 Dec 2026, before any result of the repeat)

**Fault in `p10-yolo-vru-rerun` (version 1):** negative values of the Eigen-CAM map are set to zero, so a large part of each map has exactly the same value. `np.argsort(..., kind="stable")` then ranks those tied pixels from the top row of the image to the bottom row. After the positive part of the map is used up, pixels were blurred or restored in reading order, not by saliency. Random maps have no ties and are not affected.
**Evidence in the saved results:** the deletion step at which confidence halves is related to the vertical position of the object (Spearman 0.60 car, 0.42 person, 0.35 bicycle for Eigen-CAM; 0.24, 0.24, 0.08 for random maps).
**Consequence:** P6, P7 and P8 and all Eigen-CAM numbers from version 1 are not used. All other results are not affected.

**Repeat:** the same 300 detections, model, image size, blur, 20 steps and scoring. Five maps per detection:
1. `eigencam`: as planned, zeros kept, **ties broken at random** (the only correction). **This one is used for P6, P7 and P8.**
2. `random`: random map as in version 1 (same seed and order). **The control for P6 and P7.**
3. `eigencam_v1`: the faulty ranking, only to check that version 1 is reproduced.
4. `eigencam_signed`: negative values kept, so there are almost no ties (sensitivity analysis).
5. `box`: the detection's own box first, then pixels by distance from it (positive control: shows what a map that points at the object scores).

**Guards (the run stops if one fails):** confidence on the full image equals the saved confidence (within 0.02) for at least 95% of detections; version 1 is reproduced (median absolute difference in insertion and deletion AUC below 0.01). They test the set-up, not a hypothesis.
**Analysis, fixed now:** P6, P7 and P8 with the tests in `DESIGN.md`, then Holm over the nine tests. Reported with them, as before: differences by class with a bootstrap over sequences, and the car versus vulnerable-road-user contrast in Eigen-CAM minus random. `eigencam_signed` and `box` are reported as sensitivity analysis and positive control and cannot replace map 1. The faulty results were seen before this repeat; the test definitions were not changed.
CPU only, about 2 hours (estimate).

## After the repeat (added 13 Dec 2026, after the results)
All guards passed: version 1 was reproduced to about 3e-7 in both areas. P6 changed from significant to not significant (difference 0.014, 95% CI -0.009 to 0.046), P7 stayed significant in the wrong direction and P8 stayed significant.
**Correction to the "evidence" paragraph above:** the relation between the deletion step and the vertical position of the object did not go away after the fix (0.59 car, 0.41 person, 0.16 bicycle) and is also seen with the `box` map. So it was not specific evidence of the ranking fault, except perhaps for bicycles. The fault itself was confirmed by the code and by the local test of the ranking (`test_local.py`).
