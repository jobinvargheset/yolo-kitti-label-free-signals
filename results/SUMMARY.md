# VRU reliability rerun summary (2026-12-13 00:33)

## Primary tests (Holm)

| id   | test                                                                           |   estimate |    ci_lo |    ci_hi |      p |   p_holm | significant_holm   |
|:-----|:-------------------------------------------------------------------------------|-----------:|---------:|---------:|-------:|---------:|:-------------------|
| P1   | AP50 car - pedestrian (yolov8n, cluster bootstrap over sequences)              |     0.2783 |   0.1943 |   0.4226 | 0.0005 |   0.003  | True               |
| P2   | AP50 car - cyclist (yolov8n, cluster bootstrap over sequences)                 |     0.7896 |   0.6183 |   0.8681 | 0.0005 |   0.003  | True               |
| P3   | Spearman TSS vs GT recall@0.25 over seq x class units (n=25)                   |     0.1485 | nan      | nan      | 0.4788 |   0.9576 | False              |
| P4a  | detector TSS: pedestrian vs car, adjusted for log(box height) (cluster-robust) |    -0.1698 |  -0.2181 |  -0.1215 | 0      |   0      | True               |
| P4b  | detector TSS: cyclist vs car, adjusted for log(box height) (cluster-robust)    |    -0.0007 |  -0.0504 |   0.049  | 0.9778 |   0.9778 | False              |
| P5   | AUROC of flip-TTA uncertainty for FP vs TP (cluster bootstrap)                 |     0.7157 |   0.6926 |   0.7517 | 0.0005 |   0.003  | True               |
| P6   | insertion AUC Eigen-CAM - random (Wilcoxon, n=300)                             |     0.0326 | nan      | nan      | 0.0005 |   0.003  | True               |
| P7   | deletion AUC Eigen-CAM - random (Wilcoxon, n=300)                              |     0.0483 | nan      | nan      | 0      |   0      | True               |
| P8   | Eigen-CAM insertion AUC car vs VRU (Mann-Whitney)                              |     0.2386 | nan      | nan      | 0      |   0      | True               |

## AP and recall by model and class

| model   | cls        |   ap50 |   recall25 |   precision25 |   n_gt |   car_ap70 |
|:--------|:-----------|-------:|-----------:|--------------:|-------:|-----------:|
| yolov8n | car        |  0.898 |      0.862 |         0.864 |  17837 |      0.721 |
| yolov8n | pedestrian |  0.62  |      0.631 |         0.699 |   9668 |    nan     |
| yolov8n | cyclist    |  0.109 |      0.185 |         0.305 |   1795 |    nan     |
| yolov8s | car        |  0.922 |      0.904 |         0.893 |  17837 |      0.772 |
| yolov8s | pedestrian |  0.681 |      0.709 |         0.704 |   9668 |    nan     |
| yolov8s | cyclist    |  0.172 |      0.252 |         0.37  |   1795 |    nan     |
| yolo11n | car        |  0.889 |      0.851 |         0.861 |  17837 |      0.727 |
| yolo11n | pedestrian |  0.622 |      0.62  |         0.728 |   9668 |    nan     |
| yolo11n | cyclist    |  0.115 |      0.179 |         0.327 |   1795 |    nan     |
| yolo26n | car        |  0.89  |      0.843 |         0.907 |  17837 |      0.713 |
| yolo26n | pedestrian |  0.623 |      0.613 |         0.73  |   9668 |    nan     |
| yolo26n | cyclist    |  0.125 |      0.18  |         0.405 |   1795 |    nan     |

## Detector TSS by model and class

| model   | cls        |   mean |   count |
|:--------|:-----------|-------:|--------:|
| yolo11n | car        |  0.403 |      18 |
| yolo11n | cyclist    |  0.552 |       2 |
| yolo11n | pedestrian |  0.242 |       7 |
| yolo26n | car        |  0.435 |      18 |
| yolo26n | cyclist    |  0.313 |       2 |
| yolo26n | pedestrian |  0.278 |       7 |
| yolov8n | car        |  0.396 |      18 |
| yolov8n | cyclist    |  0.41  |       1 |
| yolov8n | pedestrian |  0.299 |       9 |
| yolov8s | car        |  0.426 |      17 |
| yolov8s | cyclist    |  0.58  |       2 |
| yolov8s | pedestrian |  0.178 |       8 |

## Ground-truth TSS by class

| cls        |   mean |   count |
|:-----------|-------:|--------:|
| car        |  0.825 |   17127 |
| cyclist    |  0.773 |    1746 |
| pedestrian |  0.717 |    9296 |

## latency.csv

| model   |   imgsz |   device |   median_ms |   mean_ms |    n |
|:--------|--------:|---------:|------------:|----------:|-----:|
| yolov8n |     640 |        0 |       2.461 |     2.501 | 8008 |
| yolov8s |     640 |        0 |       4.626 |     4.584 | 8008 |
| yolo11n |     640 |        0 |       2.264 |     2.287 | 8008 |
| yolo26n |     640 |        0 |       2.278 |     2.298 | 8008 |
| yolov8n |     320 |        0 |       0.848 |     0.892 | 8008 |
| yolov8n |     480 |        0 |       1.727 |     1.763 | 8008 |
| yolov8n |     960 |        0 |       4.351 |     4.284 | 8008 |
| yolov8n |    1280 |        0 |       5.802 |     5.836 | 8008 |
| yolo26n |     320 |        0 |       0.865 |     0.907 | 8008 |
| yolo26n |     480 |        0 |       1.332 |     1.367 | 8008 |
| yolo26n |     960 |        0 |       4.483 |     4.428 | 8008 |
| yolo26n |    1280 |        0 |       5.774 |     5.858 | 8008 |

## latency_cpu.csv

| model   |   imgsz | device   |   median_ms |   n |   threads |
|:--------|--------:|:---------|------------:|----:|----------:|
| yolov8n |     640 | cpu      |      42.223 | 100 |         3 |
| yolov8s |     640 | cpu      |      90.138 | 100 |         3 |
| yolo11n |     640 | cpu      |      44.058 | 100 |         3 |
| yolo26n |     640 | cpu      |      44.484 | 100 |         3 |

## intel_tss.csv

| model   | cls        |   tss |   ci_lo |   ci_hi |   n_pairs |   median_h |
|:--------|:-----------|------:|--------:|--------:|----------:|-----------:|
| yolov8n | car        | 0.883 |   0.872 |   0.893 |        75 |    135.362 |
| yolov8n | cyclist    | 0.792 |   0.78  |   0.805 |        53 |     48.544 |
| yolov8n | pedestrian | 0.739 |   0.723 |   0.753 |       181 |     75.522 |
| yolov8s | car        | 0.891 |   0.881 |   0.901 |        70 |    126.933 |
| yolov8s | cyclist    | 0.783 |   0.772 |   0.794 |        76 |     49.257 |
| yolov8s | pedestrian | 0.745 |   0.732 |   0.758 |       201 |     74.909 |
| yolo11n | car        | 0.889 |   0.879 |   0.899 |        77 |    129.097 |
| yolo11n | cyclist    | 0.78  |   0.768 |   0.794 |        38 |     48.497 |
| yolo11n | pedestrian | 0.746 |   0.729 |   0.761 |       190 |     74.482 |
| yolo26n | car        | 0.885 |   0.876 |   0.894 |        80 |    136.904 |
| yolo26n | cyclist    | 0.805 |   0.791 |   0.818 |        17 |     47.719 |
| yolo26n | pedestrian | 0.772 |   0.756 |   0.786 |       165 |     76.851 |

## resolution.csv

| model   |   imgsz | cls        |   ap50 |   recall25 |
|:--------|--------:|:-----------|-------:|-----------:|
| yolov8n |     320 | car        |  0.694 |      0.589 |
| yolov8n |     320 | pedestrian |  0.441 |      0.359 |
| yolov8n |     320 | cyclist    |  0.007 |      0.019 |
| yolov8n |     480 | car        |  0.855 |      0.788 |
| yolov8n |     480 | pedestrian |  0.563 |      0.541 |
| yolov8n |     480 | cyclist    |  0.062 |      0.106 |
| yolov8n |     640 | car        |  0.898 |      0.862 |
| yolov8n |     640 | pedestrian |  0.62  |      0.631 |
| yolov8n |     640 | cyclist    |  0.109 |      0.185 |
| yolov8n |     960 | car        |  0.938 |      0.928 |
| yolov8n |     960 | pedestrian |  0.659 |      0.697 |
| yolov8n |     960 | cyclist    |  0.17  |      0.269 |
| yolov8n |    1280 | car        |  0.936 |      0.934 |
| yolov8n |    1280 | pedestrian |  0.678 |      0.726 |
| yolov8n |    1280 | cyclist    |  0.231 |      0.344 |
| yolo26n |     320 | car        |  0.709 |      0.577 |
| yolo26n |     320 | pedestrian |  0.456 |      0.339 |
| yolo26n |     320 | cyclist    |  0.022 |      0.027 |
| yolo26n |     480 | car        |  0.837 |      0.761 |
| yolo26n |     480 | pedestrian |  0.565 |      0.508 |
| yolo26n |     480 | cyclist    |  0.074 |      0.11  |
| yolo26n |     640 | car        |  0.89  |      0.843 |
| yolo26n |     640 | pedestrian |  0.623 |      0.613 |
| yolo26n |     640 | cyclist    |  0.125 |      0.18  |
| yolo26n |     960 | car        |  0.935 |      0.917 |
| yolo26n |     960 | pedestrian |  0.66  |      0.685 |
| yolo26n |     960 | cyclist    |  0.199 |      0.264 |
| yolo26n |    1280 | car        |  0.943 |      0.937 |
| yolo26n |    1280 | pedestrian |  0.667 |      0.705 |
| yolo26n |    1280 | cyclist    |  0.248 |      0.347 |

## gt_tss_model

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                    iou   R-squared:                       0.079
Model:                            OLS   Adj. R-squared:                  0.079
Method:                 Least Squares   F-statistic:                     4.275
Date:                Sun, 13 Dec 2026   Prob (F-statistic):             0.0174
Time:                        00:32:10   Log-Likelihood:                 9985.6
No. Observations:               28169   AIC:                        -1.996e+04
Df Residuals:                   28165   BIC:                        -1.993e+04
Df Model:                           3                                         
Covariance Type:              cluster                                         
==========================================================================================================
                                             coef    std err          z      P>|z|      [0.025      0.975]
----------------------------------------------------------------------------------------------------------
Intercept                                  0.7923      0.080      9.847      0.000       0.635       0.950
C(cls, Treatment('car'))[T.cyclist]       -0.0542      0.026     -2.120      0.034      -0.104      -0.004
C(cls, Treatment('car'))[T.pedestrian]    -0.1114      0.033     -3.358      0.001      -0.176      -0.046
np.log(h)                                  0.0079      0.018      0.440      0.660      -0.027       0.043
==============================================================================
Omnibus:                     6460.908   Durbin-Watson:                   0.207
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            14246.255
Skew:                          -1.321   Prob(JB):                         0.00
Kurtosis:                       5.270   Cond. No.                         33.4
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## det_tss_model

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                    iou   R-squared:                       0.037
Model:                            OLS   Adj. R-squared:                  0.037
Method:                 Least Squares   F-statistic:                     125.0
Date:                Sun, 13 Dec 2026   Prob (F-statistic):           4.02e-13
Time:                        00:32:11   Log-Likelihood:                -16615.
No. Observations:               37356   AIC:                         3.324e+04
Df Residuals:                   37352   BIC:                         3.327e+04
Df Model:                           3                                         
Covariance Type:              cluster                                         
==========================================================================================================
                                             coef    std err          z      P>|z|      [0.025      0.975]
----------------------------------------------------------------------------------------------------------
Intercept                                  0.0895      0.072      1.240      0.215      -0.052       0.231
C(cls, Treatment('car'))[T.cyclist]       -0.0007      0.025     -0.028      0.978      -0.050       0.049
C(cls, Treatment('car'))[T.pedestrian]    -0.1698      0.025     -6.891      0.000      -0.218      -0.121
np.log(h)                                  0.0714      0.015      4.719      0.000       0.042       0.101
==============================================================================
Omnibus:                   294859.518   Durbin-Watson:                   1.317
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             4491.973
Skew:                           0.461   Prob(JB):                         0.00
Kurtosis:                       1.573   Cond. No.                         54.3
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

