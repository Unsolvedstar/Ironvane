# Validation report

All results are on trucks the model never saw (grouped 4-fold CV). Simulated fleets of 60 trucks (~290 component lives, ~80 failures, ~30 preventive swaps each).

## A. Repeatability across 5 independent fleets

```
      failures  c_index  auc_250h  ece_flagged_raw  bias_raw  ece_flagged_cal  bias_cal
seed                                                                                   
0           80    0.934     0.992            0.055     0.009            0.050     0.001
1           87    0.938     0.995            0.064    -0.061            0.049    -0.019
2          100    0.941     0.987            0.064    -0.064            0.025     0.012
3           86    0.939     0.979            0.067    -0.067            0.024     0.011
4           88    0.937     0.993            0.059    -0.059            0.030    -0.006
```

Summary across seeds:
```
                  mean     sd    min    max
c_index          0.938  0.003  0.934  0.941
auc_250h         0.989  0.006  0.979  0.995
ece_flagged_raw  0.062  0.005  0.055  0.067
bias_raw        -0.048  0.032 -0.067  0.009
ece_flagged_cal  0.036  0.013  0.024  0.050
bias_cal        -0.000  0.013 -0.019  0.012
```

(bias < 0 means the model under-predicts risk; ECE-flagged is the typical error, in probability, over units with predicted risk >= 2%.)

## G. What an alert is worth (window 250 h, calibrated probabilities)

```
      precision  recall  alerts_per_1000_snapshots
thr                                               
0.10      0.396   0.901                     34.303
0.25      0.588   0.752                     19.030
0.50      0.786   0.541                     10.259
```

Failed components that crossed the 25% alert threshold before failing: 71%; median warning time 252 h, 25th percentile 176 h (n=441 failures over 5 fleets).

## B. Negative control: permutation null

30 shuffles of the outcomes (sensors untouched), all out-of-sample: C-index 0.493 (sd 0.013, max 0.513); AUC 0.460 (sd 0.042, max 0.565). Real data: C-index 0.938, AUC 0.989, i.e. 34 and 13 null standard deviations above chance. 
VERDICT: the null centres on chance (0.5) once units are only compared within their component type, so skill disappears when the sensor-failure link is broken and the pipeline is not leaking outcome information.

## C. Baselines the model has to beat

```
                                   c_index  auc_250h
full model                           0.934     0.991
age only (time-based maintenance)    0.649     0.782
vibration threshold rule             0.880     0.994
```

Age-only is what a calendar/hour-based replacement schedule can know. The gap to the full model is the value of the telemetry.

## D. Degraded data (same fleet, telemetry corrupted before training AND testing)

```
                       snapshots  c_index  auc_250h
clean                     4247.0    0.934     0.991
noise x0.5                4247.0    0.925     0.992
noise x1.0                4247.0    0.914     0.992
drop50                    4247.0    0.926     0.990
drop90                    4235.0    0.909     0.994
oil_temp sensor dead      4247.0    0.922     0.996
vibration sensor dead     4247.0    0.914     0.979
```

(Whole-fleet corruption retrains without the dead sensor. See D2 for a sensor dying after training.)

### D2. A sensor dies *after* the model was trained (test-time dead sensor)

Model trained normally on live data; at prediction time one sensor's features are missing. 'mean fill' = treat as average; 'estimated' = infer from the other sensors (what the app does); 'oracle' = a model that was trained without that sensor. 'alert kept' = share of units that were alerting (p>=25%) with all sensors and still alert with the sensor dead.

**oil_temp_c dead**
```
        c_index  auc_250h  alert_kept  mean_abs_log_life_error
full      0.934     0.991       1.000                    0.000
mean      0.808     0.975       0.000                    0.374
est       0.927     0.995       0.850                    0.129
oracle    0.922     0.996       0.917                    0.139
```

**vibration_mm_s dead**
```
        c_index  auc_250h  alert_kept  mean_abs_log_life_error
full      0.934     0.991       1.000                    0.000
mean      0.878     0.945       0.000                    0.339
est       0.915     0.984       0.567                    0.127
oracle    0.914     0.979       0.683                    0.147
```

## E. How much data is needed? (trained on N trucks, tested on 25 held-out trucks)

```
        failures_in_training  c_index   c_sd  auc_250h  auc_sd
trucks                                                        
5                       8.25    0.909  0.018     0.995   0.001
10                     15.50    0.913  0.012     0.991   0.005
20                     33.50    0.926  0.009     0.994   0.002
40                     64.25    0.929  0.007     0.992   0.001
85                    125.75    0.928  0.005     0.993   0.001
```

(Each truck contributes ~3 component types; 'failures_in_training' counts failed component lives.)

## F. Condition shift: train on lightly-loaded trucks, test on heavily-loaded ones

```
                                test_failure_rate  c_index  auc_250h  ece_flagged   bias
same conditions (random split)              0.291    0.943     0.996        0.080 -0.024
shifted (light -> heavy duty)               0.381    0.925     0.996        0.058 -0.055
```

If the shifted row is much worse, retrain after changing duty cycle, route or load patterns; the 'Can you trust these %?' panel will show the drift.

_Generated in 111s._