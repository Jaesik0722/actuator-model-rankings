# Stage 3: servo-level BAM vs PD (SYNTHETIC pipeline check)

Open-loop rollouts against the recorded goal positions; error = simulated − measured angle.

## Held-out logs at the robot's firmware gain (kp 800)

| servo | model | logs | MAE [deg] | RMSE [deg] | step delay [ms] (measured) | overshoot [%] (measured) |
|---|---|---|---|---|---|---|
| xh540 | bam | 9 | 0.07 | 0.09 | 30.0 (30.0) | 0.0 (0.0) |
| xh540 | pd_tuned | 9 | 11.03 | 15.93 | 22.5 (30.0) | 0.0 (0.0) |
| xh540 | pd_default | 9 | 10.41 | 14.61 | 32.5 (30.0) | 3.1 (0.0) |
| xm540 | bam | 9 | 0.07 | 0.09 | 30.0 (30.0) | 0.0 (0.0) |
| xm540 | pd_tuned | 9 | 5.62 | 7.47 | 25.0 (30.0) | 1.2 (0.0) |
| xm540 | pd_default | 9 | 8.91 | 12.02 | 35.0 (30.0) | 4.5 (0.0) |
| xm430 | bam | 9 | 0.07 | 0.09 | 50.0 (50.0) | 1.0 (1.1) |
| xm430 | pd_tuned | 9 | 2.55 | 4.14 | 45.0 (50.0) | 3.6 (1.1) |
| xm430 | pd_default | 9 | 10.47 | 14.87 | 60.0 (50.0) | 14.3 (1.1) |

## BAM on the other firmware gains (PD models cannot follow a gain change)

| servo | kp | logs | MAE [deg] |
|---|---|---|---|
| xh540 | 400 | 18 | 0.07 |
| xm540 | 400 | 18 | 0.07 |
| xm430 | 400 | 18 | 0.07 |

## Fitted / used PD parameters

| servo | model | Kp | Kd | armature | Coulomb | delay [ms] |
|---|---|---|---|---|---|---|
| xh540 | pd_tuned | 85.2 | 4.708 | 0.0166 | 0.000 | 2.46 |
| xh540 | pd_default | 84.0 | 2.080 | 0.0380 | 0.000 | 0.00 |
| xm540 | pd_tuned | 29.5 | 1.521 | 0.0317 | 0.580 | 2.75 |
| xm540 | pd_default | 56.0 | 1.380 | 0.0380 | 0.000 | 0.00 |
| xm430 | pd_tuned | 28.8 | 1.336 | 0.0081 | 0.231 | 3.08 |
| xm430 | pd_default | 18.3 | 0.467 | 0.0380 | 0.000 | 0.00 |
