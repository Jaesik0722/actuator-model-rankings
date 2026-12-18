# Stage 3: servo-level BAM vs PD (measured logs)

Open-loop rollouts against the recorded goal positions; error = simulated − measured angle.

## Held-out logs at the robot's firmware gain (kp 800)

| servo | model | logs | MAE [deg] | RMSE [deg] | step delay [ms] (measured) | overshoot [%] (measured) |
|---|---|---|---|---|---|---|
| xh540 | bam | 29 | 0.40 | 0.63 | 27.5 (28.8) | 0.0 (0.0) |
| xh540 | bam_m5_ho800 | 29 | 0.44 | 0.66 | 27.5 (28.8) | 0.0 (0.0) |
| xh540 | bam_m1 | 29 | 0.56 | 0.82 | 27.5 (28.8) | 0.0 (0.0) |
| xh540 | pd_tuned | 29 | 5.11 | 7.23 | 27.5 (28.8) | 0.0 (0.0) |
| xh540 | pd_default | 29 | 7.62 | 10.67 | 27.5 (28.8) | 3.2 (0.0) |
| xm540 | bam | 25 | 0.53 | 0.74 | 30.0 (32.5) | 0.0 (0.0) |
| xm540 | bam_m5_ho800 | 25 | 0.59 | 0.80 | 30.0 (32.5) | 0.0 (0.0) |
| xm540 | bam_m1 | 25 | 0.82 | 1.09 | 30.0 (32.5) | 0.0 (0.0) |
| xm540 | pd_tuned | 25 | 2.36 | 3.12 | 35.0 (32.5) | 0.0 (0.0) |
| xm540 | pd_default | 25 | 9.06 | 12.35 | 30.0 (32.5) | 4.7 (0.0) |
| xm430 | bam | 24 | 0.89 | 1.35 | 35.0 (26.2) | 4.6 (5.3) |
| xm430 | bam_m5_ho800 | 24 | 0.95 | 1.38 | 35.0 (26.2) | 4.6 (5.3) |
| xm430 | bam_m1 | 24 | 1.22 | 1.66 | 35.0 (26.2) | 5.8 (5.3) |
| xm430 | pd_tuned | 24 | 2.47 | 3.38 | 40.0 (26.2) | 5.5 (5.3) |
| xm430 | pd_default | 24 | 9.11 | 12.94 | 46.2 (26.2) | 18.8 (5.3) |

## Held-out kp 800 logs by trajectory: MAE [deg]

| servo | trajectory | bam | bam_m5_ho800 | bam_m1 | pd_tuned | pd_default |
|---|---|---|---|---|---|---|
| xh540 | half_sine | 0.13 | 0.13 | 0.37 | 0.43 | 1.00 |
| xh540 | lift_and_drop | 0.91 | 1.05 | 1.17 | 20.02 | 28.01 |
| xh540 | sin_sin | 0.14 | 0.15 | 0.18 | 0.19 | 1.63 |
| xh540 | sin_time_square | 0.80 | 0.81 | 0.81 | 0.84 | 2.44 |
| xh540 | steps | 0.30 | 0.31 | 0.31 | 0.21 | 0.29 |
| xh540 | up_and_down | 0.09 | 0.09 | 0.32 | 0.33 | 0.70 |
| xm540 | half_sine | 0.10 | 0.13 | 0.26 | 0.22 | 1.22 |
| xm540 | lift_and_drop | 1.66 | 1.85 | 2.36 | 8.98 | 32.47 |
| xm540 | sin_sin | 0.19 | 0.20 | 0.34 | 0.33 | 2.78 |
| xm540 | sin_time_square | 0.36 | 0.41 | 0.44 | 0.36 | 3.12 |
| xm540 | steps | 0.28 | 0.29 | 0.30 | 0.24 | 0.79 |
| xm540 | up_and_down | 0.10 | 0.11 | 0.33 | 0.22 | 1.08 |
| xm430 | half_sine | 0.41 | 0.39 | 1.07 | 0.99 | 1.47 |
| xm430 | lift_and_drop | 1.93 | 2.25 | 2.19 | 8.90 | 33.85 |
| xm430 | sin_sin | 0.25 | 0.26 | 0.51 | 0.37 | 1.91 |
| xm430 | sin_time_square | 1.08 | 1.08 | 0.96 | 0.86 | 6.52 |
| xm430 | steps | 1.03 | 1.02 | 1.22 | 0.85 | 2.83 |
| xm430 | up_and_down | 0.22 | 0.16 | 0.74 | 0.55 | 1.15 |

`lift_and_drop` switches the torque off halfway (backdriven gearbox); the other trajectories keep it on.

## BAM on the other firmware gains (PD models cannot follow a gain change): MAE [deg]

| servo | kp | logs | bam | bam_m5_ho800 | bam_m1 |
|---|---|---|---|---|---|
| xh540 | 100 | 60 | 0.58 | 0.59 | 0.90 |
| xh540 | 200 | 60 | 0.45 | 0.45 | 0.75 |
| xh540 | 400 | 60 | 0.43 | 0.43 | 0.59 |
| xm540 | 100 | 54 | 0.72 | 0.72 | 1.04 |
| xm540 | 200 | 54 | 0.55 | 0.56 | 0.88 |
| xm540 | 400 | 54 | 0.51 | 0.51 | 0.75 |
| xm430 | 100 | 54 | 1.40 | 1.39 | 2.10 |
| xm430 | 200 | 54 | 1.28 | 1.25 | 2.24 |
| xm430 | 400 | 50 | 0.89 | 0.89 | 1.49 |

## Held-out kp 800 logs, torque always on (lift_and_drop excluded): MAE [deg]

| servo | bam | bam_m5_ho800 | bam_m1 | pd_tuned | pd_default |
|---|---|---|---|---|---|
| xh540 | 0.24 | 0.25 | 0.36 | 0.36 | 1.13 |
| xm540 | 0.17 | 0.19 | 0.33 | 0.26 | 1.67 |
| xm430 | 0.62 | 0.60 | 0.96 | 0.78 | 2.60 |

## Fitted / used PD parameters

| servo | model | Kp | Kd | armature | Coulomb | delay [ms] |
|---|---|---|---|---|---|---|
| xh540 | pd_tuned | 73.8 | 3.202 | 0.0330 | 0.062 | 2.46 |
| xh540 | pd_default | 84.0 | 2.080 | 0.0380 | 0.000 | 0.00 |
| xm540 | pd_tuned | 87.3 | 4.864 | 0.0424 | 0.577 | 2.75 |
| xm540 | pd_default | 56.0 | 1.380 | 0.0380 | 0.000 | 0.00 |
| xm430 | pd_tuned | 28.0 | 0.990 | 0.0130 | 0.318 | 3.08 |
| xm430 | pd_default | 18.3 | 0.467 | 0.0380 | 0.000 | 0.00 |
