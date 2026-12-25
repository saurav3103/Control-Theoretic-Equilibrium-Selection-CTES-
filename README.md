# Control-Theoretic Equilibrium Selection (CTES)

An exploratory MATLAB project that ranks the local minima of a nonlinear function using solutions of the continuous algebraic Riccati equation (CARE).

## Method

At each local minimum x\*, with Hessian H:

```
A = −H,  B = I,  R = I
Q = depth(x*) · H
depth(x*) = (f_max − f(x*)) / (f_max − f_min + ε)
```

Solve the CARE for P and rank the minima by −trace(P), lowest first. This formula is used in v8; earlier scripts use other encodings of f(x\*) in Q.

## Main limitation

**depth is computed from f(x\*), so the ranking is not independent of the quantity it is compared against.** In the scalar case:

```
P = √(H² + depth·H) − H
```

P increases with depth, and P ≈ depth/2 when H ≫ depth. The rank correlations on the test functions therefore do not show an advantage over picking the lowest f(x\*). P also increases with H, so a sharp, shallower minimum can outrank a broad, deeper one.

CTES also does not find minima. They must first be located by another method, such as a grid search.

## Scripts

| Script | Experiment |
|---|---|
| `lqr_optim_v4_gaussian.m.m` | 1D, 5 Gaussian wells |
| `lqr_optim_v5_2d.m` | 2D, 5 Gaussian wells |
| `lqr_optim_v7_rastrigin.m` | 1D Rastrigin |
| `lqr_optim_v8_unified.m` | Normalised depth on Gaussian wells and Rastrigin |
| `ctes_3link_robot.m` | Choosing among inverse kinematics solutions of a 3-link planar arm |
| `ctes_inverted_pendulum.m` | Inverted pendulum experiment |

## Robot example: caveats

- The candidates solve the inverse kinematics but are not necessarily stationary points of the cost f.
- `max(depth*H, 1e-8*eye(3))` acts element-wise and can alter off-diagonal terms of Q.
- The simulation uses an identity mass matrix, so it is not a full arm dynamics model.
- The selected pose has not been shown to be energetically optimal.

![Robot workspace](Results/robot_workspace.png)

## Possible next step

Rank equilibria by properties that f alone does not describe, such as holding torque, disturbance rejection or region of attraction, and compare against existing methods.

## Requirements

MATLAB R2019b or later and the Control System Toolbox (`care`).

## Author

Saurav Avachat, MSc Systems & Control, TU Delft
