# Synthetic Benchmark for a Neural ODE Surrogate Model

## 1. Objective

Develop a simple, controlled synthetic dataset to investigate whether a Neural Ordinary Differential Equation (Neural ODE) can learn continuous-time dynamics from image-based observations.

The benchmark uses a small circle moving inside a larger, stationary circular domain. Although the geometry is deliberately simple, the problem incorporates explicit control conditions, trajectories, time-dependent states, and image-to-image prediction.

The primary objective is to evaluate the model's ability to predict future states from an incoming image, including states observed at arbitrary points along a trajectory, and to assess its generalization to unseen trajectories, control conditions, and prediction horizons.

## 2. Geometric configuration

Each image contains exactly two circles:

- **Outer circle:** A stationary circular domain with radius $R=25$, centered at the origin.
- **Moving circle:** A small circle with radius $r=2$, whose center moves within the outer domain.

The moving circle must remain inside the allowable region:

$$
x(t)^2+y(t)^2\leq (R-r)^2.
$$

The outer circle remains fixed throughout the evolution. The moving circle is represented by its center coordinates $(x(t),y(t))$.

The geometry is rendered as an image at each sampled time. Each image represents one instantaneous state, rather than an entire trajectory.

## 3. Governing dynamics and control conditions

The moving circle follows a prescribed dynamical system controlled by two parameters:

- **Radial velocity, $v_r$:** Determines the rate of inward or outward motion.
- **Angular velocity, $\omega$:** Determines the rate of rotation around the domain center.

The equations of motion are

$$
\frac{dx}{dt}
=
v_r\frac{x}{\sqrt{x^2+y^2}}
-\omega y,
$$


$$
\frac{dy}{dt}
=
v_r\frac{y}{\sqrt{x^2+y^2}}
+\omega x.
$$

Positive radial velocity produces outward motion, while negative radial velocity produces inward motion. Angular velocity determines the direction and rate of rotation.

For constant control conditions, the system has the analytical solution

$$
\rho(t)=\rho_0+v_rt,
\qquad
\theta(t)=\theta_0+\omega t,
$$

$$
x(t)=\rho(t)\cos\theta(t),
\qquad
y(t)=\rho(t)\sin\theta(t),
$$

where $\rho_0$ and $\theta_0$ specify the starting position.

Trajectories must be restricted to times for which the moving circle remains inside the domain and its radial coordinate remains positive. Boundary interactions are excluded from this initial benchmark.

Because the analytical solution is known, the dataset can be generated without numerical integration errors.

## 4. Trajectory and state generation

A trajectory is defined by its starting position and control conditions:

$$
\mathcal{T}
=
(x_0,y_0,v_r,\omega).
$$

Generate a collection of trajectories by sampling different starting positions, radial velocities, and angular velocities.

For each trajectory, evaluate the analytical solution at selected times:

$$
t_0,t_1,\ldots,t_n.
$$

At every sampled time, render an image

$$
X(t)=
\operatorname{Render}
\big(x(t),y(t),R,r\big).
$$

Each image contains the stationary outer circle and one moving circle at its corresponding position.

The dataset should retain the trajectory identifier, time, ground-truth position, control conditions, and rendered image. This metadata enables reproducible sampling, quantitative evaluation, and comparisons between predicted and actual physical states.

## 5. Transition-pair generation

Training examples are formed by selecting two states from the same trajectory.

Each transition consists of:

- Incoming image: $X(t)$.
- Outgoing image: $X(t+\Delta t)$.
- Control conditions: $v_r$ and $\omega$.
- Elapsed time: $\Delta t$.

Example transitions include

| Incoming time | Outgoing time | Elapsed time |
|---:|---:|---:|
| 0 | 1 | 1 |
| 1 | 2 | 1 |
| 2 | 4 | 2 |
| 3 | 6 | 3 |
| 5 | 10 | 5 |

The dataset should include both successive states and states separated by longer intervals. This allows evaluation of short-term evolution and prediction over different elapsed durations.

Importantly, the incoming state need not be the beginning of a trajectory. A model should be able to receive an image observed at any valid time and predict a subsequent state.

## 6. Neural ODE surrogate formulation

The intended surrogate is an image-to-image model with continuous-time latent dynamics.

First, an encoder maps the incoming image into a latent representation:

$$
z(t)=E_\phi(X(t)).
$$

The Neural ODE evolves the latent state according to

$$
\frac{dz}{dt}
=
f_\theta\big(z(t),v_r,\omega\big).
$$

The latent dynamics are integrated over the requested elapsed duration $\Delta t$, giving $z(t+\Delta t)$. A decoder then reconstructs the predicted outgoing image:

$$
\widehat{X}(t+\Delta t)
=
D_\psi\big(z(t+\Delta t)\big).
$$

The model therefore learns a latent representation of the observed geometry and its evolution under the specified controls.

The elapsed duration determines how long the learned dynamics are integrated. For constant controls and autonomous dynamics, the integration can be parameterized over $[0,\Delta t]$; absolute physical time is not required by the differential equation itself.

## 7. Generalization experiments

The benchmark should evaluate three distinct forms of generalization.

### A. Generalization to unseen trajectories

Train on a collection of starting positions and control combinations, then evaluate on entirely held-out trajectories.

This tests whether the model learns the dynamics rather than memorizing specific paths.

### B. Extrapolation to unseen control conditions

Train over defined ranges of radial and angular velocities, then test on control values outside those ranges.

This evaluates whether the model can generalize beyond the conditions observed during training.

### C. Extrapolation to longer prediction horizons

Train using a mixture of short and medium elapsed durations, then evaluate at longer durations than those represented in training.

This tests the stability and accuracy of long-horizon latent evolution.

For all experiments, training and test sets must be separated by complete trajectories or control configurations before transition pairs are generated. Randomly splitting overlapping transitions from the same trajectory can cause data leakage.

## 8. Evaluation

Evaluate the surrogate at two levels.

**Image-level evaluation**
- Reconstruction and prediction error between the predicted and reference images.
- Accuracy of the moving circle's predicted location as represented in the image.
- Consistency of predictions across different elapsed durations.

**State-level evaluation**
- Euclidean position error between the predicted and reference circle centers.
- Prediction error as a function of elapsed time.
- Error under unseen trajectories and control conditions.

State-level evaluation is particularly important because an image may appear visually plausible while representing an incorrect physical position.

## 9. Scope and limitations

This benchmark isolates the problem of learning controlled dynamics from image-based observations. It deliberately excludes collisions, interactions between multiple moving objects, deformation, and complex boundary conditions.

The prescribed analytical dynamics are a reference system for developing and validating the surrogate methodology. They are not intended to represent a specific physical material or simulation without further justification.

Once the benchmark is successful, the same workflow can be extended to more complex dynamical systems, time-varying controls, multiple moving objects, and image sequences obtained from physical simulations.

## Summary

The benchmark consists of a stationary circular domain and one moving circle whose trajectory is governed by explicit radial and angular controls. Multiple trajectories are generated analytically, sampled at selected times, rendered as individual images, and converted into incoming–outgoing transition pairs.

A Neural ODE surrogate is trained to evolve image encodings continuously in time under the specified controls. Its performance is evaluated on unseen trajectories, unseen control conditions, and longer prediction horizons.

The purpose is to establish a controlled, reproducible baseline for studying whether a latent Neural ODE can learn and generalize the dynamics underlying image-based data.
