# Smooth Curved-Arc Rigid Circle Dataset (`breathing_circle`)

Synthetic 2D grayscale image benchmark of a rigid white circle moving inside a square box `[0, L]²` on a black background, governed by smooth curved-arc dynamics with linear drag and a conservative inverse-power repulsive wall potential.

## Equations of Motion

$$
\frac{dx}{dt} = v_x, \qquad
\frac{dy}{dt} = v_y,
$$

$$
\frac{dv_x}{dt} = -\omega v_y - \gamma v_x + F_{\text{wall}}(x), \qquad
\frac{dv_y}{dt} = \omega v_x - \gamma v_y + F_{\text{wall}}(y),
$$

with smooth repulsive wall force keeping the circle center strictly inside $(\text{lo}, \text{hi}) = (R + \delta,\, L - R - \delta)$:

$$
F_{\text{wall}}(p) = k\left(\frac{1}{(p - \text{lo})^3} - \frac{1}{(\text{hi} - p)^3}\right), \qquad k = 2.0 \times 10^{-3}.
$$

Because the turning term does zero work, the wall potential diverges at the boundaries, and linear drag dissipates energy ($\frac{dE}{dt} = -\gamma \|\mathbf{v}\|^2 \le 0$), trajectories are smooth ($C^\infty$) everywhere and strictly guaranteed to keep the circle outside the $\delta$ buffer zone. Integration uses adaptive wall-safe classical RK4.

## Default Parameters

| Parameter | Default | Description |
|---|---|---|
| `num_trajectories` | `500` | Total simulations |
| `num_snapshots` | `20` | Frames per simulation (`t = 0` + 19 random sorted times) |
| `time_end` | `4.0` | Simulation horizon `T` |
| `box_length` | `2.0` | Square box side length `L` (no border margin) |
| `delta_frac` | `0.02` | Wall buffer `δ = 0.02 L` |
| `r_min_frac`, `r_max_frac` | `0.04`, `0.10` | Rigid circle radius sampled once per trajectory in `[0.04 L, 0.10 L]` |
| `speed_min`, `speed_max` | `1.0`, `2.0` | Initial speed `v0` |
| `omega_min`, `omega_max` | `-1.2`, `1.2` | Constant turning rate `ω` with `\|ω\| >= 0.15` |
| `theta0` | `[0, 2π)` | Uniform direction staying `>= 10°` from H/V axes |
| `gamma_min`, `gamma_max` | `0.10`, `0.25` | Linear drag coefficient `γ` (1 / time) |
| `image_size` | `256` | Output grayscale resolution (`256 × 256`, `uint8`) |
| `train / val / test` | `0.8 / 0.1 / 0.1` | Disjoint trajectory-level split |

Initial centers are sampled uniformly inside `[R + δ + 0.15, L - R - δ - 0.15]²` so trajectories never start on the steep wall barrier.

## Outputs

- `dataset.npz` (saved with `np.savez_compressed`):
  - `images`: `uint8` `(N, M, H, W)`
  - `states`: `float64` `(N, M, 9)` — columns listed in `metadata.json["state_columns"]`
  - `traj_params`: `float64` `(N, 7)` — columns listed in `metadata.json["traj_param_columns"]`
  - `traj_end_bounces`: `int64` `(N,)` — smooth wall-turn reversals over `[0, T]`
  - `train_idx`, `val_idx`, `test_idx`: `int64` trajectory indices
- `metadata.json`: full config, equations, array schemas, column orders, split info, and summary stats.

## Usage

Generate the dataset:

```bash
uv run python -m geom_kay.breathing_circle.generate_dataset -o data/curved_circle
```

Explore the generated dataset and save diagnostic plots:

```bash
uv run python -m geom_kay.breathing_circle.explore_data -d data/curved_circle
```

Generate the multi-level evaluation benchmark suite (`L1`–`L5`, 100 test trajectories per level):

```bash
uv run python -m geom_kay.breathing_circle.generate_eval_suite -o data/eval_suite
```

To generate a subset of levels:

```bash
uv run python -m geom_kay.breathing_circle.generate_eval_suite -o data/eval_suite --levels level1_horizon_6s level3c_ood_gamma_zero level5b_stiffer_wall
```
