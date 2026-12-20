# Diffuse Moving-Fronts Multi-Circle Dataset (`merging_fronts`)

Synthetic 2D grayscale benchmark of `N` interacting circles (`N ∈ {3, 4}`) rendered as a smooth-union signed-distance **diffuse phase field** (`tanh` moving front) with smooth merging, neck formation, and splitting.

## Physics & Rendering

- **Pairwise soft-core repulsion:**
  $$U_{ij}(r_{ij}) = A \exp\!\left(-\frac{r_{ij}^2}{2\sigma_{ij}^2}\right), \qquad \sigma_{ij} = 0.45\,(R_i + R_j)$$
  Allows circles to overlap and merge smoothly before pushing apart and splitting.
- **Smooth box walls:** conservative inverse-power potential keeping every circle outside the $\delta = 0.02\,L$ buffer zone.
- **Diffuse moving-front rendering:**
  $$d_i(\mathbf{u}, t) = \|\mathbf{u} - \mathbf{p}_i(t)\| - R_i, \qquad s(\mathbf{u}, t) = -\frac{1}{\beta}\log\sum_{i=1}^{N} e^{-\beta d_i(\mathbf{u}, t)}, \qquad I(\mathbf{u}, t) = \frac{1}{2}\left(1 - \tanh\!\left(\frac{s(\mathbf{u}, t)}{\eta}\right)\right).$$

## Outputs (`dataset.npz` + `metadata.json`)

- `images`: `uint8` `(N_traj, N_snap, 256, 256)`
- `states`: `float64` `(N_traj, N_snap, N_max, 7)` — `["t", "x", "y", "radius", "vx", "vy", "speed"]`
- `active_mask`: `bool` `(N_traj, N_max)`
- `traj_params`: `float64` `(N_traj, 2)` — `["num_circles", "gamma"]`
- `merge_counts`, `split_counts`: `int64` `(N_traj,)`
- `train_idx`, `val_idx`, `test_idx`: `int64` (`80 / 10 / 10` trajectory split)

## Usage

Generate main dataset:
```bash
uv run python -m geom_kay.merging_fronts.generate_dataset -o data/merging_fronts
```

Explore and plot sample trajectories & moving fronts:
```bash
uv run python -m geom_kay.merging_fronts.explore_data -d data/merging_fronts
```

Generate the 6-level OOD evaluation suite (`T=8s`, `N=2`, `N=5`, fast speed, `gamma=0`, sharper front):
```bash
uv run python -m geom_kay.merging_fronts.generate_eval_suite -o data/merging_fronts_eval
```
