"""Generate a 2D grayscale benchmark dataset of multiple interacting circles
rendered as a diffuse moving-front phase field with smooth merging and splitting.

Physics:
    N circles (N in [n_min, n_max]) evolve in [0, L]^2 under:
      - Soft Gaussian pairwise repulsion (allows partial overlap -> merge -> split)
      - Conservative inverse-power smooth box walls (keeps outer edges inside delta)
      - Optional linear drag (dv_i/dt = -gamma * v_i)

Rendering (smooth-union SDF + tanh phase-field interface):
    d_i(u, t) = ||u - p_i(t)|| - R_i
    s(u, t)   = -(1 / beta) * log sum_i exp(-beta * d_i(u, t))
    I(u, t)   = 0.5 * (1 - tanh(s(u, t) / eta))
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STATE_COLUMNS = [
    "t",
    "x",
    "y",
    "radius",
    "vx",
    "vy",
    "speed",
]

TRAJ_PARAM_COLUMNS = [
    "num_circles",
    "gamma",
]


@dataclass(frozen=True)
class SimConfig:
    """Configuration for merging-fronts dataset generation."""

    num_trajectories: int = 500
    num_snapshots: int = 25
    time_end: float = 5.0
    box_length: float = 2.0
    delta_frac: float = 0.02
    n_min: int = 3
    n_max: int = 4
    r_min_frac: float = 0.08
    r_max_frac: float = 0.14
    speed_min: float = 1.0
    speed_max: float = 2.0
    gamma_min: float = 0.0
    gamma_max: float = 0.06
    pair_repulsion_amp: float = 3.5
    pair_sigma_scale: float = 0.45
    wall_potential_k: float = 2.0e-3
    wall_potential_power: int = 3
    init_wall_margin: float = 0.12
    beta: float = 40.0
    eta: float = 0.015
    image_size: int = 256
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 42


def _wall_force_vec(
    pos: np.ndarray, lo: np.ndarray, hi: np.ndarray, k: float, power: int
) -> np.ndarray:
    """Smooth repulsive wall force along one axis for all active circles."""
    dl = pos - lo
    dh = hi - pos
    if np.any(dl <= 0.0) or np.any(dh <= 0.0):
        raise RuntimeError("Circle exited smooth-wall domain.")
    return k * (1.0 / (dl**power) - 1.0 / (dh**power))


def _rhs(
    pos: np.ndarray,
    vel: np.ndarray,
    radii: np.ndarray,
    gamma: float,
    lo: np.ndarray,
    hi: np.ndarray,
    pair_amp: float,
    pair_sigma_scale: float,
    wall_k: float,
    wall_power: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (dpos/dt, dvel/dt) for N interacting circles."""
    n = pos.shape[0]
    acc = -gamma * vel

    acc[:, 0] += _wall_force_vec(pos[:, 0], lo, hi, wall_k, wall_power)
    acc[:, 1] += _wall_force_vec(pos[:, 1], lo, hi, wall_k, wall_power)

    if n > 1:
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
        dist_sq = np.sum(diff * diff, axis=-1)  # (N, N)
        sigma = pair_sigma_scale * (radii[:, None] + radii[None, :])
        inv_sigma_sq = 1.0 / (sigma * sigma)
        # F_ij = amp * (r_i - r_j) / sigma_ij^2 * exp(-dist^2 / (2 * sigma_ij^2))
        factor = pair_amp * inv_sigma_sq * np.exp(-0.5 * dist_sq * inv_sigma_sq)
        np.fill_diagonal(factor, 0.0)
        acc += np.sum(diff * factor[:, :, None], axis=1)

    return vel, acc


def _rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    radii: np.ndarray,
    gamma: float,
    lo: np.ndarray,
    hi: np.ndarray,
    pair_amp: float,
    pair_sigma_scale: float,
    wall_k: float,
    wall_power: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance N-body system by one classical RK4 step."""
    args = (radii, gamma, lo, hi, pair_amp, pair_sigma_scale, wall_k, wall_power)
    k1p, k1v = _rhs(pos, vel, *args)
    h = 0.5 * dt
    k2p, k2v = _rhs(pos + h * k1p, vel + h * k1v, *args)
    k3p, k3v = _rhs(pos + h * k2p, vel + h * k2v, *args)
    k4p, k4v = _rhs(pos + dt * k3p, vel + dt * k3v, *args)

    c = dt / 6.0
    return (
        pos + c * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
        vel + c * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )


def _advance_to_time(
    pos: np.ndarray,
    vel: np.ndarray,
    radii: np.ndarray,
    gamma: float,
    dt_target: float,
    lo: np.ndarray,
    hi: np.ndarray,
    pair_amp: float,
    pair_sigma_scale: float,
    wall_k: float,
    wall_power: int,
    dt_base: float = 0.003,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate N-body state forward by dt_target with adaptive wall-safe RK4."""
    remaining = dt_target
    while remaining > 1e-15:
        d_min = float(
            np.min(
                [
                    np.min(pos[:, 0] - lo),
                    np.min(hi - pos[:, 0]),
                    np.min(pos[:, 1] - lo),
                    np.min(hi - pos[:, 1]),
                ]
            )
        )
        max_speed = float(np.max(np.hypot(vel[:, 0], vel[:, 1])))
        dt_safe = 0.2 * max(d_min, 1e-5) / max(max_speed, 0.5)
        dt = min(dt_base, dt_safe, remaining)

        while True:
            try:
                npos, nvel = _rk4_step(
                    pos,
                    vel,
                    dt,
                    radii,
                    gamma,
                    lo,
                    hi,
                    pair_amp,
                    pair_sigma_scale,
                    wall_k,
                    wall_power,
                )
            except RuntimeError:
                dt *= 0.5
                if dt < 1e-9:
                    raise
                continue
            if np.all(npos > lo[:, None]) and np.all(npos < hi[:, None]):
                break
            dt *= 0.5
            if dt < 1e-9:
                raise RuntimeError("Step underflow near smooth repulsive wall.")

        pos, vel = npos, nvel
        remaining -= dt

    return pos, vel


def simulate_trajectory(
    times: np.ndarray,
    pos0: np.ndarray,
    vel0: np.ndarray,
    radii: np.ndarray,
    gamma: float,
    box_length: float,
    delta: float,
    pair_amp: float = 3.5,
    pair_sigma_scale: float = 0.45,
    wall_k: float = 2.0e-3,
    wall_power: int = 3,
) -> np.ndarray:
    """Evaluate N-circle trajectory at sorted times (starting with t = 0).

    Returns array of shape (len(times), N, len(STATE_COLUMNS)).
    """
    n = len(radii)
    lo = radii + delta
    hi = box_length - radii - delta
    if np.any(lo >= hi):
        raise ValueError("Circle radius + delta exceeds box_length.")

    states = np.zeros((len(times), n, len(STATE_COLUMNS)), dtype=np.float64)
    pos = pos0.copy()
    vel = vel0.copy()
    t_prev = 0.0

    for i, t_curr in enumerate(times):
        t_val = float(t_curr)
        dt = t_val - t_prev
        if dt < 0.0:
            raise ValueError("times must be sorted in non-decreasing order.")
        if dt > 0.0:
            pos, vel = _advance_to_time(
                pos=pos,
                vel=vel,
                radii=radii,
                gamma=gamma,
                dt_target=dt,
                lo=lo,
                hi=hi,
                pair_amp=pair_amp,
                pair_sigma_scale=pair_sigma_scale,
                wall_k=wall_k,
                wall_power=wall_power,
            )
            t_prev = t_val

        speeds = np.hypot(vel[:, 0], vel[:, 1])
        states[i, :, 0] = t_val
        states[i, :, 1] = pos[:, 0]
        states[i, :, 2] = pos[:, 1]
        states[i, :, 3] = radii
        states[i, :, 4] = vel[:, 0]
        states[i, :, 5] = vel[:, 1]
        states[i, :, 6] = speeds

    return states


def render_phase_field(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    beta: float,
    eta: float,
) -> np.ndarray:
    """Render smooth-union SDF phase field I in [0, 255] as uint8."""
    # d_i(u) = ||u - p_i|| - R_i, shape (N, H, W)
    dx = grid_x[None, :, :] - centers[:, 0, None, None]
    dy = grid_y[None, :, :] - centers[:, 1, None, None]
    d = np.sqrt(dx * dx + dy * dy) - radii[:, None, None]

    # Stable LogSumExp smooth minimum: s = -(1/beta) * log sum_i exp(-beta * d_i)
    scaled = -beta * d
    max_s = np.max(scaled, axis=0)
    sdf = -(max_s + np.log(np.sum(np.exp(scaled - max_s[None, :, :]), axis=0))) / beta

    field = 0.5 * (1.0 - np.tanh(sdf / eta))
    return np.clip(np.rint(255.0 * field), 0.0, 255.0).astype(np.uint8)


def count_overlap_events(states: np.ndarray, radii: np.ndarray) -> tuple[int, int]:
    """Count snapshot-level pairwise overlap transitions (merge and split events)."""
    n = len(radii)
    if n < 2:
        return 0, 0
    pos = states[:, :, 1:3]  # (M, N, 2)
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)  # (M, N, N)
    touch_dist = radii[:, None] + radii[None, :]
    iu = np.triu_indices(n, k=1)
    overlapping = dist[:, iu[0], iu[1]] < touch_dist[iu[0], iu[1]]  # (M, pairs)
    transitions = np.diff(overlapping.astype(np.int8), axis=0)
    merges = int(np.sum(transitions == 1))
    splits = int(np.sum(transitions == -1))
    return merges, splits


def compute_splits(
    num_trajectories: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute disjoint trajectory-level train/val/test index arrays."""
    total = train_frac + val_frac + test_frac
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(
            f"Split fractions must sum to 1.0, got {train_frac} + {val_frac} + {test_frac} = {total}."
        )
    perm = rng.permutation(num_trajectories).astype(np.int64)
    n_train = min(int(round(num_trajectories * train_frac)), num_trajectories)
    n_val = min(int(round(num_trajectories * val_frac)), num_trajectories - n_train)
    return (
        np.sort(perm[:n_train]),
        np.sort(perm[n_train : n_train + n_val]),
        np.sort(perm[n_train + n_val :]),
    )


def _sample_initial_centers(
    rng: np.random.Generator,
    radii: np.ndarray,
    box_l: float,
    delta: float,
    margin: float,
) -> np.ndarray:
    """Sample non-overlapping initial circle centers inside the interior box."""
    n = len(radii)
    pos = np.empty((n, 2), dtype=np.float64)
    for i in range(n):
        lo = radii[i] + delta + margin
        hi = box_l - radii[i] - delta - margin
        for _ in range(500):
            cand = rng.uniform(lo, hi, size=2)
            if i == 0:
                pos[i] = cand
                break
            dists = np.linalg.norm(pos[:i] - cand[None, :], axis=1)
            if np.all(dists >= 0.9 * (radii[:i] + radii[i])):
                pos[i] = cand
                break
        else:
            pos[i] = rng.uniform(lo, hi, size=2)
    return pos


def generate_dataset(config: SimConfig, output_dir: Path) -> None:
    """Simulate trajectories, render diffuse moving-front images, and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)

    box_l = config.box_length
    delta = config.delta_frac * box_l
    r_min = config.r_min_frac * box_l
    r_max = config.r_max_frac * box_l
    if 2.0 * (r_max + delta + config.init_wall_margin) >= box_l:
        raise ValueError("Circle radius + delta + init_wall_margin exceeds box_length.")

    n_traj = config.num_trajectories
    n_snap = config.num_snapshots
    n_max = config.n_max
    img_sz = config.image_size

    # Pixel coordinates on [0, L]^2 (y upward to match physical coordinates).
    coords = (np.arange(img_sz, dtype=np.float64) + 0.5) * (box_l / img_sz)
    grid_x, grid_y = np.meshgrid(coords, coords[::-1])

    images = np.zeros((n_traj, n_snap, img_sz, img_sz), dtype=np.uint8)
    states = np.zeros((n_traj, n_snap, n_max, len(STATE_COLUMNS)), dtype=np.float64)
    active_mask = np.zeros((n_traj, n_max), dtype=bool)
    traj_params = np.zeros((n_traj, len(TRAJ_PARAM_COLUMNS)), dtype=np.float64)
    merge_counts = np.zeros(n_traj, dtype=np.int64)
    split_counts = np.zeros(n_traj, dtype=np.int64)

    for j in range(n_traj):
        n_circles = int(rng.integers(config.n_min, config.n_max + 1))
        gamma = float(rng.uniform(config.gamma_min, config.gamma_max))
        radii = rng.uniform(r_min, r_max, size=n_circles)
        pos0 = _sample_initial_centers(
            rng, radii, box_l, delta, config.init_wall_margin
        )
        speeds0 = rng.uniform(config.speed_min, config.speed_max, size=n_circles)
        thetas0 = rng.uniform(0.0, 2.0 * math.pi, size=n_circles)
        vel0 = np.column_stack(
            [speeds0 * np.cos(thetas0), speeds0 * np.sin(thetas0)]
        )

        times = np.zeros(n_snap, dtype=np.float64)
        if n_snap > 1:
            times[1:] = np.sort(rng.uniform(0.0, config.time_end, size=n_snap - 1))

        traj_states = simulate_trajectory(
            times=times,
            pos0=pos0,
            vel0=vel0,
            radii=radii,
            gamma=gamma,
            box_length=box_l,
            delta=delta,
            pair_amp=config.pair_repulsion_amp,
            pair_sigma_scale=config.pair_sigma_scale,
            wall_k=config.wall_potential_k,
            wall_power=config.wall_potential_power,
        )

        states[j, :, :n_circles, :] = traj_states
        active_mask[j, :n_circles] = True
        traj_params[j] = (float(n_circles), gamma)

        m_cnt, s_cnt = count_overlap_events(traj_states, radii)
        merge_counts[j] = m_cnt
        split_counts[j] = s_cnt

        for i in range(n_snap):
            images[j, i] = render_phase_field(
                grid_x=grid_x,
                grid_y=grid_y,
                centers=traj_states[i, :, 1:3],
                radii=radii,
                beta=config.beta,
                eta=config.eta,
            )

        if (j + 1) % 25 == 0 or j == n_traj - 1:
            print(f"Rendered trajectories: {j + 1}/{n_traj}", end="\r", flush=True)

    print()

    train_idx, val_idx, test_idx = compute_splits(
        n_traj, config.train_frac, config.val_frac, config.test_frac, rng
    )

    npz_path = output_dir / "dataset.npz"
    np.savez_compressed(
        npz_path,
        images=images,
        states=states,
        active_mask=active_mask,
        traj_params=traj_params,
        merge_counts=merge_counts,
        split_counts=split_counts,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    metadata = {
        "seed": config.seed,
        "physics": {
            "system": "N_interacting_circles_soft_repulsion_and_smooth_walls",
            "pair_potential": "U_ij = A * exp(-r_ij^2 / (2 * (sigma_scale * (R_i + R_j))^2))",
            "pair_repulsion_amp": float(config.pair_repulsion_amp),
            "pair_sigma_scale": float(config.pair_sigma_scale),
            "wall_potential_k": float(config.wall_potential_k),
            "wall_potential_power": int(config.wall_potential_power),
            "solver": "adaptive wall-safe classical RK4 (dt_base=0.003)",
        },
        "rendering": {
            "type": "smooth_union_sdf_tanh_phase_field",
            "beta": float(config.beta),
            "eta": float(config.eta),
            "image_size": [img_sz, img_sz],
            "range": [0, 255],
            "dtype": "uint8",
        },
        "geometry": {
            "box_length": float(box_l),
            "bounds": [0.0, 0.0, float(box_l), float(box_l)],
            "delta_frac": float(config.delta_frac),
            "delta": float(delta),
            "r_min_frac": float(config.r_min_frac),
            "r_min": float(r_min),
            "r_max_frac": float(config.r_max_frac),
            "r_max": float(r_max),
            "init_wall_margin": float(config.init_wall_margin),
        },
        "sampling": {
            "num_trajectories": n_traj,
            "num_snapshots": n_snap,
            "time_start": 0.0,
            "time_end": float(config.time_end),
            "time_sampling": "independent_uniform_per_trajectory_sorted_with_t0_included",
            "n_circles_range": [int(config.n_min), int(config.n_max)],
            "speed_range": [float(config.speed_min), float(config.speed_max)],
            "gamma_range": [float(config.gamma_min), float(config.gamma_max)],
        },
        "splits": {
            "method": "random_disjoint_by_trajectory",
            "ratios": {
                "train": float(config.train_frac),
                "val": float(config.val_frac),
                "test": float(config.test_frac),
            },
            "counts": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
        },
        "arrays": {
            "images": {"shape": list(images.shape), "dtype": str(images.dtype)},
            "states": {"shape": list(states.shape), "dtype": str(states.dtype)},
            "active_mask": {
                "shape": list(active_mask.shape),
                "dtype": str(active_mask.dtype),
            },
            "traj_params": {
                "shape": list(traj_params.shape),
                "dtype": str(traj_params.dtype),
            },
            "merge_counts": {
                "shape": list(merge_counts.shape),
                "dtype": str(merge_counts.dtype),
            },
            "split_counts": {
                "shape": list(split_counts.shape),
                "dtype": str(split_counts.dtype),
            },
        },
        "state_columns": STATE_COLUMNS,
        "traj_param_columns": TRAJ_PARAM_COLUMNS,
        "summary_stats": {
            "merges_mean": float(merge_counts.mean()),
            "merges_max": int(merge_counts.max()),
            "splits_mean": float(split_counts.mean()),
            "splits_max": int(split_counts.max()),
            "foreground_mean_fraction": float(images.mean() / 255.0),
        },
    }

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved dataset to {npz_path}")
    print(f"Saved metadata to {meta_path}")
    print(
        f"Snapshot overlaps: merges mean={merge_counts.mean():.2f}, "
        f"splits mean={split_counts.mean():.2f}, "
        f"fg={100.0 * images.mean() / 255.0:.1f}%"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate 2D diffuse moving-front dataset with merging/splitting circles."
    )
    ap.add_argument("-o", "--output-dir", required=True, help="Output directory")
    ap.add_argument("--num-trajectories", type=int, default=500)
    ap.add_argument("--num-snapshots", type=int, default=25)
    ap.add_argument("--time-end", type=float, default=5.0)
    ap.add_argument("--box-length", type=float, default=2.0)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--n-max", type=int, default=4)
    ap.add_argument("--speed-min", type=float, default=1.0)
    ap.add_argument("--speed-max", type=float, default=2.0)
    ap.add_argument("--gamma-min", type=float, default=0.0)
    ap.add_argument("--gamma-max", type=float, default=0.06)
    ap.add_argument("--beta", type=float, default=40.0)
    ap.add_argument("--eta", type=float, default=0.015)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    config = SimConfig(
        num_trajectories=args.num_trajectories,
        num_snapshots=args.num_snapshots,
        time_end=args.time_end,
        box_length=args.box_length,
        n_min=args.n_min,
        n_max=args.n_max,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        beta=args.beta,
        eta=args.eta,
        image_size=args.image_size,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    generate_dataset(config, Path(args.output_dir))


if __name__ == "__main__":
    main()
