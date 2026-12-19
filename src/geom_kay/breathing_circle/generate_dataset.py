"""Generate a 2D grayscale benchmark dataset of a rigid circle moving along
smooth curved arcs with linear drag and a smooth repulsive wall potential
inside a square box.

Equations of motion:
    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -omega * vy - gamma * vx + F_wall(x)
    dvy/dt =  omega * vx - gamma * vy + F_wall(y)

where the smooth inverse-power wall force keeps the circle center strictly
inside (lo, hi) = (R + delta, L - R - delta):
    F_wall(p) = k * (1 / (p - lo)^power - 1 / (hi - p)^power)

The potential U(p) diverges as p -> lo+ or p -> hi-, and because the turning
term does zero work while drag dissipates energy, total energy decreases
monotonically and the circle can never enter the buffer zone.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import gbox as gb
import numpy as np

STATE_COLUMNS = [
    "t",
    "x",
    "y",
    "radius",
    "vx",
    "vy",
    "speed",
    "theta",
    "bounce_count",
]

TRAJ_PARAM_COLUMNS = [
    "x0",
    "y0",
    "radius",
    "v0",
    "theta0",
    "omega",
    "gamma",
]

# Default sampling guards to avoid near-1D / nearly straight trajectories.
OMEGA_MIN_ABS = 0.15
MIN_AXIS_ANGLE_DEG = 10.0
INIT_WALL_MARGIN = 0.15

# Default smooth repulsive wall potential parameters:
# U(d) = k / ((power - 1) * d^(power - 1))
WALL_POTENTIAL_K = 2.0e-3
WALL_POTENTIAL_POWER = 3
WALL_TURN_ZONE = 0.35


@dataclass(frozen=True)
class SimConfig:
    """Configuration for dataset generation."""

    num_trajectories: int = 500
    num_snapshots: int = 20
    time_end: float = 4.0
    box_length: float = 2.0
    delta_frac: float = 0.02
    r_min_frac: float = 0.04
    r_max_frac: float = 0.10
    speed_min: float = 1.0
    speed_max: float = 2.0
    omega_min: float = -1.2
    omega_max: float = 1.2
    omega_min_abs: float = OMEGA_MIN_ABS
    min_axis_angle_deg: float = MIN_AXIS_ANGLE_DEG
    init_wall_margin: float = INIT_WALL_MARGIN
    gamma_min: float = 0.10
    gamma_max: float = 0.25
    wall_potential_k: float = WALL_POTENTIAL_K
    wall_potential_power: int = WALL_POTENTIAL_POWER
    wall_turn_zone: float = WALL_TURN_ZONE
    image_size: int = 256
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 42


def _wall_force(
    pos: float, lo: float, hi: float, k: float, power: int
) -> float:
    """Smooth repulsive wall force along one axis."""
    dl = pos - lo
    dh = hi - pos
    if dl <= 0.0 or dh <= 0.0:
        raise RuntimeError(
            f"State exited smooth-wall domain: pos={pos}, bounds=({lo}, {hi})."
        )
    return k * (1.0 / (dl**power) - 1.0 / (dh**power))


def _rhs(
    x: float,
    y: float,
    vx: float,
    vy: float,
    omega: float,
    gamma: float,
    lo: float,
    hi: float,
    wall_k: float,
    wall_power: int,
) -> tuple[float, float, float, float]:
    """ODE right-hand side for curved motion with drag and smooth walls."""
    ax = -omega * vy - gamma * vx + _wall_force(x, lo, hi, wall_k, wall_power)
    ay = omega * vx - gamma * vy + _wall_force(y, lo, hi, wall_k, wall_power)
    return vx, vy, ax, ay


def _rk4_step(
    x: float,
    y: float,
    vx: float,
    vy: float,
    dt: float,
    omega: float,
    gamma: float,
    lo: float,
    hi: float,
    wall_k: float,
    wall_power: int,
) -> tuple[float, float, float, float]:
    """Advance (x, y, vx, vy) by one classical RK4 step."""
    k1x, k1y, k1vx, k1vy = _rhs(
        x, y, vx, vy, omega, gamma, lo, hi, wall_k, wall_power
    )

    h = 0.5 * dt
    k2x, k2y, k2vx, k2vy = _rhs(
        x + h * k1x,
        y + h * k1y,
        vx + h * k1vx,
        vy + h * k1vy,
        omega,
        gamma,
        lo,
        hi,
        wall_k,
        wall_power,
    )
    k3x, k3y, k3vx, k3vy = _rhs(
        x + h * k2x,
        y + h * k2y,
        vx + h * k2vx,
        vy + h * k2vy,
        omega,
        gamma,
        lo,
        hi,
        wall_k,
        wall_power,
    )
    k4x, k4y, k4vx, k4vy = _rhs(
        x + dt * k3x,
        y + dt * k3y,
        vx + dt * k3vx,
        vy + dt * k3vy,
        omega,
        gamma,
        lo,
        hi,
        wall_k,
        wall_power,
    )

    c = dt / 6.0
    return (
        x + c * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + c * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
        vx + c * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx),
        vy + c * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy),
    )


def _advance_to_time(
    x: float,
    y: float,
    vx: float,
    vy: float,
    bounce_count: int,
    omega: float,
    gamma: float,
    dt_target: float,
    lo_bound: float,
    hi_bound: float,
    wall_k: float = WALL_POTENTIAL_K,
    wall_power: int = WALL_POTENTIAL_POWER,
    wall_turn_zone: float = WALL_TURN_ZONE,
    dt_base: float = 0.002,
) -> tuple[float, float, float, float, int]:
    """Integrate state forward by dt_target with adaptive wall-safe RK4 substeps."""
    remaining = dt_target
    while remaining > 1e-15:
        d_min = min(x - lo_bound, hi_bound - x, y - lo_bound, hi_bound - y)
        speed = math.hypot(vx, vy)
        dt_safe = 0.2 * max(d_min, 1e-5) / max(speed, 0.5)
        dt = min(dt_base, dt_safe, remaining)

        # Halve step if an RK4 trial ever lands too close to the singular wall.
        while True:
            try:
                nx, ny, nvx, nvy = _rk4_step(
                    x, y, vx, vy, dt, omega, gamma, lo_bound, hi_bound, wall_k, wall_power
                )
            except RuntimeError:
                dt *= 0.5
                if dt < 1e-9:
                    raise
                continue
            if lo_bound < nx < hi_bound and lo_bound < ny < hi_bound:
                break
            dt *= 0.5
            if dt < 1e-9:
                raise RuntimeError("Step underflow near smooth repulsive wall.")

        # Count smooth wall-turn reversals (velocity component flips sign near a wall).
        if (vx * nvx < 0.0) and (
            x - lo_bound < wall_turn_zone or hi_bound - x < wall_turn_zone
        ):
            bounce_count += 1
        if (vy * nvy < 0.0) and (
            y - lo_bound < wall_turn_zone or hi_bound - y < wall_turn_zone
        ):
            bounce_count += 1

        x, y, vx, vy = nx, ny, nvx, nvy
        remaining -= dt

    return x, y, vx, vy, bounce_count


def simulate_trajectory(
    times: np.ndarray,
    x0: float,
    y0: float,
    radius: float,
    v0: float,
    theta0: float,
    omega: float,
    gamma: float,
    box_length: float,
    delta: float,
    wall_k: float = WALL_POTENTIAL_K,
    wall_power: int = WALL_POTENTIAL_POWER,
    wall_turn_zone: float = WALL_TURN_ZONE,
) -> np.ndarray:
    """Evaluate a single smooth-wall trajectory at sorted times (starting with t = 0).

    Returns array of shape (len(times), len(STATE_COLUMNS)).
    """
    lo_bound = radius + delta
    hi_bound = box_length - radius - delta
    if lo_bound >= hi_bound:
        raise ValueError(
            f"Invalid domain bounds [{lo_bound}, {hi_bound}] for "
            f"radius={radius}, delta={delta}, box_length={box_length}."
        )

    states = np.zeros((len(times), len(STATE_COLUMNS)), dtype=np.float64)
    x, y = x0, y0
    vx = v0 * math.cos(theta0)
    vy = v0 * math.sin(theta0)
    bounces = 0
    t_prev = 0.0

    for i, t_curr in enumerate(times):
        t_val = float(t_curr)
        dt = t_val - t_prev
        if dt < 0.0:
            raise ValueError("times must be sorted in non-decreasing order.")
        if dt > 0.0:
            x, y, vx, vy, bounces = _advance_to_time(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                bounce_count=bounces,
                omega=omega,
                gamma=gamma,
                dt_target=dt,
                lo_bound=lo_bound,
                hi_bound=hi_bound,
                wall_k=wall_k,
                wall_power=wall_power,
                wall_turn_zone=wall_turn_zone,
            )
            t_prev = t_val

        speed = math.hypot(vx, vy)
        theta = math.atan2(vy, vx) % (2.0 * math.pi)
        states[i] = (t_val, x, y, radius, vx, vy, speed, theta, float(bounces))

    return states


def _sample_theta0(
    rng: np.random.Generator, count: int, min_axis_angle_deg: float
) -> np.ndarray:
    """Sample directions uniformly while staying >= min_axis_angle_deg from H/V axes."""
    if min_axis_angle_deg <= 0.0:
        return rng.uniform(0.0, 2.0 * math.pi, size=count)
    angles = np.empty(count, dtype=np.float64)
    filled = 0
    while filled < count:
        cand = rng.uniform(0.0, 2.0 * math.pi, size=count - filled)
        deg_mod = np.degrees(cand) % 90.0
        dist_axis = np.minimum(deg_mod, 90.0 - deg_mod)
        keep = cand[dist_axis >= min_axis_angle_deg]
        n_keep = len(keep)
        if n_keep > 0:
            angles[filled : filled + n_keep] = keep
            filled += n_keep
    return angles


def _sample_omega(
    rng: np.random.Generator,
    count: int,
    omega_min: float,
    omega_max: float,
    omega_min_abs: float,
) -> np.ndarray:
    """Sample turning rates while enforcing |omega| >= omega_min_abs."""
    if omega_min_abs <= 0.0:
        return rng.uniform(omega_min, omega_max, size=count)
    if max(abs(omega_min), abs(omega_max)) < omega_min_abs:
        raise ValueError(
            f"No valid omega in [{omega_min}, {omega_max}] satisfies |omega| >= {omega_min_abs}."
        )
    values = np.empty(count, dtype=np.float64)
    filled = 0
    while filled < count:
        cand = rng.uniform(omega_min, omega_max, size=count - filled)
        keep = cand[np.abs(cand) >= omega_min_abs]
        n_keep = len(keep)
        if n_keep > 0:
            values[filled : filled + n_keep] = keep
            filled += n_keep
    return values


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
    n_train = int(round(num_trajectories * train_frac))
    n_val = int(round(num_trajectories * val_frac))
    n_train = min(n_train, num_trajectories)
    n_val = min(n_val, num_trajectories - n_train)

    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train : n_train + n_val])
    test_idx = np.sort(perm[n_train + n_val :])
    return train_idx, val_idx, test_idx


def generate_dataset(config: SimConfig, output_dir: Path) -> None:
    """Simulate trajectories, render grayscale frames with gbox, and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)

    box_l = config.box_length
    delta = config.delta_frac * box_l
    r_min = config.r_min_frac * box_l
    r_max = config.r_max_frac * box_l

    if r_min <= 0.0 or r_min > r_max:
        raise ValueError(f"Invalid radius bounds: r_min={r_min}, r_max={r_max}.")
    if 2.0 * (r_max + delta + config.init_wall_margin) >= box_l:
        raise ValueError(
            "Initial wall margin leaves no interior region: "
            f"2*(r_max + delta + init_wall_margin) = {2.0 * (r_max + delta + config.init_wall_margin)} >= {box_l}."
        )

    n_traj = config.num_trajectories
    n_snap = config.num_snapshots

    # Sample trajectory-level parameters (excluding near-axis and near-straight paths).
    radii = rng.uniform(r_min, r_max, size=n_traj)
    lo_bounds = radii + delta
    hi_bounds = box_l - radii - delta
    x0 = rng.uniform(
        lo_bounds + config.init_wall_margin, hi_bounds - config.init_wall_margin
    )
    y0 = rng.uniform(
        lo_bounds + config.init_wall_margin, hi_bounds - config.init_wall_margin
    )
    v0 = rng.uniform(config.speed_min, config.speed_max, size=n_traj)
    theta0 = _sample_theta0(rng, n_traj, config.min_axis_angle_deg)
    omega = _sample_omega(
        rng, n_traj, config.omega_min, config.omega_max, config.omega_min_abs
    )
    gamma = rng.uniform(config.gamma_min, config.gamma_max, size=n_traj)

    traj_params = np.column_stack([x0, y0, radii, v0, theta0, omega, gamma]).astype(
        np.float64
    )

    # Sample independent random snapshot times per trajectory, always including t = 0.
    all_times = np.zeros((n_traj, n_snap), dtype=np.float64)
    if n_snap > 1:
        rand_times = rng.uniform(0.0, config.time_end, size=(n_traj, n_snap - 1))
        rand_times.sort(axis=1)
        all_times[:, 1:] = rand_times

    states = np.zeros((n_traj, n_snap, len(STATE_COLUMNS)), dtype=np.float64)
    images = np.zeros(
        (n_traj, n_snap, config.image_size, config.image_size), dtype=np.uint8
    )

    sp = gb.ShapesPlotter(
        size=(config.image_size, config.image_size),
        background=0,
        foreground=255,
        dpi=100,
    )
    bounds = [0.0, 0.0, box_l, box_l]

    for j in range(n_traj):
        states[j] = simulate_trajectory(
            times=all_times[j],
            x0=float(x0[j]),
            y0=float(y0[j]),
            radius=float(radii[j]),
            v0=float(v0[j]),
            theta0=float(theta0[j]),
            omega=float(omega[j]),
            gamma=float(gamma[j]),
            box_length=box_l,
            delta=delta,
            wall_k=config.wall_potential_k,
            wall_power=config.wall_potential_power,
            wall_turn_zone=config.wall_turn_zone,
        )

        # Verify boundary invariant for every snapshot.
        xs = states[j, :, 1]
        ys = states[j, :, 2]
        if (
            np.any(xs <= lo_bounds[j])
            or np.any(xs >= hi_bounds[j])
            or np.any(ys <= lo_bounds[j])
            or np.any(ys >= hi_bounds[j])
        ):
            raise RuntimeError(f"Trajectory {j} violated buffer boundary invariant.")

        for i in range(n_snap):
            shapes = [(gb.Circle(float(radii[j]), (float(xs[i]), float(ys[i]))), 255)]
            images[j, i] = sp.plot(shapes, bounds=bounds)

        if (j + 1) % 25 == 0 or j == n_traj - 1:
            print(f"Rendered trajectories: {j + 1}/{n_traj}", end="\r", flush=True)

    print()

    train_idx, val_idx, test_idx = compute_splits(
        num_trajectories=n_traj,
        train_frac=config.train_frac,
        val_frac=config.val_frac,
        test_frac=config.test_frac,
        rng=rng,
    )

    # Record total smooth wall turns over full [0, time_end] for summary diagnostics.
    end_bounces = np.zeros(n_traj, dtype=np.int64)
    for j in range(n_traj):
        _, _, _, _, end_bounces[j] = _advance_to_time(
            x=float(x0[j]),
            y=float(y0[j]),
            vx=float(v0[j] * math.cos(theta0[j])),
            vy=float(v0[j] * math.sin(theta0[j])),
            bounce_count=0,
            omega=float(omega[j]),
            gamma=float(gamma[j]),
            dt_target=config.time_end,
            lo_bound=float(lo_bounds[j]),
            hi_bound=float(hi_bounds[j]),
            wall_k=config.wall_potential_k,
            wall_power=config.wall_potential_power,
            wall_turn_zone=config.wall_turn_zone,
        )

    npz_path = output_dir / "dataset.npz"
    np.savez_compressed(
        npz_path,
        images=images,
        states=states,
        traj_params=traj_params,
        traj_end_bounces=end_bounces,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    snap_bounces = states[:, -1, STATE_COLUMNS.index("bounce_count")]
    metadata = {
        "seed": config.seed,
        "physics": {
            "circle_type": "rigid_per_trajectory",
            "path_type": "curved_arc_with_linear_drag_and_smooth_repulsive_walls",
            "equations": {
                "dx_dt": "vx",
                "dy_dt": "vy",
                "dvx_dt": "-omega * vy - gamma * vx + F_wall(x)",
                "dvy_dt": "omega * vx - gamma * vy + F_wall(y)",
                "F_wall": f"{config.wall_potential_k} * (1 / (p - lo)^{config.wall_potential_power} - 1 / (hi - p)^{config.wall_potential_power})",
            },
            "wall_reflection": "smooth conservative inverse-power repulsive potential",
            "wall_potential_k": float(config.wall_potential_k),
            "wall_potential_power": int(config.wall_potential_power),
            "wall_turn_zone": float(config.wall_turn_zone),
            "solver": "adaptive wall-safe classical RK4 (dt_base=0.002)",
        },
        "geometry": {
            "box_length": float(box_l),
            "bounds": bounds,
            "border_margin": False,
            "delta_frac": float(config.delta_frac),
            "delta": float(delta),
            "r_min_frac": float(config.r_min_frac),
            "r_min": float(r_min),
            "r_max_frac": float(config.r_max_frac),
            "r_max": float(r_max),
            "init_wall_margin": float(config.init_wall_margin),
            "image_size": [config.image_size, config.image_size],
            "background_value": 0,
            "foreground_value": 255,
            "renderer": "gbox.ShapesPlotter",
        },
        "sampling": {
            "num_trajectories": n_traj,
            "num_snapshots": n_snap,
            "time_start": 0.0,
            "time_end": float(config.time_end),
            "time_sampling": "independent_uniform_per_trajectory_sorted_with_t0_included",
            "speed_range": [float(config.speed_min), float(config.speed_max)],
            "theta0_range": [0.0, float(2.0 * math.pi)],
            "min_axis_angle_deg": float(config.min_axis_angle_deg),
            "omega_range": [float(config.omega_min), float(config.omega_max)],
            "omega_min_abs": float(config.omega_min_abs),
            "gamma_range": [float(config.gamma_min), float(config.gamma_max)],
            "radius_sampling": "uniform_once_per_trajectory_in_[r_min, r_max]",
            "initial_position_sampling": "uniform_in_[radius+delta+init_wall_margin, box_length-radius-delta-init_wall_margin]^2",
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
            "traj_params": {
                "shape": list(traj_params.shape),
                "dtype": str(traj_params.dtype),
            },
            "traj_end_bounces": {
                "shape": list(end_bounces.shape),
                "dtype": str(end_bounces.dtype),
            },
            "train_idx": {
                "shape": list(train_idx.shape),
                "dtype": str(train_idx.dtype),
            },
            "val_idx": {"shape": list(val_idx.shape), "dtype": str(val_idx.dtype)},
            "test_idx": {"shape": list(test_idx.shape), "dtype": str(test_idx.dtype)},
        },
        "state_columns": STATE_COLUMNS,
        "traj_param_columns": TRAJ_PARAM_COLUMNS,
        "summary_stats": {
            "end_bounces_mean": float(end_bounces.mean()),
            "end_bounces_std": float(end_bounces.std()),
            "end_bounces_min": int(end_bounces.min()),
            "end_bounces_max": int(end_bounces.max()),
            "last_snapshot_bounces_mean": float(snap_bounces.mean()),
            "last_snapshot_bounces_max": int(snap_bounces.max()),
            "radius_realized_range": [float(radii.min()), float(radii.max())],
            "v0_realized_range": [float(v0.min()), float(v0.max())],
            "omega_realized_range": [float(omega.min()), float(omega.max())],
            "gamma_realized_range": [float(gamma.min()), float(gamma.max())],
        },
    }

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved dataset to {npz_path}")
    print(f"Saved metadata to {meta_path}")
    print(
        "Smooth wall turns over [0, T]: "
        f"mean={end_bounces.mean():.2f}, std={end_bounces.std():.2f}, "
        f"min={end_bounces.min()}, max={end_bounces.max()}"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate 2D grayscale rigid-circle curved-arc+drag dataset with smooth walls."
    )
    ap.add_argument("-o", "--output-dir", required=True, help="Output directory")
    ap.add_argument("--num-trajectories", type=int, default=500)
    ap.add_argument("--num-snapshots", type=int, default=20)
    ap.add_argument("--time-end", type=float, default=4.0)
    ap.add_argument("--box-length", type=float, default=2.0)
    ap.add_argument("--delta-frac", type=float, default=0.02)
    ap.add_argument("--r-min-frac", type=float, default=0.04)
    ap.add_argument("--r-max-frac", type=float, default=0.10)
    ap.add_argument("--speed-min", type=float, default=1.0)
    ap.add_argument("--speed-max", type=float, default=2.0)
    ap.add_argument("--omega-min", type=float, default=-1.2)
    ap.add_argument("--omega-max", type=float, default=1.2)
    ap.add_argument("--gamma-min", type=float, default=0.10)
    ap.add_argument("--gamma-max", type=float, default=0.25)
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
        delta_frac=args.delta_frac,
        r_min_frac=args.r_min_frac,
        r_max_frac=args.r_max_frac,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        omega_min=args.omega_min,
        omega_max=args.omega_max,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        image_size=args.image_size,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    generate_dataset(config, Path(args.output_dir))


if __name__ == "__main__":
    main()
