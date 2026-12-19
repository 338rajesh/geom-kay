"""Explore a generated dataset.npz + metadata.json and plot random trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geom_kay.breathing_circle.generate_dataset import simulate_trajectory


def print_summary(data: np.lib.npyio.NpzFile, metadata: dict) -> None:
    """Print dataset structure, column orders, splits, and invariant checks."""
    print("=== Dataset Arrays ===")
    for key in data.files:
        arr = data[key]
        print(f"  {key:18s} shape={str(arr.shape):22s} dtype={arr.dtype}")

    print("\n=== Column Orders ===")
    print(f"  state_columns:      {metadata['state_columns']}")
    print(f"  traj_param_columns: {metadata['traj_param_columns']}")

    print("\n=== Splits ===")
    print(f"  ratios: {metadata['splits']['ratios']}")
    print(f"  counts: {metadata['splits']['counts']}")

    geom = metadata["geometry"]
    box_l = geom["box_length"]
    delta = geom["delta"]
    state_cols = metadata["state_columns"]
    idx_x = state_cols.index("x")
    idx_y = state_cols.index("y")
    idx_r = state_cols.index("radius")
    idx_t = state_cols.index("t")
    idx_v = state_cols.index("speed")

    states = data["states"]
    xs = states[:, :, idx_x]
    ys = states[:, :, idx_y]
    rs = states[:, :, idx_r]
    ts = states[:, :, idx_t]
    vs = states[:, :, idx_v]

    min_clearance = np.min(
        np.stack([xs - rs, box_l - xs - rs, ys - rs, box_l - ys - rs], axis=0)
    )
    print("\n=== Sanity Checks ===")
    print(f"  All snapshots start at t=0: {np.all(ts[:, 0] == 0.0)}")
    print(f"  Times strictly sorted:      {np.all(np.diff(ts, axis=1) >= 0.0)}")
    print(
        f"  Min wall clearance:         {min_clearance:.6f} (required >= delta={delta:.6f})"
    )
    print(
        f"  Speed range across snaps:   [{vs.min():.4f}, {vs.max():.4f}]"
    )

    train_s = set(data["train_idx"].tolist())
    val_s = set(data["val_idx"].tolist())
    test_s = set(data["test_idx"].tolist())
    disjoint = not (train_s & val_s or train_s & test_s or val_s & test_s)
    print(f"  Splits pairwise disjoint:   {disjoint}")

    bounces = data["traj_end_bounces"]
    print("\n=== Smooth Wall-Turn Statistics (full [0, T]) ===")
    print(
        f"  mean={bounces.mean():.2f}, std={bounces.std():.2f}, "
        f"median={np.median(bounces):.1f}, min={bounces.min()}, max={bounces.max()}"
    )

    images = data["images"]
    print("\n=== Image Statistics ===")
    print(
        f"  min={images.min()}, max={images.max()}, "
        f"mean_intensity={images.mean():.2f}"
    )


def plot_trajectory_paths(
    data: np.lib.npyio.NpzFile,
    metadata: dict,
    selected: np.ndarray,
    out_path: Path,
) -> None:
    """Plot dense exact curves and sampled snapshot locations for selected trajectories."""
    box_l = metadata["geometry"]["box_length"]
    delta = metadata["geometry"]["delta"]
    time_end = metadata["sampling"]["time_end"]
    state_cols = metadata["state_columns"]
    param_cols = metadata["traj_param_columns"]

    states = data["states"]
    params = data["traj_params"]
    dense_t = np.linspace(0.0, time_end, 400)

    n_sel = len(selected)
    ncols = min(3, n_sel)
    nrows = int(np.ceil(n_sel / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows), squeeze=False
    )

    for k, traj_i in enumerate(selected):
        ax = axes[k // ncols, k % ncols]
        p = dict(zip(param_cols, params[traj_i]))

        dense_states = simulate_trajectory(
            times=dense_t,
            x0=float(p["x0"]),
            y0=float(p["y0"]),
            radius=float(p["radius"]),
            v0=float(p["v0"]),
            theta0=float(p["theta0"]),
            omega=float(p["omega"]),
            gamma=float(p["gamma"]),
            box_length=box_l,
            delta=delta,
            wall_k=float(metadata["physics"]["wall_potential_k"]),
            wall_power=int(metadata["physics"]["wall_potential_power"]),
            wall_turn_zone=float(metadata["physics"]["wall_turn_zone"]),
        )

        # Box and buffer zone outline.
        ax.plot(
            [0, box_l, box_l, 0, 0],
            [0, 0, box_l, box_l, 0],
            color="black",
            linewidth=1.5,
        )
        ax.plot(
            [delta, box_l - delta, box_l - delta, delta, delta],
            [delta, delta, box_l - delta, box_l - delta, delta],
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
        )

        # Exact continuous trajectory + sampled snapshot points.
        ax.plot(dense_states[:, 1], dense_states[:, 2], color="tab:blue", linewidth=1.3)
        sx = states[traj_i, :, state_cols.index("x")]
        sy = states[traj_i, :, state_cols.index("y")]
        ax.scatter(sx, sy, color="tab:orange", s=16, zorder=3, label="snapshots")
        ax.scatter([sx[0]], [sy[0]], color="tab:green", s=45, zorder=4, label="t=0")
        ax.scatter(
            [dense_states[-1, 1]],
            [dense_states[-1, 2]],
            color="tab:red",
            marker="x",
            s=45,
            zorder=4,
            label="t=T",
        )

        # Draw rigid circle at t=0 for scale.
        ax.add_patch(
            plt.Circle(
                (sx[0], sy[0]),
                float(p["radius"]),
                fill=False,
                edgecolor="tab:green",
                linewidth=1.0,
                alpha=0.8,
            )
        )

        ax.set_aspect("equal")
        ax.set_xlim(-0.04 * box_l, 1.04 * box_l)
        ax.set_ylim(-0.04 * box_l, 1.04 * box_l)
        ax.set_title(
            f"traj {traj_i} | R={p['radius']:.3f} | v0={p['v0']:.2f}\n"
            f"omega={p['omega']:+.2f}, gamma={p['gamma']:.2f}, "
            f"bounces={int(data['traj_end_bounces'][traj_i])}",
            fontsize=9,
        )
        if k == 0:
            ax.legend(fontsize=7, loc="upper right")

    for k in range(n_sel, nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_snapshot_grid(
    data: np.lib.npyio.NpzFile,
    metadata: dict,
    selected: np.ndarray,
    n_cols: int,
    out_path: Path,
) -> None:
    """Plot rendered grayscale frames at evenly indexed snapshots for selected trajectories."""
    images = data["images"]
    states = data["states"]
    state_cols = metadata["state_columns"]
    idx_t = state_cols.index("t")
    idx_v = state_cols.index("speed")
    idx_b = state_cols.index("bounce_count")

    n_snap = images.shape[1]
    snap_indices = np.linspace(0, n_snap - 1, min(n_cols, n_snap), dtype=int)

    fig, axes = plt.subplots(
        len(selected),
        len(snap_indices),
        figsize=(2.2 * len(snap_indices), 2.3 * len(selected)),
        squeeze=False,
    )

    for r, traj_i in enumerate(selected):
        for c, snap_i in enumerate(snap_indices):
            ax = axes[r, c]
            ax.imshow(images[traj_i, snap_i], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            t_val = states[traj_i, snap_i, idx_t]
            v_val = states[traj_i, snap_i, idx_v]
            b_val = int(states[traj_i, snap_i, idx_b])
            ax.set_title(f"t={t_val:.2f} v={v_val:.2f} b={b_val}", fontsize=7)
            if c == 0:
                ax.set_ylabel(f"traj {traj_i}", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_histograms(
    data: np.lib.npyio.NpzFile, metadata: dict, out_path: Path
) -> None:
    """Plot summary distributions of trajectory controls, bounces, and snapshot times."""
    params = data["traj_params"]
    param_cols = metadata["traj_param_columns"]
    states = data["states"]
    idx_t = metadata["state_columns"].index("t")
    bounces = data["traj_end_bounces"]

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    plots = [
        (bounces, "End bounces over [0, T]", np.arange(bounces.min(), bounces.max() + 2) - 0.5),
        (params[:, param_cols.index("radius")], "Circle radius R", 20),
        (params[:, param_cols.index("v0")], "Initial speed v0", 20),
        (params[:, param_cols.index("omega")], "Turning rate omega", 20),
        (params[:, param_cols.index("gamma")], "Drag coefficient gamma", 20),
        (states[:, 1:, idx_t].ravel(), "Random snapshot times (t > 0)", 25),
    ]

    for ax, (vals, title, bins) in zip(axes.ravel(), plots):
        ax.hist(vals, bins=bins, color="tab:blue", alpha=0.8, edgecolor="white")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Inspect structure and plot sample trajectories from dataset.npz."
    )
    ap.add_argument(
        "-d", "--dataset-dir", required=True, help="Directory containing dataset.npz and metadata.json"
    )
    ap.add_argument(
        "-o", "--output-dir", default=None, help="Where to save exploration plots (default: <dataset-dir>/exploration)"
    )
    ap.add_argument("--num-samples", type=int, default=6, help="Number of random trajectories to plot")
    ap.add_argument("--num-frames", type=int, default=6, help="Number of frames per row in snapshot grid")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for random trajectory selection")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "exploration"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    with np.load(dataset_dir / "dataset.npz") as data:
        print_summary(data, metadata)

        rng = np.random.default_rng(args.seed)
        n_traj = data["images"].shape[0]
        n_sel = min(args.num_samples, n_traj)
        selected = np.sort(rng.choice(n_traj, size=n_sel, replace=False))
        print(f"\nSelected random trajectories for plotting: {selected.tolist()}")

        paths_fp = out_dir / "trajectory_paths.png"
        grid_fp = out_dir / "snapshot_grid.png"
        hist_fp = out_dir / "summary_histograms.png"

        plot_trajectory_paths(data, metadata, selected, paths_fp)
        plot_snapshot_grid(data, metadata, selected, args.num_frames, grid_fp)
        plot_histograms(data, metadata, hist_fp)

    print(f"\nSaved plots to:\n  {paths_fp}\n  {grid_fp}\n  {hist_fp}")


if __name__ == "__main__":
    main()
