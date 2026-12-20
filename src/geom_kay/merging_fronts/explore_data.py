"""Explore a merging_fronts dataset.npz + metadata.json and plot sample trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geom_kay.merging_fronts.generate_dataset import simulate_trajectory


def print_summary(data: np.lib.npyio.NpzFile, metadata: dict) -> None:
    """Print dataset structure, column orders, splits, and invariant checks."""
    print("=== Dataset Arrays ===")
    for key in data.files:
        arr = data[key]
        print(f"  {key:18s} shape={str(arr.shape):24s} dtype={arr.dtype}")

    print("\n=== Column Orders ===")
    print(f"  state_columns:      {metadata['state_columns']}")
    print(f"  traj_param_columns: {metadata['traj_param_columns']}")
    print(f"  splits:             {metadata['splits']['counts']}")

    geom = metadata["geometry"]
    box_l = geom["box_length"]
    delta = geom["delta"]
    states = data["states"]
    mask = data["active_mask"]

    min_clearance = np.inf
    for j in range(states.shape[0]):
        active = mask[j]
        xs = states[j, :, active, 1]
        ys = states[j, :, active, 2]
        rs = states[j, :, active, 3]
        cl = np.min([xs - rs, box_l - xs - rs, ys - rs, box_l - ys - rs])
        min_clearance = min(min_clearance, float(cl))

    ts = states[:, :, 0, 0]
    merges = data["merge_counts"]
    splits = data["split_counts"]
    images = data["images"]

    print("\n=== Sanity Checks ===")
    print(f"  All snapshots start at t=0: {np.all(ts[:, 0] == 0.0)}")
    print(f"  Times strictly sorted:      {np.all(np.diff(ts, axis=1) >= 0.0)}")
    print(
        f"  Min wall clearance:         {min_clearance:.6f} (required >= delta={delta:.6f})"
    )
    print(
        f"  Merge events (per traj):    mean={merges.mean():.2f}, max={merges.max()}"
    )
    print(
        f"  Split events (per traj):    mean={splits.mean():.2f}, max={splits.max()}"
    )
    print(
        f"  Foreground coverage:        {100.0 * images.mean() / 255.0:.1f}%"
    )


def plot_trajectory_paths(
    data: np.lib.npyio.NpzFile,
    metadata: dict,
    selected: np.ndarray,
    out_path: Path,
) -> None:
    """Plot exact dense N-circle trajectories inside the box."""
    geom = metadata["geometry"]
    phys = metadata["physics"]
    box_l = geom["box_length"]
    delta = geom["delta"]
    time_end = metadata["sampling"]["time_end"]

    states = data["states"]
    mask = data["active_mask"]
    params = data["traj_params"]
    dense_t = np.linspace(0.0, time_end, 350)

    n_sel = len(selected)
    ncols = min(3, n_sel)
    nrows = int(np.ceil(n_sel / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows), squeeze=False
    )

    for k, traj_i in enumerate(selected):
        ax = axes[k // ncols, k % ncols]
        active = mask[traj_i]
        init_s = states[traj_i, 0, active]
        radii = init_s[:, 3]
        pos0 = init_s[:, 1:3]
        vel0 = init_s[:, 4:6]
        gamma = float(params[traj_i, 1])

        dense = simulate_trajectory(
            times=dense_t,
            pos0=pos0,
            vel0=vel0,
            radii=radii,
            gamma=gamma,
            box_length=box_l,
            delta=delta,
            pair_amp=float(phys["pair_repulsion_amp"]),
            pair_sigma_scale=float(phys["pair_sigma_scale"]),
            wall_k=float(phys["wall_potential_k"]),
            wall_power=int(phys["wall_potential_power"]),
        )

        ax.plot([0, box_l, box_l, 0, 0], [0, 0, box_l, box_l, 0], color="black", lw=1.5)
        ax.plot(
            [delta, box_l - delta, box_l - delta, delta, delta],
            [delta, delta, box_l - delta, box_l - delta, delta],
            color="gray",
            ls="--",
            lw=0.8,
            alpha=0.7,
        )

        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for c_idx in range(len(radii)):
            col = colors[c_idx % len(colors)]
            ax.plot(dense[:, c_idx, 1], dense[:, c_idx, 2], color=col, lw=1.2)
            ax.scatter([pos0[c_idx, 0]], [pos0[c_idx, 1]], color=col, s=25)
            ax.add_patch(
                plt.Circle(
                    (pos0[c_idx, 0], pos0[c_idx, 1]),
                    float(radii[c_idx]),
                    fill=False,
                    edgecolor=col,
                    lw=0.9,
                    alpha=0.7,
                )
            )
            ax.scatter(
                [dense[-1, c_idx, 1]],
                [dense[-1, c_idx, 2]],
                color=col,
                marker="x",
                s=35,
            )

        ax.set_aspect("equal")
        ax.set_xlim(-0.04 * box_l, 1.04 * box_l)
        ax.set_ylim(-0.04 * box_l, 1.04 * box_l)
        ax.set_title(
            f"traj {traj_i} | N={len(radii)} | gamma={gamma:.3f}\n"
            f"merges={int(data['merge_counts'][traj_i])}, "
            f"splits={int(data['split_counts'][traj_i])}",
            fontsize=9,
        )

    for k in range(n_sel, nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_snapshot_grid(
    data: np.lib.npyio.NpzFile,
    selected: np.ndarray,
    n_cols: int,
    out_path: Path,
) -> None:
    """Plot rendered phase-field frames across time for selected trajectories."""
    images = data["images"]
    states = data["states"]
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
            t_val = states[traj_i, snap_i, 0, 0]
            ax.set_title(f"t={t_val:.2f}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"traj {traj_i}", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Inspect structure and plot sample trajectories for merging_fronts."
    )
    ap.add_argument("-d", "--dataset-dir", required=True)
    ap.add_argument("-o", "--output-dir", default=None)
    ap.add_argument("--num-samples", type=int, default=6)
    ap.add_argument("--num-frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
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
        selected = np.sort(
            rng.choice(n_traj, size=min(args.num_samples, n_traj), replace=False)
        )
        print(f"\nSelected trajectories: {selected.tolist()}")

        paths_fp = out_dir / "trajectory_paths.png"
        grid_fp = out_dir / "snapshot_grid.png"
        plot_trajectory_paths(data, metadata, selected, paths_fp)
        plot_snapshot_grid(data, selected, args.num_frames, grid_fp)

    print(f"\nSaved plots to:\n  {paths_fp}\n  {grid_fp}")


if __name__ == "__main__":
    main()
