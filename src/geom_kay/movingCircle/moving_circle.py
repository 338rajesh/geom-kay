import argparse
import json
from pathlib import Path

import gbox as gb
import matplotlib.pyplot as plt
import numpy as np


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-o", "--output-dir", required=True, help="output directory"
    )
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    r_outer = 20.0
    r_small = 2.0
    rho_max = r_outer - r_small

    omega_range = [-5.0, 5.0]
    rho_init_range = [0.4 * rho_max, 0.7 * rho_max]
    theta_0_range = [0.0, np.pi]

    seed = 42
    time_max = 10.0

    rng = np.random.default_rng(seed)

    img_w, img_h = 256, 256
    sp = gb.ShapesPlotter(
        size=(img_w, img_h),
        background="white",
        foreground="black",
        dpi=100,
    )

    h = r_outer + 2 * r_small
    bounds = [-h, -h, h, h]

    # 1. Sample trajectories
    num_traj = 50

    rho_0 = rng.uniform(*rho_init_range, size=num_traj)
    theta_0 = rng.uniform(*theta_0_range, size=num_traj)
    omega = rng.uniform(*omega_range, size=num_traj)

    # Sample radial velocities that keep the entire trajectory valid.
    vr_min = -rho_0 / time_max
    vr_max = (rho_max - rho_0) / time_max
    vr = rng.uniform(vr_min, vr_max)

    # 2. Sample times and calculate positions
    num_points = 100
    time_points = np.linspace(0.0, time_max, num_points)

    rho_points = rho_0[:, None] + vr[:, None] * time_points[None, :]
    theta_points = theta_0[:, None] + omega[:, None] * time_points[None, :]

    x_points = rho_points * np.cos(theta_points)
    y_points = rho_points * np.sin(theta_points)

    # Plot all trajectories in physical space
    fig, ax = plt.subplots(figsize=(8, 8))

    for j in range(num_traj):
        ax.plot(x_points[j], y_points[j], linewidth=1.0, alpha=0.7)
        ax.plot(x_points[j, 0], y_points[j, 0], "o", markersize=3)
        ax.plot(x_points[j, -1], y_points[j, -1], "x", markersize=4)

    # Outer boundary and allowable center region
    ax.add_patch(plt.Circle((0, 0), r_outer, fill=False, color="black"))
    ax.add_patch(
        plt.Circle((0, 0), rho_max, fill=False, color="gray", linestyle="--")
    )

    ax.set_aspect("equal")
    ax.set_xlim(-r_outer - 1, r_outer + 1)
    ax.set_ylim(-r_outer - 1, r_outer + 1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Sampled trajectories (o = incoming, x = outgoing)")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir.joinpath("trajectories.png"))
    plt.close(fig)

    # Save dataset-generation metadata
    metadata = {
        "seed": seed,
        "geometry": {
            "outer_radius": float(r_outer),
            "moving_circle_radius": float(r_small),
            "maximum_center_radius": float(rho_max),
        },
        "sampling": {
            "num_trajectories": int(num_traj),
            "num_time_points": int(num_points),
            "time_start": 0.0,
            "time_end": float(time_max),
            "initial_radius_range": list(map(float, rho_init_range)),
            "initial_angle_range": list(map(float, theta_0_range)),
            "radial_velocity_range": [float(vr.min()), float(vr.max())],
            "angular_velocity_range": list(map(float, omega_range)),
        },
        "radial_velocity_sampling": {
            "method": "uniform_within_trajectory_specific_bounds",
            "lower_bound": "-rho_0 / time_max",
            "upper_bound": "(rho_max - rho_0) / time_max",
            "realized_min": float(vr.min()),
            "realized_max": float(vr.max()),
        },
        "trajectories": [
            {
                "trajectory_id": j,
                "rho_0": float(rho_0[j]),
                "theta_0": float(theta_0[j]),
                "v_r": float(vr[j]),
                "omega": float(omega[j]),
            }
            for j in range(num_traj)
        ],
    }

    json_fp = output_dir.joinpath("dataset_metadata.json")
    with open(json_fp, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved metadata to {json_fp}")

    # 3. Render images
    images = np.zeros(
        (num_traj, num_points, img_h, img_w),
        dtype=np.uint8,
    )

    images_dir = output_dir.joinpath("images")
    for j in range(num_traj):
        ith_traj_dir = images_dir.joinpath(f"trajectory_{j}")
        for i in range(num_points):
            print(f"Processsing: [{i}/{num_points}][{j}/{num_traj}]", end="\r")
            shapes = [
                (gb.Circle(r_outer, (0, 0)), "black"),
                (
                    gb.Circle(
                        r_small,
                        (x_points[j, i], y_points[j, i]),
                    ),
                    "white",
                ),
            ]

            images[j, i] = sp.plot(
                shapes,
                bounds=bounds,
                path=ith_traj_dir.joinpath(f"state_{i}.png"),
            )

    print("\n\n")

    # save images to disk
    np.savez(
        output_dir.joinpath("dataset.npz"),
        images=images,
        time_points=time_points,
        x_points=x_points,
        y_points=y_points,
        rho_0=rho_0,
        theta_0=theta_0,
        v_r=vr,
        omega=omega,
    )

    # 4. Visualize selected trajectories at selected times
    selected_traj = [0, 1, 2, 3]
    selected_times = [0, 24, 49, 74, 99]

    fig, axes = plt.subplots(
        len(selected_traj),
        len(selected_times),
        figsize=(12, 10),
        squeeze=False,
    )

    for row, j in enumerate(selected_traj):
        for col, i in enumerate(selected_times):
            axes[row, col].imshow(images[j, i], cmap="gray")
            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(f"t = {time_points[i]:.1f}")

        axes[row, 0].set_ylabel(f"Trajectory {j}")

    plt.tight_layout()
    traj_samples_fp = output_dir.joinpath("trajectory_samples.png")
    plt.savefig(traj_samples_fp, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
