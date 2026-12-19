"""Generate a multi-level evaluation benchmark suite of increasing difficulty.

All levels use the exact same dataset.npz + metadata.json schema as
generate_dataset.py, with train_frac=0.0, val_frac=0.0, test_frac=1.0 and
distinct non-overlapping RNG seeds.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from geom_kay.breathing_circle.generate_dataset import SimConfig, generate_dataset


def build_eval_levels(num_trajectories: int) -> dict[str, tuple[str, SimConfig]]:
    """Return ordered mapping of level_name -> (description, SimConfig)."""
    base = dict(
        num_trajectories=num_trajectories,
        train_frac=0.0,
        val_frac=0.0,
        test_frac=1.0,
    )
    return {
        "level1_horizon_6s": (
            "Mild temporal extrapolation: T = 6.0 (1.5x training horizon)",
            SimConfig(**base, num_snapshots=30, time_end=6.0, seed=1001),
        ),
        "level2_horizon_10s": (
            "Long-horizon extrapolation: T = 10.0 (2.5x training horizon)",
            SimConfig(**base, num_snapshots=50, time_end=10.0, seed=1002),
        ),
        "level3a_ood_speed_fast": (
            "Single-factor OOD: faster initial speed v0 in [2.2, 3.0]",
            SimConfig(**base, speed_min=2.2, speed_max=3.0, seed=1003),
        ),
        "level3b_ood_omega": (
            "Single-factor OOD: tighter curvature |omega| in [1.3, 2.0]",
            SimConfig(
                **base,
                omega_min=-2.0,
                omega_max=2.0,
                omega_min_abs=1.3,
                seed=1004,
            ),
        ),
        "level3c_ood_gamma_zero": (
            "Single-factor OOD: undamped energy-conserving motion (gamma = 0.0)",
            SimConfig(**base, gamma_min=0.0, gamma_max=0.0, seed=1005),
        ),
        "level3d_ood_gamma_high": (
            "Single-factor OOD: strong damping gamma in [0.30, 0.45]",
            SimConfig(**base, gamma_min=0.30, gamma_max=0.45, seed=1006),
        ),
        "level3e_ood_radius_small": (
            "Single-factor OOD: smaller rigid circle R in [0.025 L, 0.035 L]",
            SimConfig(**base, r_min_frac=0.025, r_max_frac=0.035, seed=1007),
        ),
        "level3f_ood_radius_large": (
            "Single-factor OOD: larger rigid circle R in [0.11 L, 0.125 L]",
            SimConfig(**base, r_min_frac=0.11, r_max_frac=0.125, seed=1008),
        ),
        "level4_combined_ood": (
            "Combined OOD: T=8.0, v0 in [2.2, 3.0], |omega| in [1.3, 2.0], gamma in [0.30, 0.45]",
            SimConfig(
                **base,
                num_snapshots=40,
                time_end=8.0,
                speed_min=2.2,
                speed_max=3.0,
                omega_min=-2.0,
                omega_max=2.0,
                omega_min_abs=1.3,
                gamma_min=0.30,
                gamma_max=0.45,
                seed=1009,
            ),
        ),
        "level5a_edge_cases": (
            "Regime shift: unfiltered near-axis angles and near-zero omega",
            SimConfig(
                **base,
                omega_min_abs=0.0,
                min_axis_angle_deg=0.0,
                seed=1010,
            ),
        ),
        "level5b_stiffer_wall": (
            "Regime shift: stiffer wall potential (k=5e-4, power=5)",
            SimConfig(
                **base,
                wall_potential_k=5.0e-4,
                wall_potential_power=5,
                seed=1011,
            ),
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate multi-level evaluation benchmark suite."
    )
    ap.add_argument("-o", "--output-dir", required=True, help="Root output directory")
    ap.add_argument(
        "--num-trajectories",
        type=int,
        default=100,
        help="Number of test trajectories per level (default: 100)",
    )
    ap.add_argument(
        "--levels",
        nargs="*",
        default=None,
        help="Optional subset of level names to generate (default: all)",
    )
    args = ap.parse_args()

    all_levels = build_eval_levels(args.num_trajectories)
    if args.levels:
        unknown = [name for name in args.levels if name not in all_levels]
        if unknown:
            raise ValueError(
                f"Unknown level(s): {unknown}. Available: {list(all_levels)}"
            )
        selected = {name: all_levels[name] for name in args.levels}
    else:
        selected = all_levels

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = {"levels": {}}
    for idx, (name, (description, config)) in enumerate(selected.items(), start=1):
        print(f"\n[{idx}/{len(selected)}] Generating {name}: {description}")
        level_dir = out_root / name
        generate_dataset(config, level_dir)
        manifest["levels"][name] = {
            "description": description,
            "path": str(name),
            "config": asdict(config),
        }

    manifest_path = out_root / "suite_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved evaluation suite manifest to {manifest_path}")


if __name__ == "__main__":
    main()
