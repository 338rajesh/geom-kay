"""Generate a multi-level evaluation benchmark suite for merging_fronts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from geom_kay.merging_fronts.generate_dataset import SimConfig, generate_dataset


def build_eval_levels(num_trajectories: int) -> dict[str, tuple[str, SimConfig]]:
    """Return ordered mapping of level_name -> (description, SimConfig)."""
    base = dict(
        num_trajectories=num_trajectories,
        train_frac=0.0,
        val_frac=0.0,
        test_frac=1.0,
    )
    return {
        "level1_horizon_8s": (
            "Temporal extrapolation: T = 8.0 (1.6x training horizon)",
            SimConfig(**base, num_snapshots=40, time_end=8.0, seed=2001),
        ),
        "level2_ood_n2": (
            "Unseen circle count: N = 2 circles",
            SimConfig(**base, n_min=2, n_max=2, seed=2002),
        ),
        "level3_ood_n5": (
            "Unseen circle count: N = 5 circles (denser merging/splitting)",
            SimConfig(**base, n_min=5, n_max=5, seed=2003),
        ),
        "level4_ood_speed_fast": (
            "OOD speed: initial speeds in [2.2, 3.0]",
            SimConfig(**base, speed_min=2.2, speed_max=3.0, seed=2004),
        ),
        "level5_ood_gamma_zero": (
            "OOD damping: conservative undamped motion (gamma = 0.0)",
            SimConfig(**base, gamma_min=0.0, gamma_max=0.0, seed=2005),
        ),
        "level6_sharper_front": (
            "Front regime shift: sharper interface (beta=80.0, eta=0.007)",
            SimConfig(**base, beta=80.0, eta=0.007, seed=2006),
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate multi-level evaluation benchmark suite for merging_fronts."
    )
    ap.add_argument("-o", "--output-dir", required=True, help="Root output directory")
    ap.add_argument("--num-trajectories", type=int, default=100)
    ap.add_argument("--levels", nargs="*", default=None)
    args = ap.parse_args()

    all_levels = build_eval_levels(args.num_trajectories)
    if args.levels:
        unknown = [name for name in args.levels if name not in all_levels]
        if unknown:
            raise ValueError(f"Unknown level(s): {unknown}. Available: {list(all_levels)}")
        selected = {name: all_levels[name] for name in args.levels}
    else:
        selected = all_levels

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {"levels": {}}

    for idx, (name, (description, config)) in enumerate(selected.items(), start=1):
        print(f"\n[{idx}/{len(selected)}] Generating {name}: {description}")
        generate_dataset(config, out_root / name)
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
