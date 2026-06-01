"""Run only the unguided DDPM baseline for the five-Gaussian toy task."""

from __future__ import annotations

import argparse
from pathlib import Path

from method.omega_toy import ToyConfig, sample, save_artifacts, save_model, train_ddpm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-out", type=Path)
    for field_name, field_def in ToyConfig.__dataclass_fields__.items():
        value = field_def.default
        arg = "--" + field_name.replace("_", "-")
        if isinstance(value, int):
            parser.add_argument(arg, type=int, default=value)
        elif isinstance(value, float):
            parser.add_argument(arg, type=float, default=value)
        elif isinstance(value, str):
            parser.add_argument(arg, type=str, default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ToyConfig(
        **{
            name: getattr(args, name)
            for name in ToyConfig.__dataclass_fields__
            if hasattr(args, name)
        }
    )
    model, schedule, losses = train_ddpm(config)
    save_model(args.checkpoint_out, model, config)
    samples, traces = sample(model, schedule, config, "ddpm")
    save_artifacts(args.output_dir, config, losses, {"ddpm": samples}, {"ddpm": traces})


if __name__ == "__main__":
    main()
