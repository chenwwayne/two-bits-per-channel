#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from npu_clip.hailo import export_hailo_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ceclip_vitb16_live_lrd.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/hailo8l_seed1_live_lrd")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calibration-count", type=int, default=128)
    parser.add_argument("--calibration-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    metadata = export_hailo_bundle(
        args.config,
        args.checkpoint,
        args.output_dir,
        device=args.device,
        calibration_count=args.calibration_count,
        calibration_batch_size=args.calibration_batch_size,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
