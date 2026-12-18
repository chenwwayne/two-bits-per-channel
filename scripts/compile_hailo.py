#!/usr/bin/env python3
"""Compile the exported visual MSN with Hailo Dataflow Compiler 3.x."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx")
    source.add_argument(
        "--quantized-har",
        help="Resume compilation from a quantized HAR without repeating calibration",
    )
    parser.add_argument("--calibration")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--network-name", default="ceclip_visual_msn")
    parser.add_argument("--hw-arch", default="hailo8l")
    args = parser.parse_args()

    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as exc:
        raise SystemExit(
            "Hailo Dataflow Compiler is not installed. Install the DFC 3.x wheel "
            "from the Hailo Developer Zone on this x86_64 host."
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed_har = output_dir / f"{args.network_name}.parsed.har"
    quantized_har = (
        Path(args.quantized_har)
        if args.quantized_har
        else output_dir / f"{args.network_name}.quantized.har"
    )
    hef_path = output_dir / f"{args.network_name}.hef"

    calibration_samples = None
    if args.quantized_har:
        runner = ClientRunner(har=str(quantized_har))
    else:
        if not args.calibration:
            parser.error("--calibration is required with --onnx")
        calibration = np.load(args.calibration, mmap_mode="r")
        if calibration.ndim != 4:
            raise ValueError("calibration data must be NHWC [N,8,60,768]")
        calibration_samples = int(calibration.shape[0])
        runner = ClientRunner(hw_arch=args.hw_arch)
        runner.translate_onnx_model(str(Path(args.onnx)), args.network_name)
        runner.save_har(str(parsed_har))
        runner.optimize(calibration)
        runner.save_har(str(quantized_har))
    hef = runner.compile()
    hef_path.write_bytes(hef)

    report = {
        "hw_arch": args.hw_arch,
        "calibration_samples": calibration_samples,
        "parsed_har": str(parsed_har) if not args.quantized_har else None,
        "quantized_har": str(quantized_har),
        "hef": str(hef_path),
        "hef_bytes": hef_path.stat().st_size,
    }
    (output_dir / "compile_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
