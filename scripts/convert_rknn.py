#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dataset",
        help="RKNN calibration dataset list; required with --quantize",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Build an INT8 RKNN model using the supplied calibration dataset",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.quantize and not args.dataset:
        parser.error("--dataset is required with --quantize")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rknn = RKNN(verbose=args.verbose)
    try:
        status = rknn.config(target_platform="rk3588", optimization_level=3)
        if status != 0:
            raise RuntimeError(f"rknn.config failed: {status}")
        status = rknn.load_onnx(model=args.onnx)
        if status != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {status}")
        status = rknn.build(
            do_quantization=args.quantize,
            dataset=args.dataset if args.quantize else None,
        )
        if status != 0:
            raise RuntimeError(f"rknn.build failed: {status}")
        status = rknn.export_rknn(str(output))
        if status != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {status}")
    finally:
        rknn.release()
    print(output)


if __name__ == "__main__":
    main()

