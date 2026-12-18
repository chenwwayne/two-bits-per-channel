#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np
from rknnlite.api import RKNNLite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--text-embeddings")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    sample = np.load(args.input).astype(np.float32)
    expected = np.load(args.expected).astype(np.float32)
    runtime = RKNNLite()
    try:
        status = runtime.load_rknn(args.model)
        if status != 0:
            raise RuntimeError(f"load_rknn failed: {status}")
        status = runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
        if status != 0:
            raise RuntimeError(f"init_runtime failed: {status}")
        for _ in range(args.warmup):
            runtime.inference(inputs=[sample])
        timings = []
        output = None
        for _ in range(args.runs):
            start = time.perf_counter()
            output = runtime.inference(inputs=[sample])[0]
            timings.append((time.perf_counter() - start) * 1000.0)
    finally:
        runtime.release()

    output = np.asarray(output, dtype=np.float32)
    flat_output = output.reshape(-1)
    flat_expected = expected.reshape(-1)
    cosine = float(
        np.dot(flat_output, flat_expected)
        / (np.linalg.norm(flat_output) * np.linalg.norm(flat_expected))
    )
    report = {
        "output_shape": list(output.shape),
        "max_abs_error": float(np.max(np.abs(output.reshape(expected.shape) - expected))),
        "cosine": cosine,
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_p50": float(np.percentile(timings, 50)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
        "process_peak_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        "runs": args.runs,
    }
    if args.text_embeddings:
        text = np.load(args.text_embeddings).astype(np.float32)
        report["prediction"] = int((flat_output @ text.T).argmax())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
