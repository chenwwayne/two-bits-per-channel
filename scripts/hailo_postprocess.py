#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import numpy as np


def postprocess_adapted_tokens(
    adapted_tokens: np.ndarray,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    projection: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Mean-pool all retained tokens, then LayerNorm + projection + L2 norm."""
    tokens = np.asarray(adapted_tokens, dtype=np.float32)
    # [B, C, 1, T] -> mean over token axis -> [B, C]
    features = tokens.mean(axis=-1).reshape(-1, tokens.shape[1])
    mean = features.mean(axis=-1, keepdims=True)
    variance = ((features - mean) ** 2).mean(axis=-1, keepdims=True)
    normalized = (features - mean) / np.sqrt(variance + eps)
    normalized = normalized * norm_weight + norm_bias
    embedding = normalized @ projection
    return embedding / np.linalg.norm(embedding, axis=-1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="float32 output from hailo_infer")
    parser.add_argument("--postprocess", required=True)
    parser.add_argument("--expected-tokens", required=True)
    parser.add_argument("--expected-embedding", required=True)
    parser.add_argument("--text-embeddings", required=True)
    args = parser.parse_args()

    params = np.load(args.postprocess)
    output = (
        np.load(args.output).astype(np.float32)
        if args.output.endswith(".npy")
        else np.fromfile(args.output, dtype=np.float32)
    )
    # Reshape to [B, C, 1, T] using the expected tokens shape as reference.
    expected_tokens = np.load(args.expected_tokens).astype(np.float32)
    output = output.reshape(expected_tokens.shape)
    expected_embedding = np.load(args.expected_embedding).astype(np.float32)
    text = np.load(args.text_embeddings).astype(np.float32)
    embedding = postprocess_adapted_tokens(
        output,
        params["norm_weight"],
        params["norm_bias"],
        params["projection"],
        float(params["eps"]),
    )

    output_flat = output.reshape(-1)
    expected_flat = expected_tokens.reshape(-1)
    output_cosine = float(
        np.dot(output_flat, expected_flat)
        / (np.linalg.norm(output_flat) * np.linalg.norm(expected_flat))
    )
    embedding_flat = embedding.reshape(-1)
    expected_emb_flat = expected_embedding.reshape(-1)
    embedding_cosine = float(
        np.dot(embedding_flat, expected_emb_flat)
        / (np.linalg.norm(embedding_flat) * np.linalg.norm(expected_emb_flat))
    )
    report = {
        "raw_output_elements": int(output.size),
        "raw_max_abs_error": float(np.max(np.abs(output_flat - expected_flat))),
        "raw_cosine": output_cosine,
        "embedding_max_abs_error": float(
            np.max(np.abs(embedding - expected_embedding))
        ),
        "embedding_cosine": embedding_cosine,
        "prediction": int((embedding_flat @ text.T).argmax()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
