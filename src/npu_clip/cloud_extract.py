"""Cloud-side feature extraction for edge training.

Run this on a GPU machine with the frozen CLIP backbone.
It pre-extracts all features the edge MSN needs and saves them to disk.
The edge device then trains using only these cached features — no CLIP
backbone, no GPU, no network during training.

Supports three precision modes:
  - fp32: original FP32 features (~1.23 MB/image, full precision)
  - int8: per-layer symmetric INT8 quantization (~0.31 MB/image, 4x smaller)
  - int4: per-layer symmetric INT4 quantization (~0.16 MB/image, 8x smaller)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from .backbone import FrozenCLIPBackbone, ImageCloudFeatures, TextCloudFeatures
from .data import CoOpSplitDataset, ImageNetDataset, clip_transform
from .engine import build_backbone, build_datasets, encode_prompts


def extract_cloud_features(
    config: dict,
    seed: int,
    output_dir: str | Path,
    device: str = "cuda:0",
    precision: str = "fp32",
) -> dict:
    """Extract and save all features needed for edge-side MSN training.

    Args:
        config: CE-CLIP config dict
        seed: random seed for few-shot sampling
        output_dir: directory for feature files
        device: cuda device for CLIP forward pass
        precision: "fp32" or "int8" — quantization mode for saved features
    """
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(f"precision must be 'fp32', 'int8', or 'int4', got '{precision}'")

    device_obj = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Build frozen backbone and datasets
    backbone = build_backbone(config, device_obj)
    train_dataset, test_dataset = build_datasets(config, seed)
    text = encode_prompts(
        backbone,
        train_dataset.classnames,
        config["model"]["prompt"],
        device_obj,
    )

    # Save MSN initialization parameters (always FP32 — used for weight init)
    vis_norm_weight, vis_norm_bias = backbone.visual_norm
    text_norm_weight, text_norm_bias = backbone.text_norm
    msn_init = {
        "visual_projection": backbone.visual_projection.detach().cpu(),
        "text_projection": backbone.text_projection.detach().cpu(),
        "visual_norm_weight": vis_norm_weight.detach().cpu(),
        "visual_norm_bias": vis_norm_bias.detach().cpu(),
        "text_norm_weight": text_norm_weight.detach().cpu(),
        "text_norm_bias": text_norm_bias.detach().cpu(),
        "logit_scale": backbone.logit_scale.detach().cpu(),
    }
    torch.save(msn_init, output / "msn_init.pt")

    # Save text features (quantized if requested)
    text_data = _quantize_text_features(text, precision)
    torch.save(text_data, output / "text_features.pt")

    # Extract and save train features
    train_features = _extract_image_features(
        backbone, train_dataset, config, device_obj, desc="train", precision=precision
    )
    torch.save(train_features, output / "train_features.pt")

    # Extract and save test features
    test_features = _extract_image_features(
        backbone, test_dataset, config, device_obj, desc="test", precision=precision
    )
    torch.save(test_features, output / "test_features.pt")

    # Save metadata
    meta = {
        "seed": seed,
        "dataset": config["data"]["name"],
        "shots": int(config["train"]["shots"]),
        "train_examples": len(train_dataset),
        "test_examples": len(test_dataset),
        "classnames": train_dataset.classnames,
        "num_classes": len(train_dataset.classnames),
        "layer_count": train_features[0]["layers"].shape[0],
        "token_count": train_features[0]["layers"].shape[1],
        "visual_width": int(config["model"]["visual_width"]),
        "text_width": int(config["model"]["text_width"]),
        "embedding_dim": int(config["model"]["embedding_dim"]),
        "precision": precision,
    }
    with (output / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Report sizes
    train_size = _feature_file_size(train_features) / 1e6
    test_size = _feature_file_size(test_features) / 1e6
    print(f"Saved to {output} (precision={precision})")
    print(f"  train: {len(train_features)} samples, ~{train_size:.1f} MB")
    print(f"  test:  {len(test_features)} samples, ~{test_size:.1f} MB")
    print(f"  text:  {text_data['layers'].shape}")
    print(f"  classes: {meta['num_classes']}")
    if precision == "int8":
        fp32_train = sum(
            f["layers"].numel() * 4 + f["original_embedding"].numel() * 4
            for f in train_features
        ) / 1e6
        print(f"  compression: {fp32_train / train_size:.1f}x vs FP32")
    return meta


def _quantize_tensor_per_layer(tensor: Tensor, bits: int = 8) -> tuple[Tensor, Tensor]:
    """Symmetric quantization with one scale per layer.

    Args:
        tensor: [L, ...] feature tensor (L = layer count)
        bits: 8 for INT8 (range [-128,127]) or 4 for INT4 (range [-8,7])

    Returns:
        (quantized int8 tensor, scale float32 tensor of shape [L])
    """
    qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
    qmin = -(1 << (bits - 1))      # -128 for int8, -8 for int4

    flat = tensor.flatten(start_dim=1)  # [L, -1]
    scales = flat.abs().max(dim=1).values / qmax  # [L]
    scales = scales.clamp(min=1e-8)  # avoid division by zero
    expanded = scales.view(-1, *([1] * (tensor.dim() - 1)))  # [L, 1, 1, ...]
    quantized = torch.round(tensor / expanded).clamp(qmin, qmax).to(torch.int8)
    return quantized, scales.to(torch.float32)


def _quantize_tensor_per_channel(tensor: Tensor, bits: int = 8) -> tuple[Tensor, Tensor]:
    """Symmetric quantization with one scale per (layer, channel).

    Outlier-robust: each feature dimension gets its own scale so a large
    value in one channel cannot coarsen the quantization of others.

    Works for arbitrary leading dimensions; always quantizes over the
    token dimension (second-to-last).

    Args:
        tensor: [..., T, D] feature tensor (T=tokens, D=channels)
        bits: 8 for INT8 or 4 for INT4

    Returns:
        (quantized int8 tensor, scale float32 tensor of shape [..., D])
    """
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))

    # Max abs over token dimension (second to last) → [..., D]
    scales = tensor.abs().amax(dim=-2) / qmax
    scales = scales.clamp(min=1e-8)
    # Broadcast: [..., 1, D]
    expanded = scales.unsqueeze(-2)
    quantized = torch.round(tensor / expanded).clamp(qmin, qmax).to(torch.int8)
    return quantized, scales.to(torch.float32)


_PRECISION_BITS = {"fp32": None, "int8": 8, "int4": 4}


def _quantize_features(tensor: Tensor, precision: str) -> tuple[Tensor, Tensor]:
    """Quantize a feature tensor using per-channel scaling.

    Per-channel (one scale per layer×dimension) is used instead of
    per-layer because CLIP features have inter-channel outliers that
    dominate per-layer scales and destroy small-valued channels.
    """
    bits = _PRECISION_BITS[precision]
    return _quantize_tensor_per_channel(tensor, bits=bits)


def _quantize_text_features(text, precision: str) -> dict:
    """Package text features with optional quantization."""
    layers = text.layers.detach().cpu()
    bits = _PRECISION_BITS.get(precision)
    if bits is not None:
        q_layers, scales = _quantize_features(layers, precision)
        return {
            "layers": q_layers,
            "layers_scales": scales,
            "original_embedding": text.original_embedding.detach().cpu(),
            "eot_indices": text.eot_indices.detach().cpu(),
            "precision": precision,
        }
    return {
        "layers": layers,
        "original_embedding": text.original_embedding.detach().cpu(),
        "eot_indices": text.eot_indices.detach().cpu(),
        "precision": "fp32",
    }


def _feature_file_size(features: list[dict]) -> int:
    """Estimate serialized size in bytes."""
    total = 0
    for f in features:
        total += f["layers"].element_size() * f["layers"].nelement()
        total += f["original_embedding"].element_size() * f["original_embedding"].nelement()
        if "layers_scales" in f:
            total += f["layers_scales"].element_size() * f["layers_scales"].nelement()
        total += 4  # label int
    return total


@torch.no_grad()
def _extract_image_features(
    backbone: FrozenCLIPBackbone,
    dataset,
    config: dict,
    device: torch.device,
    *,
    desc: str,
    precision: str = "fp32",
) -> list[dict]:
    """Extract CLIP image features for every sample in the dataset."""
    loader = DataLoader(
        dataset,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"]["workers"]),
        pin_memory=device.type == "cuda",
    )
    features: list[dict] = []
    for images, labels, _paths in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        cloud = backbone.extract_image(images)
        for i in range(images.shape[0]):
            layers = cloud.layers[i].detach().cpu()
            bits = _PRECISION_BITS.get(precision)
            if bits is not None:
                q_layers, scales = _quantize_features(layers, precision)
                features.append(
                    {
                        "layers": q_layers,
                        "layers_scales": scales,
                        "original_embedding": cloud.original_embedding[i].detach().cpu(),
                        "label": int(labels[i]),
                        "precision": precision,
                    }
                )
            else:
                features.append(
                    {
                        "layers": layers,
                        "original_embedding": cloud.original_embedding[i].detach().cpu(),
                        "label": int(labels[i]),
                        "precision": "fp32",
                    }
                )
    return features
