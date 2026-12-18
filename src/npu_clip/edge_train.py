"""Edge-side MSN training on RK3588 (CPU only, no CLIP backbone).

Loads pre-extracted cloud features and trains the MSN using PyTorch CPU.
The entire training loop runs without any GPU and without the frozen CLIP
model — only the 0.72M-parameter side network is in memory.

Typical usage on Orange Pi 5 (RK3588):
    python -m npu_clip.cli edge-train \\
        --feature-dir features/eurosat_seed1 \\
        --config configs/ceclip_vitb16_live_lrd.yaml \\
        --output-dir outputs/eurosat_edge_trained
"""

from __future__ import annotations

# Limit CPU threads — the MSN is tiny (0.72M params) so using all cores
# causes thread-coordination overhead that dominates actual computation.
import torch as _torch
_torch.set_num_threads(4)

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import load_config
from .msn import CECLIPSideNetwork, ceclip_loss


class CachedFeatureDataset(Dataset):
    """Dataset wrapping pre-extracted cloud image features.

    Automatically dequantizes INT8 features to FP32 on load.
    """

    def __init__(self, features: list[dict]) -> None:
        self.features = features
        precision = features[0].get("precision", "fp32") if features else "fp32"
        self.is_quantized = precision != "fp32"

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        item = self.features[index]
        layers = item["layers"]
        if self.is_quantized:
            # Dequantize: int8 * scale → float32
            # Per-channel scales have shape [..., D], broadcast as [..., 1, D]
            scales = item["layers_scales"]
            layers = layers.float() * scales.unsqueeze(-2)
        return layers, item["original_embedding"], item["label"]


def edge_train(
    config: dict,
    feature_dir: str | Path,
    output_dir: str | Path,
    seed: int = 1,
) -> dict:
    """Train MSN on CPU using pre-extracted cloud features.

    Args:
        config: CE-CLIP config dict (only model/train sections are used)
        feature_dir: Directory containing msn_init.pt, text_features.pt,
                     train_features.pt, test_features.pt, meta.json
        output_dir: Where to save checkpoint and metrics
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    feature_dir = Path(feature_dir)
    output = Path(output_dir) / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)

    # Load metadata
    with (feature_dir / "meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)

    print(f"Edge training: {meta['dataset']}, {meta['train_examples']} train, "
          f"{meta['test_examples']} test, {meta['num_classes']} classes")

    # Load MSN initialization from CLIP
    print("Loading MSN initialization...")
    msn_init = torch.load(feature_dir / "msn_init.pt", map_location="cpu", weights_only=True)

    model_config = config["model"]
    side = CECLIPSideNetwork(
        layer_count=int(model_config["side_end_layer"]) - int(model_config["side_start_layer"]) + 1,
        visual_width=int(model_config["visual_width"]),
        text_width=int(model_config["text_width"]),
        embedding_dim=int(model_config["embedding_dim"]),
        shared_dim=int(model_config["shared_dim"]),
        rank=int(model_config["rank"]),
        residual_alpha=float(model_config["residual_alpha"]),
        visual_projection=msn_init["visual_projection"],
        text_projection=msn_init["text_projection"],
        visual_norm=(msn_init["visual_norm_weight"], msn_init["visual_norm_bias"]),
        text_norm=(msn_init["text_norm_weight"], msn_init["text_norm_bias"]),
    )
    logit_scale = msn_init["logit_scale"]
    print(f"  trainable parameters: {side.trainable_parameter_count():,}")

    # Load text features (dequantize INT8 if needed)
    print("Loading text features...")
    text_data = torch.load(feature_dir / "text_features.pt", map_location="cpu", weights_only=True)
    text_layers = text_data["layers"]
    if text_data.get("precision", "fp32") != "fp32":
        scales = text_data["layers_scales"]
        text_layers = text_layers.float() * scales.unsqueeze(-2)
        print(f"  (dequantized {text_data['precision']} text features)")
    text_original = text_data["original_embedding"]
    text_eot = text_data["eot_indices"]

    # Load image features
    print("Loading train features...")
    train_features = torch.load(feature_dir / "train_features.pt", map_location="cpu", weights_only=True)
    print("Loading test features...")
    test_features = torch.load(feature_dir / "test_features.pt", map_location="cpu", weights_only=True)

    train_dataset = CachedFeatureDataset(train_features)
    test_dataset = CachedFeatureDataset(test_features)

    train_config = config["train"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=0,  # CPU mode — no multiprocessing needed
        generator=torch.Generator().manual_seed(seed),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    # Evaluate zero-shot baseline
    print("Evaluating zero-shot baseline...")
    baseline = _evaluate(
        side, test_loader, text_layers, text_eot, text_original,
        logit_scale, use_side=False, desc="zero-shot",
    )
    print(f"  baseline accuracy: {baseline['accuracy']:.2f}%")

    # Train
    optimizer = SGD(
        side.parameters(),
        lr=float(train_config["lr"]),
        momentum=float(train_config["momentum"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    epochs = int(train_config["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history: list[dict] = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        side.train()
        totals: dict[str, float] = defaultdict(float)
        example_count = 0

        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch:02d}/{epochs}",
            leave=False,
        )
        for image_layers, cloud_embedding, labels in progress:
            optimizer.zero_grad(set_to_none=True)

            outputs = side(image_layers, text_layers, text_eot)
            logits = side.normalized_logits(
                outputs.image_embedding,
                outputs.text_embedding,
                logit_scale,
            )
            loss, parts = ceclip_loss(
                logits,
                labels,
                outputs.image_embedding,
                cloud_embedding,
                outputs.text_embedding,
                text_original,
                float(train_config["consistency_lambda"]),
            )

            loss.backward()
            optimizer.step()

            batch_size = labels.numel()
            example_count += batch_size
            for name, value in parts.items():
                totals[name] += float(value.item()) * batch_size
            progress.set_postfix(loss=f"{float(loss.item()):.4f}")

        scheduler.step()
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{name: value / example_count for name, value in totals.items()},
        }
        history.append(record)

    elapsed = time.perf_counter() - start
    print(f"Training completed in {elapsed:.1f}s ({elapsed / epochs:.1f}s/epoch)")

    # Evaluate CE-CLIP
    print("Evaluating CE-CLIP...")
    tuned = _evaluate(
        side, test_loader, text_layers, text_eot, text_original,
        logit_scale, use_side=True, desc="CE-CLIP",
    )
    print(f"  CE-CLIP accuracy: {tuned['accuracy']:.2f}%")

    result = {
        "seed": seed,
        "dataset": meta["dataset"],
        "shots": int(train_config["shots"]),
        "train_examples": len(train_dataset),
        "test_examples": len(test_dataset),
        "trainable_parameters": side.trainable_parameter_count(),
        "baseline": baseline,
        "ceclip": tuned,
        "elapsed_seconds": elapsed,
        "device": "cpu",
        "history": history,
    }

    torch.save(
        {"model": side.state_dict(), "config": config, "result": result},
        output / "checkpoint.pt",
    )
    with (output / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved to {output}")
    return result


@torch.no_grad()
def _evaluate(
    side: CECLIPSideNetwork,
    loader: DataLoader,
    text_layers: Tensor,
    text_eot: Tensor,
    text_original: Tensor,
    logit_scale: Tensor,
    *,
    use_side: bool,
    desc: str,
) -> dict:
    """Evaluate accuracy using cached features."""
    side.eval()
    if use_side:
        text_embedding = side.forward_text(text_layers, text_eot)
    else:
        text_embedding = text_original
    text_embedding = F.normalize(text_embedding, dim=-1)

    correct = 0
    total = 0
    for image_layers, _cloud_embedding, labels in tqdm(loader, desc=desc, leave=False):
        image_embedding = (
            side.forward_image(image_layers) if use_side
            else _cloud_embedding
        )
        logits = logit_scale * F.normalize(image_embedding, dim=-1) @ text_embedding.t()
        predictions = logits.argmax(dim=-1)
        correct += int((predictions == labels).sum().item())
        total += labels.numel()

    return {
        "accuracy": 100.0 * correct / total,
        "correct": correct,
        "total": total,
    }
