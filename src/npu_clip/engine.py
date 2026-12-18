from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .backbone import FrozenCLIPBackbone, TextCloudFeatures
from .data import CoOpSplitDataset, ImageNetDataset, clip_transform
from .msn import CECLIPSideNetwork, ceclip_loss


@dataclass
class Evaluation:
    accuracy: float
    correct: int
    total: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_backbone(config: dict, device: torch.device) -> FrozenCLIPBackbone:
    model_config = config["model"]
    backbone = FrozenCLIPBackbone(
        model_config["name"],
        model_config["pretrained"],
        side_start_layer=int(model_config["side_start_layer"]),
        side_end_layer=int(model_config["side_end_layer"]),
        keep_ratio=float(model_config["keep_ratio"]),
        force_quick_gelu=bool(model_config.get("force_quick_gelu", True)),
    )
    return backbone.to(device)


def build_side_network(
    config: dict, backbone: FrozenCLIPBackbone, device: torch.device
) -> CECLIPSideNetwork:
    model_config = config["model"]
    side = CECLIPSideNetwork(
        layer_count=(
            int(model_config["side_end_layer"])
            - int(model_config["side_start_layer"])
            + 1
        ),
        visual_width=int(model_config["visual_width"]),
        text_width=int(model_config["text_width"]),
        embedding_dim=int(model_config["embedding_dim"]),
        shared_dim=int(model_config["shared_dim"]),
        rank=int(model_config["rank"]),
        residual_alpha=float(model_config["residual_alpha"]),
        visual_projection=backbone.visual_projection,
        text_projection=backbone.text_projection,
        visual_norm=backbone.visual_norm,
        text_norm=backbone.text_norm,
    )
    return side.to(device)


def build_datasets(config: dict, seed: int) -> tuple[Dataset, Dataset]:
    data_config = config["data"]
    train_config = config["train"]
    crop_scale = tuple(
        float(value)
        for value in train_config.get("random_resized_crop_scale", (0.08, 1.0))
    )
    use_training_augmentation = train_config.get(
        "augmentation", "random_resized_crop"
    ) != "none"
    if str(data_config["name"]).lower() == "imagenet":
        train_dataset = ImageNetDataset(
            data_config["root"],
            "train",
            transform=clip_transform(
                training=use_training_augmentation,
                random_resized_crop_scale=crop_scale,
            ),
            shots=int(train_config["shots"]),
            seed=seed,
        )
        test_dataset = ImageNetDataset(
            data_config["root"],
            "val",
            transform=clip_transform(training=False),
        )
    else:
        train_dataset = CoOpSplitDataset(
            data_config["root"],
            data_config["split"],
            "train",
            transform=clip_transform(
                training=use_training_augmentation,
                random_resized_crop_scale=crop_scale,
            ),
            shots=int(train_config["shots"]),
            seed=seed,
        )
        test_dataset = CoOpSplitDataset(
            data_config["root"],
            data_config["split"],
            "test",
            transform=clip_transform(training=False),
        )
    if train_dataset.classnames != test_dataset.classnames:
        raise RuntimeError("train and test class names do not match")
    return train_dataset, test_dataset


@torch.no_grad()
def encode_prompts(
    backbone: FrozenCLIPBackbone,
    classnames: list[str],
    prompt_template: str,
    device: torch.device,
) -> TextCloudFeatures:
    prompts = [prompt_template.format(name.replace("_", " ")) for name in classnames]
    tokens = backbone.tokenize(prompts).to(device)
    return backbone.extract_text(tokens)


@torch.no_grad()
def evaluate(
    backbone: FrozenCLIPBackbone,
    side: CECLIPSideNetwork,
    loader: DataLoader,
    text: TextCloudFeatures,
    device: torch.device,
    *,
    use_side: bool,
    description: str,
) -> Evaluation:
    side.eval()
    if use_side:
        text_embedding = side.forward_text(text.layers, text.eot_indices)
    else:
        text_embedding = text.original_embedding
    text_embedding = F.normalize(text_embedding, dim=-1)
    correct = 0
    total = 0
    for images, labels, _paths in tqdm(loader, desc=description, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        cloud = backbone.extract_image(images)
        image_embedding = (
            side.forward_image(cloud.layers)
            if use_side
            else cloud.original_embedding
        )
        logits = backbone.logit_scale * F.normalize(image_embedding, dim=-1) @ text_embedding.t()
        predictions = logits.argmax(dim=-1)
        correct += int((predictions == labels).sum().item())
        total += labels.numel()
    return Evaluation(100.0 * correct / total, correct, total)


def train_one_seed(config: dict, seed: int, device: torch.device) -> dict:
    seed_everything(seed)
    output_dir = Path(config["output_dir"]) / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, test_dataset = build_datasets(config, seed)
    train_config = config["train"]
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=int(train_config["workers"]),
        pin_memory=device.type == "cuda",
        generator=loader_generator,
        persistent_workers=int(train_config["workers"]) > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=int(train_config["workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(train_config["workers"]) > 0,
    )

    backbone = build_backbone(config, device)
    side = build_side_network(config, backbone, device)
    text = encode_prompts(
        backbone,
        train_dataset.classnames,
        config["model"]["prompt"],
        device,
    )

    baseline = evaluate(
        backbone,
        side,
        test_loader,
        text,
        device,
        use_side=False,
        description="zero-shot CLIP",
    )

    optimizer = SGD(
        side.parameters(),
        lr=float(train_config["lr"]),
        momentum=float(train_config["momentum"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    epochs = int(train_config["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(train_config.get("amp", False)) and device.type == "cuda"
    )

    history: list[dict] = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        side.train()
        totals = defaultdict_float()
        example_count = 0
        progress = tqdm(train_loader, desc=f"seed {seed} epoch {epoch:02d}/{epochs}")
        for images, labels, _paths in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            cloud = backbone.extract_image(images)
            optimizer.zero_grad(set_to_none=True)
            amp_enabled = scaler.is_enabled()
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                outputs = side(cloud.layers, text.layers, text.eot_indices)
                logits = side.normalized_logits(
                    outputs.image_embedding,
                    outputs.text_embedding,
                    backbone.logit_scale,
                )
                loss, parts = ceclip_loss(
                    logits,
                    labels,
                    outputs.image_embedding,
                    cloud.original_embedding,
                    outputs.text_embedding,
                    text.original_embedding,
                    float(train_config["consistency_lambda"]),
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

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
    tuned = evaluate(
        backbone,
        side,
        test_loader,
        text,
        device,
        use_side=True,
        description="CE-CLIP",
    )
    result = {
        "seed": seed,
        "dataset": config["data"]["name"],
        "shots": int(train_config["shots"]),
        "train_examples": len(train_dataset),
        "test_examples": len(test_dataset),
        "trainable_parameters": side.trainable_parameter_count(),
        "baseline": asdict(baseline),
        "ceclip": asdict(tuned),
        "elapsed_seconds": elapsed,
        "history": history,
    }
    torch.save(
        {"model": side.state_dict(), "config": config, "result": result},
        output_dir / "checkpoint.pt",
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def defaultdict_float() -> dict[str, float]:
    from collections import defaultdict

    return defaultdict(float)
