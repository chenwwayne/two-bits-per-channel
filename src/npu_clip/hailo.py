from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .data import CoOpSplitDataset, clip_transform
from .engine import build_backbone, build_datasets, build_side_network, encode_prompts
from .msn import CECLIPSideNetwork, MSNLayer


def _linear_as_conv(linear: nn.Linear, scale: float = 1.0) -> nn.Conv2d:
    """Copy a token-wise Linear into an equivalent 1x1 convolution."""

    conv = nn.Conv2d(
        linear.in_features,
        linear.out_features,
        kernel_size=1,
        bias=linear.bias is not None,
    )
    with torch.no_grad():
        conv.weight.copy_(linear.weight[:, :, None, None] * scale)
        if linear.bias is not None:
            conv.bias.copy_(linear.bias * scale)
    return conv


class HailoVisualLayer(nn.Module):
    """Hailo-friendly, convolutional form of one visual MSN-LR layer."""

    def __init__(self, source: MSNLayer, residual_alpha: float) -> None:
        super().__init__()
        self.down_a = _linear_as_conv(source.visual_down.a)
        self.down_b = _linear_as_conv(source.visual_down.b)
        self.shared = _linear_as_conv(source.shared)
        self.up_a = _linear_as_conv(source.visual_up.a)
        # Folding alpha into the last convolution leaves only Conv/ReLU/Add.
        self.up_b = _linear_as_conv(source.visual_up.b, residual_alpha)

    def forward(self, x: Tensor) -> Tensor:
        x = self.down_b(self.down_a(x))
        x = F.relu(x)
        x = self.shared(x)
        x = F.relu(x)
        return self.up_b(self.up_a(x))


class HailoVisualMSN(nn.Module):
    """Static Hailo graph for the visual MSN.

    Input is NCHW ``[B, 768, 8, T]`` where T is the retained token count.
    The layer dimension is represented as height and the retained-token
    dimension as width.  Output is all adapted tokens ``[B, 768, 1, T]``;
    mean pooling, LayerNorm, CLIP projection, and L2 normalization run on
    the host after Hailo inference.
    """

    def __init__(self, source: CECLIPSideNetwork) -> None:
        super().__init__()
        self.layer_count = source.layer_count
        self.visual_width = source.visual_width
        self.layers = nn.ModuleList(
            HailoVisualLayer(layer, source.residual_alpha)
            for layer in source.layers
        )

    def forward(self, cloud_features: Tensor) -> Tensor:
        adapted = cloud_features[:, :, 0:1, :]
        for index, layer in enumerate(self.layers):
            residual_base = cloud_features[:, :, index : index + 1, :]
            adapted = residual_base + layer(adapted)
        return adapted


def postprocess_adapted_cls(
    adapted_tokens: np.ndarray,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    projection: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply the small host-side tail removed from the Hailo graph.

    Input ``adapted_tokens`` has shape ``[B, C, 1, T]`` (all retained
    tokens).  Mean pooling over the token axis produces ``[B, C]``, followed
    by LayerNorm, CLIP projection, and L2 normalization.
    """

    tokens = np.asarray(adapted_tokens, dtype=np.float32)
    # Mean pool over the token dimension: [B, C, 1, T] -> [B, C]
    features = tokens.mean(axis=-1).reshape(-1, tokens.shape[1])
    mean = features.mean(axis=-1, keepdims=True)
    variance = ((features - mean) ** 2).mean(axis=-1, keepdims=True)
    normalized = (features - mean) / np.sqrt(variance + eps)
    normalized = normalized * norm_weight + norm_bias
    embedding = normalized @ projection
    return embedding / np.linalg.norm(embedding, axis=-1, keepdims=True)


def _collect_calibration_features(
    backbone: nn.Module,
    dataset: CoOpSplitDataset,
    count: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    batches: list[np.ndarray] = []
    collected = 0
    with torch.no_grad():
        for images, _labels, _paths in loader:
            cloud = backbone.extract_image(images.to(device, non_blocking=True))
            take = min(count - collected, cloud.layers.shape[0])
            # DFC calibration and HailoRT user buffers use NHWC.  Here H and W
            # are the CE-CLIP layer and token dimensions respectively.
            batches.append(
                cloud.layers[:take].detach().cpu().numpy().astype(np.float32)
            )
            collected += take
            if collected >= count:
                break
    if not batches:
        raise RuntimeError("calibration dataset is empty")
    return np.concatenate(batches, axis=0)


def export_hailo_bundle(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    device: str = "cuda:0",
    calibration_count: int = 128,
    calibration_batch_size: int = 16,
    seed: int = 1,
) -> dict:
    """Export a Hailo-8L-oriented ONNX graph and its calibration bundle."""

    import onnxruntime as ort

    config = load_config(config_path)
    device_object = torch.device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    backbone = build_backbone(config, device_object)
    side = build_side_network(config, backbone, device_object)
    checkpoint = torch.load(checkpoint_path, map_location=device_object, weights_only=False)
    side.load_state_dict(checkpoint["model"])
    side.eval()
    hailo_model = HailoVisualMSN(side).to(device_object).eval()

    train_dataset, test_dataset = build_datasets(config, seed)
    text = encode_prompts(
        backbone,
        test_dataset.classnames,
        config["model"]["prompt"],
        device_object,
    )
    with torch.no_grad():
        normalized_text = F.normalize(
            side.forward_text(text.layers, text.eot_indices), dim=-1
        )

    image, label, image_path = test_dataset[0]
    with torch.no_grad():
        cloud = backbone.extract_image(image.unsqueeze(0).to(device_object))
        sample_nchw = cloud.layers.permute(0, 3, 1, 2).contiguous()
        expected_tokens = hailo_model(sample_nchw)
        expected_embedding_torch = F.normalize(side.forward_image(cloud.layers), dim=-1)

    onnx_path = output_dir / "ceclip_visual_msn_hailo8l.onnx"
    torch.onnx.export(
        hailo_model,
        (sample_nchw,),
        str(onnx_path),
        input_names=["cloud_features"],
        output_names=["adapted_tokens"],
        opset_version=17,
        training=torch.onnx.TrainingMode.EVAL,
        do_constant_folding=False,
        dynamic_axes=None,
        dynamo=False,
    )

    sample_nchw_np = sample_nchw.detach().cpu().numpy().astype(np.float32)
    sample_nhwc_np = cloud.layers.detach().cpu().numpy().astype(np.float32)
    expected_tokens_np = expected_tokens.detach().cpu().numpy().astype(np.float32)
    expected_embedding_np = expected_embedding_torch.detach().cpu().numpy().astype(
        np.float32
    )
    norm_weight = side.visual_norm_weight.detach().cpu().numpy().astype(np.float32)
    norm_bias = side.visual_norm_bias.detach().cpu().numpy().astype(np.float32)
    projection = side.visual_projection.detach().cpu().numpy().astype(np.float32)

    host_embedding = postprocess_adapted_cls(
        expected_tokens_np, norm_weight, norm_bias, projection
    )
    host_tail_max_abs = float(np.max(np.abs(host_embedding - expected_embedding_np)))

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_tokens = session.run(None, {"cloud_features": sample_nchw_np})[0]
    onnx_max_abs = float(np.max(np.abs(onnx_tokens - expected_tokens_np)))
    onnx_cosine = float(
        np.dot(onnx_tokens.reshape(-1), expected_tokens_np.reshape(-1))
        / (np.linalg.norm(onnx_tokens) * np.linalg.norm(expected_tokens_np))
    )

    calibration_count = min(calibration_count, len(train_dataset))
    calibration = _collect_calibration_features(
        backbone,
        train_dataset,
        calibration_count,
        calibration_batch_size,
        device_object,
    )

    np.save(output_dir / "sample_input_nchw.npy", sample_nchw_np)
    np.save(output_dir / "sample_input_nhwc.npy", sample_nhwc_np)
    sample_nhwc_np.tofile(output_dir / "sample_input_float32.bin")
    np.save(output_dir / "expected_adapted_tokens.npy", expected_tokens_np)
    np.save(output_dir / "expected_image_embedding.npy", expected_embedding_np)
    text_embeddings_np = normalized_text.detach().cpu().numpy().astype(np.float32)
    np.save(output_dir / "text_embeddings.npy", text_embeddings_np)
    np.save(output_dir / "calibration_features_nhwc.npy", calibration)
    np.savez(
        output_dir / "host_postprocess.npz",
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        projection=projection,
        eps=np.asarray(1e-5, dtype=np.float32),
    )
    # Raw sidecars let the Raspberry Pi validate output without requiring
    # NumPy or PyHailoRT for its newer system Python.
    expected_tokens_np.tofile(output_dir / "expected_adapted_tokens_float32.bin")
    expected_embedding_np.tofile(output_dir / "expected_image_embedding_float32.bin")
    norm_weight.tofile(output_dir / "visual_norm_weight_float32.bin")
    norm_bias.tofile(output_dir / "visual_norm_bias_float32.bin")
    projection.tofile(output_dir / "visual_projection_float32.bin")
    text_embeddings_np.tofile(output_dir / "text_embeddings_float32.bin")

    logits = backbone.logit_scale * expected_embedding_torch @ normalized_text.t()
    metadata = {
        "checkpoint": str(checkpoint_path),
        "onnx": str(onnx_path),
        "target": "hailo8l",
        "onnx_input_shape_nchw": list(sample_nchw_np.shape),
        "hailort_input_shape_nhwc": list(sample_nhwc_np.shape),
        "output_shape": list(expected_tokens_np.shape),
        "calibration_shape_nhwc": list(calibration.shape),
        "sample_path": image_path,
        "sample_label": int(label),
        "sample_classname": test_dataset.classnames[label],
        "prediction": int(logits.argmax(dim=-1).item()),
        "prediction_classname": test_dataset.classnames[
            int(logits.argmax(dim=-1).item())
        ],
        "pytorch_onnx_max_abs_error": onnx_max_abs,
        "pytorch_onnx_cosine": onnx_cosine,
        "host_tail_max_abs_error": host_tail_max_abs,
        "host_tail": "LayerNorm + 768x512 projection + L2 normalization",
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return metadata
