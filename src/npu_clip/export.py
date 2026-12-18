from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import load_config
from .data import CoOpSplitDataset, clip_transform
from .engine import build_backbone, build_side_network, encode_prompts


class ImageSideExport(nn.Module):
    """Static image-side MSN graph used for ONNX and RKNN export."""

    def __init__(self, side: nn.Module, layer_count: int, token_count: int) -> None:
        super().__init__()
        self.side = side
        self.layer_count = layer_count
        self.token_count = token_count

    def forward(self, flattened_cloud_features: Tensor) -> Tensor:
        features = flattened_cloud_features.reshape(
            flattened_cloud_features.shape[0],
            self.layer_count,
            self.token_count,
            flattened_cloud_features.shape[-1],
        )
        return F.normalize(self.side.forward_image(features), dim=-1)


def export_edge_bundle(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    device: str = "cuda:0",
) -> dict:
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

    dataset = CoOpSplitDataset(
        config["data"]["root"],
        config["data"]["split"],
        "test",
        transform=clip_transform(training=False),
    )
    text = encode_prompts(
        backbone,
        dataset.classnames,
        config["model"]["prompt"],
        device_object,
    )
    with torch.no_grad():
        normalized_text = F.normalize(
            side.forward_text(text.layers, text.eot_indices), dim=-1
        )

    image, label, image_path = dataset[0]
    image = image.unsqueeze(0).to(device_object)
    with torch.no_grad():
        cloud = backbone.extract_image(image)
    layer_count = cloud.layers.shape[1]
    token_count = cloud.layers.shape[2]
    flattened = cloud.layers.reshape(1, layer_count * token_count, -1)
    wrapper = ImageSideExport(side, layer_count, token_count).to(device_object).eval()
    with torch.no_grad():
        torch_output = wrapper(flattened)
        logits = backbone.logit_scale * torch_output @ normalized_text.t()

    onnx_path = output_dir / "ceclip_image_msn.onnx"
    torch.onnx.export(
        wrapper,
        (flattened,),
        str(onnx_path),
        input_names=["cloud_features"],
        output_names=["image_embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    sample_input = flattened.detach().cpu().numpy().astype(np.float32)
    expected = torch_output.detach().cpu().numpy().astype(np.float32)
    np.save(output_dir / "sample_input.npy", sample_input)
    np.save(output_dir / "expected_image_embedding.npy", expected)
    np.save(
        output_dir / "text_embeddings.npy",
        normalized_text.detach().cpu().numpy().astype(np.float32),
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run(None, {"cloud_features": sample_input})[0]
    max_abs = float(np.max(np.abs(onnx_output - expected)))
    cosine = float(
        np.sum(onnx_output * expected)
        / (np.linalg.norm(onnx_output) * np.linalg.norm(expected))
    )
    metadata = {
        "checkpoint": str(checkpoint_path),
        "onnx": str(onnx_path),
        "input_shape": list(sample_input.shape),
        "output_shape": list(expected.shape),
        "sample_path": image_path,
        "sample_label": int(label),
        "sample_classname": dataset.classnames[label],
        "torch_prediction": int(logits.argmax(dim=-1).item()),
        "torch_prediction_classname": dataset.classnames[
            int(logits.argmax(dim=-1).item())
        ],
        "pytorch_onnx_max_abs_error": max_abs,
        "pytorch_onnx_cosine": cosine,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return metadata

