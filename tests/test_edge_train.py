"""Test edge training pipeline with synthetic features.

Verifies that:
1. CachedFeatureDataset loads correctly
2. MSN builds from cached init params
3. edge_train runs a full (tiny) training loop
4. Trained weights differ from initial weights
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from npu_clip.edge_train import CachedFeatureDataset, edge_train
from npu_clip.msn import CECLIPSideNetwork


def _make_synthetic_features(
    output_dir: Path,
    *,
    num_train: int = 16,
    num_test: int = 8,
    num_classes: int = 2,
    layer_count: int = 3,
    token_count: int = 5,
    visual_width: int = 16,
    text_width: int = 8,
    embedding_dim: int = 6,
) -> dict:
    """Create minimal synthetic features for testing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # MSN init params
    msn_init = {
        "visual_projection": torch.randn(visual_width, embedding_dim),
        "text_projection": torch.randn(text_width, embedding_dim),
        "visual_norm_weight": torch.ones(visual_width),
        "visual_norm_bias": torch.zeros(visual_width),
        "text_norm_weight": torch.ones(text_width),
        "text_norm_bias": torch.zeros(text_width),
        "logit_scale": torch.tensor(100.0),
    }
    torch.save(msn_init, output_dir / "msn_init.pt")

    # Text features (one per class)
    text_data = {
        "layers": torch.randn(num_classes, layer_count, 4, text_width),
        "original_embedding": torch.randn(num_classes, embedding_dim),
        "eot_indices": torch.tensor([3] * num_classes),
    }
    torch.save(text_data, output_dir / "text_features.pt")

    # Image features
    def make_images(n: int) -> list[dict]:
        return [
            {
                "layers": torch.randn(layer_count, token_count, visual_width),
                "original_embedding": torch.randn(embedding_dim),
                "label": i % num_classes,
            }
            for i in range(n)
        ]

    torch.save(make_images(num_train), output_dir / "train_features.pt")
    torch.save(make_images(num_test), output_dir / "test_features.pt")

    meta = {
        "seed": 1,
        "dataset": "synthetic",
        "shots": 8,
        "train_examples": num_train,
        "test_examples": num_test,
        "classnames": [f"class_{i}" for i in range(num_classes)],
        "num_classes": num_classes,
        "layer_count": layer_count,
        "token_count": token_count,
        "visual_width": visual_width,
        "text_width": text_width,
        "embedding_dim": embedding_dim,
    }
    with (output_dir / "meta.json").open("w") as f:
        json.dump(meta, f)
    return meta


def test_edge_train_runs_and_produces_checkpoint() -> None:
    config = {
        "model": {
            "name": "ViT-B-16",
            "pretrained": "openai",
            "force_quick_gelu": True,
            "side_start_layer": 5,
            "side_end_layer": 7,  # 3 layers for test
            "visual_width": 16,
            "text_width": 8,
            "embedding_dim": 6,
            "shared_dim": 4,
            "rank": 2,
            "residual_alpha": 0.01,
            "keep_ratio": 0.30,
            "prompt": "a photo of a {}.",
        },
        "train": {
            "shots": 8,
            "epochs": 2,
            "batch_size": 4,
            "lr": 0.003,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "consistency_lambda": 8.0,
            "workers": 0,
            "amp": False,
            "augmentation": "none",
        },
        "data": {"name": "synthetic", "root": "", "split": ""},
        "output_dir": "",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        feature_dir = Path(tmpdir) / "features"
        output_dir = Path(tmpdir) / "output"

        _make_synthetic_features(feature_dir)

        # Capture initial weights
        result = edge_train(config, feature_dir, output_dir, seed=1)

        # Verify result structure
        assert result["seed"] == 1
        assert result["dataset"] == "synthetic"
        assert result["train_examples"] == 16
        assert "baseline" in result
        assert "ceclip" in result
        assert "elapsed_seconds" in result
        assert result["device"] == "cpu"
        assert len(result["history"]) == 2  # 2 epochs

        # Verify checkpoint was saved
        checkpoint_path = Path(output_dir) / "seed_1" / "checkpoint.pt"
        assert checkpoint_path.is_file()

        # Verify metrics.json was saved
        metrics_path = Path(output_dir) / "seed_1" / "metrics.json"
        assert metrics_path.is_file()

        # Verify weights actually changed during training
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        trained_weights = checkpoint["model"]

        # Rebuild fresh MSN with same init
        msn_init = torch.load(feature_dir / "msn_init.pt", map_location="cpu", weights_only=True)
        fresh = CECLIPSideNetwork(
            layer_count=3,
            visual_width=16,
            text_width=8,
            embedding_dim=6,
            shared_dim=4,
            rank=2,
            residual_alpha=0.01,
            visual_projection=msn_init["visual_projection"],
            text_projection=msn_init["text_projection"],
            visual_norm=(msn_init["visual_norm_weight"], msn_init["visual_norm_bias"]),
            text_norm=(msn_init["text_norm_weight"], msn_init["text_norm_bias"]),
        )

        # At least one parameter should differ
        any_diff = False
        for name, param in fresh.named_parameters():
            trained_param = trained_weights[name]
            if not torch.allclose(param, trained_param, atol=1e-6):
                any_diff = True
                break
        assert any_diff, "trained weights should differ from initial weights"


def test_cached_feature_dataset() -> None:
    features = [
        {
            "layers": torch.randn(3, 5, 16),
            "original_embedding": torch.randn(6),
            "label": i,
        }
        for i in range(4)
    ]
    ds = CachedFeatureDataset(features)
    assert len(ds) == 4
    layers, embedding, label = ds[0]
    assert layers.shape == (3, 5, 16)
    assert embedding.shape == (6,)
    assert label == 0


def test_int8_quantization_roundtrip() -> None:
    """Verify INT8 quantization → dequantization preserves values within tolerance."""
    from npu_clip.cloud_extract import _quantize_tensor_per_channel

    original = torch.randn(3, 5, 16) * 10  # 3 layers, moderate magnitude
    quantized, scales = _quantize_tensor_per_channel(original)

    assert quantized.dtype == torch.int8
    assert scales.shape == (3, 16)  # per-channel: [L, D]
    assert scales.dtype == torch.float32

    # Dequantize and check error
    dequantized = quantized.float() * scales.unsqueeze(-2)
    max_error = (dequantized - original).abs().max().item()
    assert max_error < 0.5, f"max quantization error {max_error:.4f} too large"


def test_int4_quantization_roundtrip() -> None:
    """INT4 has larger quantization error than INT8 but still bounded."""
    from npu_clip.cloud_extract import _quantize_tensor_per_channel

    original = torch.randn(3, 5, 16) * 10

    # INT4 quantization
    q4, s4 = _quantize_tensor_per_channel(original, bits=4)
    assert q4.dtype == torch.int8
    assert q4.min() >= -8 and q4.max() <= 7

    dq4 = q4.float() * s4.unsqueeze(-2)
    error4 = (dq4 - original).abs().max().item()

    # INT8 quantization for comparison
    q8, s8 = _quantize_tensor_per_channel(original, bits=8)
    dq8 = q8.float() * s8.unsqueeze(-2)
    error8 = (dq8 - original).abs().max().item()

    assert error4 > error8, f"INT4 error ({error4:.4f}) should > INT8 error ({error8:.4f})"
    assert error4 < 2.0, f"INT4 max error {error4:.4f} too large"


def test_int4_edge_training() -> None:
    """edge_train should work end-to-end with INT4 quantized features."""
    from npu_clip.cloud_extract import _quantize_features

    config = {
        "model": {
            "name": "ViT-B-16", "pretrained": "openai", "force_quick_gelu": True,
            "side_start_layer": 5, "side_end_layer": 7,
            "visual_width": 16, "text_width": 8, "embedding_dim": 6,
            "shared_dim": 4, "rank": 2, "residual_alpha": 0.01,
            "keep_ratio": 0.30, "prompt": "a photo of a {}.",
        },
        "train": {
            "shots": 8, "epochs": 2, "batch_size": 4,
            "lr": 0.003, "momentum": 0.9, "weight_decay": 0.0005,
            "consistency_lambda": 8.0, "workers": 0, "amp": False,
            "augmentation": "none",
        },
        "data": {"name": "synthetic", "root": "", "split": ""},
        "output_dir": "",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        feature_dir = Path(tmpdir) / "features"
        output_dir = Path(tmpdir) / "output"
        feature_dir.mkdir(parents=True, exist_ok=True)

        vw, tw, ed, lc, tc = 16, 8, 6, 3, 5

        msn_init = {
            "visual_projection": torch.randn(vw, ed),
            "text_projection": torch.randn(tw, ed),
            "visual_norm_weight": torch.ones(vw),
            "visual_norm_bias": torch.zeros(vw),
            "text_norm_weight": torch.ones(tw),
            "text_norm_bias": torch.zeros(tw),
            "logit_scale": torch.tensor(100.0),
        }
        torch.save(msn_init, feature_dir / "msn_init.pt")

        # INT4 text features
        text_layers = torch.randn(2, lc, 4, tw)
        qt, st = _quantize_features(text_layers, "int4")
        torch.save({"layers": qt, "layers_scales": st,
                     "original_embedding": torch.randn(2, ed),
                     "eot_indices": torch.tensor([3, 3]), "precision": "int4"},
                    feature_dir / "text_features.pt")

        # INT4 image features
        def make_int4_images(n):
            feats = []
            for i in range(n):
                layers = torch.randn(lc, tc, vw)
                q, s = _quantize_features(layers, "int4")
                feats.append({"layers": q, "layers_scales": s,
                              "original_embedding": torch.randn(ed),
                              "label": i % 2, "precision": "int4"})
            return feats

        torch.save(make_int4_images(16), feature_dir / "train_features.pt")
        torch.save(make_int4_images(8), feature_dir / "test_features.pt")

        meta = {"seed": 1, "dataset": "synthetic", "shots": 8,
                "train_examples": 16, "test_examples": 8,
                "classnames": ["c0", "c1"], "num_classes": 2,
                "layer_count": lc, "token_count": tc,
                "visual_width": vw, "text_width": tw,
                "embedding_dim": ed, "precision": "int4"}
        with (feature_dir / "meta.json").open("w") as f:
            json.dump(meta, f)

        result = edge_train(config, feature_dir, output_dir, seed=1)
        assert result["seed"] == 1
        assert len(result["history"]) == 2
        assert (Path(output_dir) / "seed_1" / "checkpoint.pt").is_file()


def test_int8_features_dequantize_in_dataset() -> None:
    """CachedFeatureDataset should dequantize INT8 features to FP32 on access."""
    from npu_clip.cloud_extract import _quantize_features

    original = torch.randn(3, 5, 16)
    quantized, scales = _quantize_features(original, "int8")

    features = [
        {
            "layers": quantized.clone(),
            "layers_scales": scales.clone(),
            "original_embedding": torch.randn(6),
            "label": 0,
            "precision": "int8",
        }
    ]
    ds = CachedFeatureDataset(features)
    assert ds.is_quantized is True

    layers, embedding, label = ds[0]
    assert layers.dtype == torch.float32, "INT8 features should be dequantized to FP32"
    assert layers.shape == (3, 5, 16)

    # Verify dequantized values are close to original
    max_error = (layers - original).abs().max().item()
    assert max_error < 0.5, f"dequantization error {max_error:.4f} too large"


def test_edge_train_with_int8_features() -> None:
    """edge_train should work end-to-end with INT8 quantized features."""
    from npu_clip.cloud_extract import _quantize_features

    config = {
        "model": {
            "name": "ViT-B-16",
            "pretrained": "openai",
            "force_quick_gelu": True,
            "side_start_layer": 5,
            "side_end_layer": 7,
            "visual_width": 16,
            "text_width": 8,
            "embedding_dim": 6,
            "shared_dim": 4,
            "rank": 2,
            "residual_alpha": 0.01,
            "keep_ratio": 0.30,
            "prompt": "a photo of a {}.",
        },
        "train": {
            "shots": 8,
            "epochs": 2,
            "batch_size": 4,
            "lr": 0.003,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "consistency_lambda": 8.0,
            "workers": 0,
            "amp": False,
            "augmentation": "none",
        },
        "data": {"name": "synthetic", "root": "", "split": ""},
        "output_dir": "",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        feature_dir = Path(tmpdir) / "features"
        output_dir = Path(tmpdir) / "output"

        # Create INT8 features
        feature_dir.mkdir(parents=True, exist_ok=True)
        visual_width, text_width, embedding_dim = 16, 8, 6
        layer_count, token_count = 3, 5

        msn_init = {
            "visual_projection": torch.randn(visual_width, embedding_dim),
            "text_projection": torch.randn(text_width, embedding_dim),
            "visual_norm_weight": torch.ones(visual_width),
            "visual_norm_bias": torch.zeros(visual_width),
            "text_norm_weight": torch.ones(text_width),
            "text_norm_bias": torch.zeros(text_width),
            "logit_scale": torch.tensor(100.0),
        }
        torch.save(msn_init, feature_dir / "msn_init.pt")

        # INT8 text features
        text_layers_fp32 = torch.randn(2, layer_count, 4, text_width)
        q_text, text_scales = _quantize_features(text_layers_fp32, "int8")
        torch.save({
            "layers": q_text,
            "layers_scales": text_scales,
            "original_embedding": torch.randn(2, embedding_dim),
            "eot_indices": torch.tensor([3, 3]),
            "precision": "int8",
        }, feature_dir / "text_features.pt")

        # INT8 image features
        def make_int8_images(n: int) -> list[dict]:
            features = []
            for i in range(n):
                layers = torch.randn(layer_count, token_count, visual_width)
                q, s = _quantize_features(layers, "int8")
                features.append({
                    "layers": q,
                    "layers_scales": s,
                    "original_embedding": torch.randn(embedding_dim),
                    "label": i % 2,
                    "precision": "int8",
                })
            return features

        torch.save(make_int8_images(16), feature_dir / "train_features.pt")
        torch.save(make_int8_images(8), feature_dir / "test_features.pt")

        meta = {
            "seed": 1, "dataset": "synthetic", "shots": 8,
            "train_examples": 16, "test_examples": 8,
            "classnames": ["class_0", "class_1"], "num_classes": 2,
            "layer_count": layer_count, "token_count": token_count,
            "visual_width": visual_width, "text_width": text_width,
            "embedding_dim": embedding_dim, "precision": "int8",
        }
        with (feature_dir / "meta.json").open("w") as f:
            json.dump(meta, f)

        # Run edge training
        result = edge_train(config, feature_dir, output_dir, seed=1)

        assert result["seed"] == 1
        assert result["dataset"] == "synthetic"
        assert "baseline" in result
        assert "ceclip" in result
        assert len(result["history"]) == 2

        # Verify checkpoint saved
        assert (Path(output_dir) / "seed_1" / "checkpoint.pt").is_file()
        assert (Path(output_dir) / "seed_1" / "metrics.json").is_file()
