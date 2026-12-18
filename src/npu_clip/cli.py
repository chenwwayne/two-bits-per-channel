from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from .config import load_config
from .engine import train_one_seed
from .msn import CECLIPSideNetwork
from .prepare import prepare_eurosat


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CE-CLIP reproduction utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-eurosat")
    prepare.add_argument("--root", default="data/eurosat")

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--config", default="configs/ceclip_vitb16.yaml")

    train = subparsers.add_parser("train")
    train.add_argument("--config", default="configs/ceclip_vitb16.yaml")
    train.add_argument("--seed", type=int, action="append")
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--data-name", help="override the configured dataset name")
    train.add_argument("--data-root", help="override data.root")
    train.add_argument("--split", help="override data.split")
    train.add_argument("--output-dir", help="override output_dir")

    cloud_extract = subparsers.add_parser("cloud-extract")
    cloud_extract.add_argument("--config", default="configs/ceclip_vitb16.yaml")
    cloud_extract.add_argument("--seed", type=int, default=1)
    cloud_extract.add_argument("--device", default="cuda:0")
    cloud_extract.add_argument("--data-name", help="override data.name")
    cloud_extract.add_argument("--data-root", help="override data.root")
    cloud_extract.add_argument("--split", help="override data.split")
    cloud_extract.add_argument("--precision", choices=["fp32", "int8", "int4"], default="fp32",
                               help="feature quantization mode (default: fp32)")
    cloud_extract.add_argument("--output-dir", required=True,
                               help="directory for feature files")

    edge_train_cmd = subparsers.add_parser("edge-train")
    edge_train_cmd.add_argument("--config", default="configs/ceclip_vitb16.yaml")
    edge_train_cmd.add_argument("--feature-dir", required=True,
                                help="directory with cloud-extracted features")
    edge_train_cmd.add_argument("--seed", type=int, default=1)
    edge_train_cmd.add_argument("--output-dir", required=True,
                                help="directory for checkpoint and metrics")
    return parser


def _inspect(config: dict) -> None:
    model_config = config["model"]
    layer_count = (
        int(model_config["side_end_layer"])
        - int(model_config["side_start_layer"])
        + 1
    )
    side = CECLIPSideNetwork(
        layer_count=layer_count,
        visual_width=int(model_config["visual_width"]),
        text_width=int(model_config["text_width"]),
        embedding_dim=int(model_config["embedding_dim"]),
        shared_dim=int(model_config["shared_dim"]),
        rank=int(model_config["rank"]),
        residual_alpha=float(model_config["residual_alpha"]),
    )
    patch_count = (224 // 16) ** 2
    retained_patches = int(torch.ceil(torch.tensor(
        float(model_config["keep_ratio"]) * patch_count
    )).item())
    retained_tokens = retained_patches + 1
    full_mib = layer_count * (patch_count + 1) * int(model_config["visual_width"]) * 4 / 2**20
    str_mib = layer_count * retained_tokens * int(model_config["visual_width"]) * 4 / 2**20
    print(json.dumps({
        "trainable_parameters": side.trainable_parameter_count(),
        "trainable_parameters_millions": side.trainable_parameter_count() / 1e6,
        "side_layers": layer_count,
        "retained_patch_tokens": retained_patches,
        "retained_tokens_including_cls": retained_tokens,
        "full_visual_transfer_mib_per_image": full_mib,
        "str_visual_transfer_mib_per_image": str_mib,
    }, indent=2))


def main() -> None:
    args = _parser().parse_args()
    if args.command == "prepare-eurosat":
        image_dir, split_file = prepare_eurosat(args.root)
        print(f"images: {image_dir}")
        print(f"split:  {split_file}")
        return

    if args.command == "edge-train":
        from .edge_train import edge_train
        config = load_config(args.config)
        result = edge_train(config, args.feature_dir, args.output_dir, args.seed)
        print(json.dumps({
            "seed": result["seed"],
            "baseline": result["baseline"]["accuracy"],
            "ceclip": result["ceclip"]["accuracy"],
            "elapsed": result["elapsed_seconds"],
        }, indent=2))
        return

    config = load_config(args.config)
    if args.command == "inspect":
        _inspect(config)
        return

    # Apply data overrides for train and cloud-extract
    config = copy.deepcopy(config)
    if hasattr(args, "data_name") and args.data_name:
        config["data"]["name"] = args.data_name
    if hasattr(args, "data_root") and args.data_root:
        config["data"]["root"] = args.data_root
    if hasattr(args, "split") and args.split:
        config["data"]["split"] = args.split
    if hasattr(args, "output_dir") and args.output_dir:
        config["output_dir"] = args.output_dir

    if args.command == "cloud-extract":
        from .cloud_extract import extract_cloud_features
        device = args.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        extract_cloud_features(config, args.seed, args.output_dir, device,
                               precision=args.precision)
        return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    seeds = args.seed or [int(seed) for seed in config["train"]["seeds"]]
    results = [train_one_seed(config, seed, device) for seed in seeds]
    # Aggregate every completed seed in this output directory. This prevents
    # a later ``--seed 2 --seed 3`` invocation from silently overwriting a
    # previously completed seed-1 summary.
    output = Path(config["output_dir"])
    all_results = []
    for metrics_path in sorted(output.glob("seed_*/metrics.json")):
        try:
            with metrics_path.open("r", encoding="utf-8") as handle:
                all_results.append(json.load(handle))
        except (OSError, json.JSONDecodeError):
            continue
    if not all_results:
        all_results = results
    summary = {
        "seeds": [item["seed"] for item in all_results],
        "baseline_mean": sum(item["baseline"]["accuracy"] for item in all_results) / len(all_results),
        "ceclip_mean": sum(item["ceclip"]["accuracy"] for item in all_results) / len(all_results),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
