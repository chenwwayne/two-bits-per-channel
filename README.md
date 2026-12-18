# Two Bits per Channel

Public code and result assets for cloud-to-edge feature transmission in
on-device few-shot CLIP adaptation.

This repository contains the implementation used for feature extraction,
receiver training, result aggregation, and device-side validation. It is
organized as a standalone research-code release and intentionally excludes
the manuscript source, internal experiment notes, raw datasets, model
weights, checkpoints, logs, and machine-specific connection settings.

## Highlights

The main comparison uses six few-shot classification datasets, complete test
splits, and three random seeds per configuration.

| Configuration | Feature payload | Compression | Mean accuracy change |
|---|---:|---:|---:|
| Full-token FP32 reference | 4.84 MB/image | 1x | 0.00 pp |
| CE-CLIP INT8 reference | 372 kB/image | 13x | +0.01 pp |
| Per-channel, 3-bit | 147 kB/image | 32x | -0.17 pp |
| Per-channel, 2-bit | 102 kB/image | 46x | -0.79 pp |
| Per-channel, 2-bit + final-layer protection | 136 kB/image | 35x | +0.01 pp |

Payload values include the transmitted feature representation and its required
metadata. Here `kB` means 1024 bytes. The full numerical comparison is in
[`results/main_results.json`](results/main_results.json).

### Dataset-level reference results

| Dataset | Zero-shot CLIP | Adapted receiver |
|---|---:|---:|
| Caltech101 | 93.31% | 95.90% |
| DTD | 44.39% | 71.93% |
| EuroSAT | 42.21% | 85.96% |
| FGVC-Aircraft | 23.88% | 44.57% |
| Oxford-Flowers | 67.40% | 96.95% |
| Oxford-IIIT Pets | 88.25% | 89.69% |

## Visual overview

![Cloud-to-edge feature transmission](paper_figures/fig1_teaser.png)

Additional public figures:

- [Matched-byte frontier](paper_figures/fig4_pareto.png)
- [Mechanism and ablations](paper_figures/fig5_mechanism.png)
- [Cross-backbone comparison](paper_figures/fig6_dinov2.png)
- [Patch-level reconstruction](paper_figures/fig_baseline_overlay.png)

## Repository layout

```text
src/npu_clip/       Python package for extraction, training, and export
configs/            Reproducible public configuration
scripts/            Dataset preparation and hardware validation utilities
tests/              Unit tests for data handling and receiver computation
results/            Curated numerical results and hardware measurements
paper_figures/      Selected figures for documentation
```

## Installation

Python 3.10 or newer is required. A CUDA-capable GPU is needed for cloud-side
feature extraction; receiver training itself can run on CPU.

```bash
git clone <your-github-url>/two-bits-per-channel.git
cd two-bits-per-channel

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

The OpenAI CLIP ViT-B/16 checkpoint is not included. Place an authorized
checkpoint at `weights/ViT-B-16.pt`, or update `configs/default.yaml` to point
to an equivalent local checkpoint. Dataset files are also kept outside the
repository.

The public runtime exposes the cloud extraction, receiver training, and
device-export paths. The exhaustive internal experiment-grid drivers are not
part of this release; their final numerical outputs are provided as the
curated result files below.

## Quick start

Inspect the configured model and transfer shape:

```bash
npu-clip inspect --config configs/default.yaml
```

Prepare a public benchmark dataset:

```bash
python scripts/prepare_datasets.py --dataset eurosat
```

Run receiver adaptation on a configured dataset:

```bash
npu-clip train \
  --config configs/default.yaml \
  --data-name eurosat \
  --data-root data/eurosat \
  --split data/eurosat/split_zhou_EuroSAT.json \
  --output-dir outputs/eurosat
```

Extract features on a GPU machine and train the receiver from cached features:

```bash
npu-clip cloud-extract \
  --config configs/default.yaml \
  --seed 1 \
  --device cuda:0 \
  --output-dir features/eurosat_seed1

npu-clip edge-train \
  --config configs/default.yaml \
  --feature-dir features/eurosat_seed1 \
  --seed 1 \
  --output-dir outputs/eurosat_edge
```

## Hardware validation

The public scripts include export and measurement utilities for the two
accelerator paths used in the study. The compiled model artifacts and device
drivers are not distributed.

| Path | Test set | Mean latency | Accuracy |
|---|---:|---:|---:|
| Rockchip RK3588 NPU, INT8 weights | EuroSAT, 8,100 images | 6.683 ms | 86.54% |
| Hailo-8L NPU, INT8 weights | EuroSAT, 8,100 images | 3.305 ms | 85.81% |

The corresponding raw measurement summaries are available in
[`results/`](results/).

## Tests

```bash
pytest -q
```

## Citation

If you use this code or the released results, cite the paper listed in
[`CITATION.cff`](CITATION.cff).

## Scope and license

This is research code. Dataset licenses and pretrained-model licenses remain
separate from this repository. No software license is asserted yet; reuse
rights will be specified before the public GitHub release.
