# ⚡ Two Bits per Channel

Public code and result assets for compact cloud-to-edge feature transmission
in on-device few-shot CLIP adaptation.

> 💡 **Core idea:** the cloud keeps the visual CLIP backbone frozen, sends a
> compact feature representation, and the device trains a small receiver
> locally. At 2 bits per feature channel, the released reference configuration
> reduces the feature payload from **4.84 MB to 102 kB per image**.

[![GitHub repository](https://img.shields.io/badge/GitHub-two--bits--per--channel-181717?logo=github)](https://github.com/chenwwayne/two-bits-per-channel)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

## ✨ What is included

- ☁️ **Cloud-side extraction** — extract intermediate visual features from a
  frozen CLIP ViT-B/16 backbone.
- 📦 **Compact feature transfer** — store and transmit quantized feature
  tensors together with the metadata needed for reconstruction.
- 📱 **On-device adaptation** — train the multimodal side network from cached
  features without loading the full CLIP backbone on the receiver.
- 🧪 **Device validation utilities** — export and measure the receiver path on
  Rockchip RK3588 and Hailo-8L accelerators.
- 📊 **Curated results** — the headline numerical results are provided as
  machine-readable JSON in [`results/`](results/).

The repository is intentionally standalone: it does not include the
manuscript source, internal experiment notes, raw datasets, model weights,
checkpoints, logs, or machine-specific connection settings.

## 📈 Results at a glance

The main comparison uses six few-shot classification datasets, complete public
test splits, and three random seeds per configuration.

| Configuration | Feature payload | Compression | Mean accuracy change |
|---|---:|---:|---:|
| Full-token FP32 reference | 4.84 MB/image | 1× | 0.00 pp |
| CE-CLIP INT8 reference | 372 kB/image | 13× | +0.01 pp |
| Per-channel, 3-bit | 147 kB/image | 32× | −0.17 pp |
| Per-channel, 2-bit | 102 kB/image | 46× | −0.79 pp |
| Per-channel, 2-bit + final-layer protection | 136 kB/image | 35× | +0.01 pp |

> 🔎 **Important:** “2-bit per channel” means four quantization codes for each
> feature value. It is not 2-bit RGB image compression. Payload values include
> the transmitted representation and its required metadata; `kB` means 1024
> bytes.

The complete numerical record is [`results/main_results.json`](results/main_results.json).

## 🖼️ Visual guide

### 1. The complete workflow

![Cloud-to-edge feature transmission overview](paper_figures/cloud_to_edge_overview.png)

The cloud extracts features once per image; the feature link carries the
compact representation; the device reconstructs the features and performs
local adaptation and prediction.

### 2. Communication–accuracy trade-off

![Communication accuracy trade-off](paper_figures/compression_accuracy.png)

The protected 2-bit operating point stays at the FP32 reference accuracy while
using a much smaller per-image feature payload.

### 3. Dataset-level few-shot adaptation

![Dataset-level few-shot adaptation](paper_figures/dataset_accuracy.png)

The adapted receiver improves over zero-shot CLIP on all six benchmark
datasets. The adapted bars show the FP32 reference receiver; the compression
table above reports how the quantized operating points compare with that
reference.

<details>
<summary>🔍 Patch-level reconstruction diagnostic</summary>

![Patch-level reconstruction diagnostic](paper_figures/fig_baseline_overlay.png)

This diagnostic compares reconstructed final-block patch directions on one
Oxford-IIIT Pets image. Green indicates closer agreement with the FP32 feature
direction; red indicates larger directional distortion.

</details>

## 🗂️ Repository layout

```text
src/                Python modules for extraction, adaptation, and export
configs/            Public reproducible configuration
scripts/            Dataset preparation and hardware-validation utilities
tests/              Unit tests for data handling and receiver computation
results/            Curated numerical results and hardware measurements
paper_figures/      Selected documentation figures
```

## 🚀 Installation

Python 3.10 or newer is required. A CUDA-capable GPU is needed for cloud-side
feature extraction; receiver training can run on CPU.

```bash
git clone https://github.com/chenwwayne/two-bits-per-channel.git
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

The public runtime exposes cloud extraction, receiver training, and device
export. The exhaustive internal experiment-grid drivers are not part of this
release; their final public outputs are provided in `results/`.

## 🏃 Quick start

Inspect the configured model and transfer shape:

```bash
two-bits inspect --config configs/default.yaml
```

Prepare a public benchmark dataset:

```bash
python scripts/prepare_datasets.py --dataset eurosat
```

Run receiver adaptation on a configured dataset:

```bash
two-bits train \
  --config configs/default.yaml \
  --data-name eurosat \
  --data-root data/eurosat \
  --split data/eurosat/split_zhou_EuroSAT.json \
  --output-dir outputs/eurosat
```

Extract features on a GPU machine and train the receiver from cached features:

```bash
two-bits cloud-extract \
  --config configs/default.yaml \
  --seed 1 \
  --device cuda:0 \
  --output-dir features/eurosat_seed1

two-bits edge-train \
  --config configs/default.yaml \
  --feature-dir features/eurosat_seed1 \
  --seed 1 \
  --output-dir outputs/eurosat_edge
```

## 🛠️ Hardware validation

The public scripts include export and measurement utilities for the two
accelerator paths used in the study. Compiled model artifacts and device
drivers are not distributed.

| Path | Test set | Mean latency | Accuracy |
|---|---:|---:|---:|
| Rockchip RK3588 NPU, INT8 weights | EuroSAT, 8,100 images | 6.683 ms | 86.54% |
| Hailo-8L NPU, INT8 weights | EuroSAT, 8,100 images | 3.305 ms | 85.81% |

The raw measurement summaries are available in [`results/`](results/).

## 🧪 Tests

```bash
pytest -q
```

## 📚 Citation

If you use this code or the released results, cite the paper listed in
[`CITATION.cff`](CITATION.cff).

## 📦 Scope and license

This is research code. Dataset licenses and pretrained-model licenses remain
separate from this repository. No software license is asserted yet; reuse
rights will be specified before the public GitHub release.
