# QForensicImageSearchAI

A Quantum–AI Framework for Content-Based Retrieval in Digital Forensics and Crime Scene Analysis

## Overview

QForensicImageSearchAI ranks gallery images by visual similarity to a query image. It combines ResNet-50 and ViT-B/16 features with attention refinement, a differentiable quantum circuit simulator, and adaptive feature fusion to produce a normalized 256-dimensional retrieval embedding.

## Features

- 16-qubit variational circuit with four layers, two data re-uploading blocks, 160 trainable circuit parameters, and 48 Z-string measurements.
- Triplet and ranking losses with degradation-aware consistency training.
- Exact inner-product search with FAISS and a NumPy fallback.
- Query-side CNN Grad-CAM heatmaps, six image corruption types, and configurable model variants.

## Installation and Quick Start

Use a Python environment compatible with the dependencies in `requirements.txt`. The pipeline supports CPU and CUDA execution. The full model requires access to pretrained backbone weights and sufficient memory for the two encoders and state-vector simulation.

```bash
pip install -r requirements.txt
python main.py smoke-test --out demo
python -m unittest discover -s tests
```

The smoke test checks the pipeline with geometric shapes and a reduced model. Use the evaluation command below to measure retrieval performance on a benchmark dataset.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `main.py` | Command-line interface for training, evaluation, robustness testing, indexing, and retrieval |
| `model.py` | Classical and quantum model components |
| `data.py` | Manifest loading, image preprocessing, and corruption transforms |
| `prepare.py` | Dataset preparation |
| `requirements.txt` | Python dependencies |
| `tests/` | Automated tests |

## Datasets and Preparation

Download the datasets from their providers and follow their access and usage terms.

- [Fictional Forensic Scene (FFS)](https://zenodo.org/records/18623173)
- [Stanford Online Products (SOP)](https://cvgl.stanford.edu/projects/lifted_struct/)
- [Google Landmarks Dataset v2 (GLDv2)](https://github.com/cvdfoundation/google-landmark)

Create the SOP manifest after replacing `/data/SOP` with the path to your dataset.

```bash
python prepare.py sop --root /data/SOP --out sop.csv
```

For FFS and GLDv2, supply a validated CSV manifest.

| Column | Description |
| --- | --- |
| `id` | Image identifier |
| `path` | Image file path |
| `label` | Retrieval relevance label |
| `split` | One of `train`, `val`, or `test` |
| `role` | One of `query`, `gallery`, or `both` |
| `scene` | FFS scene identifier |
| `evidence` | FFS inventory identifiers separated by pipes |

For GLDv2, use labels to represent relevance only when they reproduce the dataset's query-to-gallery relevance lists. Check for near-duplicate images and cross-split leakage before evaluating.

## Training and Evaluation

```bash
python main.py train --manifest sop.csv --batch 32 --out run
python main.py evaluate --manifest sop.csv --checkpoint run/model.pt --out eval
python main.py robustness --manifest sop.csv --checkpoint run/model.pt --out robust
```

The default model uses 16 qubits, four circuit layers, and 224 × 224 images. Reduce `--batch` if training exceeds available memory. Match the architecture flags used during training when loading a checkpoint. Use `--seed` to set the run seed and launch separate runs to measure variation across seeds.

## Indexing and Explainable Retrieval

```bash
python main.py index --manifest sop.csv --checkpoint run/model.pt --out index
python main.py explain --manifest sop.csv --checkpoint run/model.pt --query image.jpg --out report --top-k 5
```

The `index` command exports gallery embeddings and metadata. The `explain` command computes gallery embeddings from the manifest, ranks candidates, and saves query-side CNN Grad-CAM heatmaps.

## Model Variants and Circuit Settings

Use `--variant` with `classical`, `mlp`, `no_attention`, `fixed_fusion`, or `no_robustness`. Training uses exact gradients from the differentiable PyTorch state-vector simulator. For inference with finite-shot sampling, use `--shots 1024 --readout 0.01`.

## Output Files

| File | Contents |
| --- | --- |
| `model.pt` | Trained model checkpoint |
| `history.json` | Training loss and validation mean average precision (mAP) |
| `metrics.json` | Aggregate and per-query retrieval metrics |
| `config.json` | Run configuration |
| `robustness.json` | mAP and retention by corruption type |
| `gallery.npy` and `gallery.json` | Gallery embeddings and metadata |
| `retrieval.json` and `cam_*.png` | Ranked candidates and query heatmaps |

## Validation Status

The core pipeline has passed functional checks with the reduced model. Full public benchmark runs and integration with both pretrained backbones remain unverified. Ranked matches and heatmaps support expert review of visually similar images.
