# KG-CDE

Official PyTorch implementation of **KG-CDE** (Knowledge-Guided Causal Disentanglement and Expansion) for single-source cross-scene hyperspectral image (HSI) classification.

## Overview

Single-source cross-scene HSI classification trains a model solely on one labeled source scene and evaluates it on an unseen target scene acquired under different illumination, atmospheric, or sensor conditions. KG-CDE aims to improve cross-scene generalization without accessing target-domain data during training, using target imagery and labels exclusively for final evaluation in `evaluate_target.py`.

## Framework

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>

<p align="center">
  <em>Overall architecture of KG-CDE.</em>
</p>

## Method

KG-CDE builds a domain-invariant remote sensing knowledge graph from land-cover concepts and spectral-spatial mechanisms, encoded with a frozen CLIP text encoder (`ViT-B/32`). On top of a 3D spectral-spatial backbone, the model grounds visual appearance and scale-invariant relational cues in the knowledge graph to refine intermediate representations and combine a fixed prototype classifier with a knowledge-aligned semantic head. During training only, knowledge-guided counterfactual feature expansion perturbs domain-sensitive features to strengthen invariance, while inference adds no auxiliary perturbation overhead.

## Requirements

Python 3.10+ with PyTorch >= 2.1 is recommended. Install PyTorch and Torchvision matching your compute environment (use the appropriate CUDA build when training on a GPU), then install the remaining dependencies:

```bash
pip install "torch>=2.1.0" "torchvision>=0.16.0"
pip install -r requirements.txt
```

`compile_rs_dikg.py` uses `openai/CLIP` (`ViT-B/32`) and downloads pretrained weights on first run unless cached locally.

## Dataset Preparation

Datasets are not distributed with this repository. Obtain the original `.mat` (v5 or v7.3/HDF5) files from their official providers and place them in a local directory such as `data/`:

```text
data/
├── Houston/   # Houston13.mat, Houston13_7gt.mat, Houston18.mat, Houston18_7gt.mat
├── Pavia/     # paviaU.mat, paviaU_7gt.mat, paviaC.mat, paviaC_7gt.mat
└── HyRANK/    # Dioni.mat, Dioni_gt_out68.mat, Loukia.mat, Loukia_gt_out68.mat
```

Labels must use `0` for unlabeled background and contiguous integers `1..C` for foreground classes.

## Training

`run_suite.py` runs the default paper configuration for each dataset—compiling the knowledge graph, training the default five random seeds on the source scene, and evaluating the final EMA checkpoints on the target scene without validation early stopping or target-based model selection:

```bash
# Houston (2013 -> 2018)
python run_suite.py --dataset houston \
  --source-image data/Houston/Houston13.mat \
  --source-label data/Houston/Houston13_7gt.mat \
  --target-image data/Houston/Houston18.mat \
  --target-label data/Houston/Houston18_7gt.mat

# Pavia (University -> Centre)
python run_suite.py --dataset pavia \
  --source-image data/Pavia/paviaU.mat \
  --source-label data/Pavia/paviaU_7gt.mat \
  --target-image data/Pavia/paviaC.mat \
  --target-label data/Pavia/paviaC_7gt.mat

# HyRANK (Dioni -> Loukia)
python run_suite.py --dataset hyrank \
  --source-image data/HyRANK/Dioni.mat \
  --source-label data/HyRANK/Dioni_gt_out68.mat \
  --target-image data/HyRANK/Loukia.mat \
  --target-label data/HyRANK/Loukia_gt_out68.mat
```

To run graph compilation and single-seed training separately, invoke `compile_rs_dikg.py` and `train.py` with the corresponding `--dataset`, paths, and `--seed` arguments.

## Evaluation

To evaluate saved checkpoints separately on a target scene:

```bash
python evaluate_target.py --dataset houston \
  --exp-root outputs/houston/runs \
  --kg-npz outputs/houston/rs_dikg_houston.npz \
  --target-image data/Houston/Houston18.mat \
  --target-label data/Houston/Houston18_7gt.mat \
  --out-dir outputs/houston/eval \
  --device cuda
```

Replace `--dataset`, paths, and filenames accordingly for Pavia or HyRANK. Results are written to `<dataset>_summary.md`, `<dataset>_summary.csv`, and `<dataset>_eval_full.json` under `--out-dir`.

## Citation

This manuscript is currently under review. Citation details and a BibTeX entry will be added upon formal publication.

## Contact
For questions or inquiries, please contact:
Email: vo1cee@163.com
