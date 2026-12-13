# Conditional DDPM for iCLEVR Multi-Label Image Generation

## Overview
A conditional denoising diffusion probabilistic model (DDPM) that generates 64×64 iCLEVR images conditioned on multi-hot object labels, implemented in PyTorch.

## Method
- Diffusion schedule: linear beta schedule over 1000 timesteps, with a UNet-style denoising network conditioned on label embeddings (`lab6_model.py`).
- Dataset: iCLEVR images with multi-hot labels over 24 object categories, loaded and normalised to [-1, 1] (`lab6_dataset.py`).
- Training: noise-prediction loss with AdamW, mixed precision, gradient clipping, EMA weights, and periodic checkpointing; sample grids are saved during training (`lab6_train.py`).
- Sampling: conditional generation from label sets, including test and new-test label combinations, with image grids saved to `images/` (`lab6_sample.py`).
- Evaluation: a pretrained ResNet18 classifier (`evaluator.py`) scores generated images against their conditioning labels.

## Repository structure
- `lab6_dataset.py` — iCLEVR dataset and label encoding
- `lab6_model.py` — conditional UNet / DDPM model
- `lab6_train.py` — training loop
- `lab6_sample.py` — conditional sampling and evaluation grids
- `evaluator.py` — ResNet18-based label-accuracy evaluator
- `images/` — sample outputs (`images/test/`, `images/new_test/`)

## How to run
```bash
python lab6_train.py
python lab6_sample.py
```
Note: the scripts import dataset/model modules and expect the iCLEVR data and a trained checkpoint locally; adjust module names and paths to your environment before running. Sample outputs are in `images/`.

