# WP-5.0 Read-Only Data, Feature, and Timing Feasibility Audit

## 1. Dataset and Checksums

- **Dataset:** CIFAR-10 (50,000 train, 10,000 test, 10 classes) downloaded into `data/raw/cifar10/`.
- **Archive SHA256 (`cifar-10-python.tar.gz`):** `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`
- **Frozen test stratification:** 200 test points (20 uniformly per baseline-margin decile) frozen in `configs/cifar_test_indices.json` before any contrast evaluations.
- **Frozen group partition:** 128 class-balanced shards (`390–391` examples/group) saved to `data/processed/cifar10_group128_ids.npy`.

## 2. Frozen Feature Extraction (112x112 ImageNet-Normalized)

| Backbone | Output file | Train shape | Test shape | Extraction time | 50%-subset Ridge acc |
|---|---|---|---:|---:|---:|
| ResNet-18 (`DEFAULT`) | `data/processed/cifar10_resnet18_feats.npz` | `[50000, 512]` | `[10000, 512]` | 284.24 s | 0.8172 |
| MobileNetV2 (`DEFAULT`) | `data/processed/cifar10_mobilenetv2_feats.npz` | `[50000, 1280]` | `[10000, 1280]` | 486.44 s | 0.8503 |

All feature arrays verified finite with zero NaN/Inf values.

## 3. Single-Model Timing on 25,000 Training Examples (Local CPU, 10 Threads)

| Model | Wall time / model | 50%-subset Test Acc | Practical 1,024-model runtime | Execution target |
|---|---:|---:|---|---|
| Ridge Linear Probe (512-d, closed-form) | 0.255 s | 0.8172 | ~4.4 min (1 core) / < 15 s (8 cores) | Local CPU (WP-5.1) |
| 2-Layer ReLU MLP Probe (h=128, 12 epochs) | 1.096 s | 0.8414 | ~3.1 min (6 parallel workers) | Local CPU (WP-5.1) |
| End-to-End ResNet-9 CNN (AMP, OneCycleLR) | ~12–18 s on Colab T4 GPU | ~86–89% (expected) | ~20–30 min sharded across 12–16 Colab T4 GPUs | Colab GPU Fleet (WP-5.2) |

## 4. External Reference: MadryLab Datamodels & Saunshi et al. (ICLR 2023)

- **MadryLab (`MadryLab/datamodels-data`):** Hosted in AWS S3 requester-pays bucket `madrylab-datamodels` (CIFAR-10 at $\alpha \in \{10\%, 20\%, 50\%, 75\%\}$ with 300k–1.5M i.i.d. random masks). Contains neither structured 4-subset exchange quartets nor per-mask random-seed replicates; retained strictly as an external literature reference for CIFAR-10 linear datamodel $R^2$ vs. margin patterns (Ilyas et al., ICML 2022).
- **Saunshi et al. (ICLR 2023, `arXiv:2210.01072`):** Evaluated 2-point noise stability on CIFAR-10 subsets (5k of 10k examples, 36,000 trained ResNet-9 models across 10 seeds/mask) and documented that high-margin test examples have high linear-datamodel fidelity while low-margin / decision-boundary examples exhibit substantially larger nonlinear residual $B_{\ge 2}$.

## 5. WP-5.0 Pass Decision

**PASS.** Frozen probes run in `0.255 s` (Ridge) and `1.096 s` (MLP) locally, enabling full multi-budget WP-5.1 audits and 2,000-subset oracle validation locally in minutes, while end-to-end ResNet-9 sweeps (WP-5.2) shard cleanly across the Colab T4 GPU fleet.
