#!/usr/bin/env bash
set -euo pipefail

# Clean-room verification script for Additive_Attribution_Limits
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Run all 71 unit, spectral, DGP, multi-estimator, and theory-falsifier tests ==="
.venv/bin/pytest -q tests/

echo "=== 2. Verify preregistration hashes and exact cubic/minimax limit checks ==="
sha256sum -c reports/prereg.sha256
.venv/bin/python -m scripts.check_limit | tail -n 5

echo "=== 3. Verify Phase-4 simulation audit and regenerate simulation figures ==="
.venv/bin/python -m scripts.audit_results | tail -n 5
.venv/bin/python -m scripts.make_sim_figures

echo "=== 4. Verify Phase-5 CIFAR-10 merge (16/16 ResNet-9 shards) and regenerate applied figures ==="
.venv/bin/python -m scripts.wp52_merge_resnet9
.venv/bin/python -m scripts.make_app_figures

echo "=== 5. Compile LaTeX manuscript (pdflatex + bibtex) ==="
cd paper
pdflatex -interaction=nonstopmode main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
ls -lh main.pdf

echo "=== CLEAN-ROOM VERIFICATION PASSED ==="
