# PhFF-ML: Technical Code Report

**Authors:** Hanfeng Zhai (`hzhai@stanford.edu`, Department of Mechanical Engineering, Stanford University) and Zisheng Zhang (`zishengz@stanford.edu`, Department of Chemical Engineering, Stanford University).

Read the formatted PDF version directly on GitHub: **[docs/code_report.pdf](code_report.pdf)**.

## Description

This report documents the unified `PhFF-ML` codebase on the single `main` release branch for phase-field fracture inference from coarse displacement readings.
The repository combines a FEniCS finite-element fracture solver with a three-branch convolutional recurrent model (`CNN2D-ConvGRU`), controlled backbone and optimizer benchmarks, zero-shot sensitivity sweeps, table exporters, figure renderers, and automated tests.

## Quick start and tests

```bash
conda create -n phff-ml python=3.11 numpy scipy matplotlib pillow tqdm pyvista pymupdf -y
conda activate phff-ml
pip install torch

git clone https://github.com/hanfengzhai/PhFF-ML.git
cd PhFF-ML
python3 scripts/run_tests.py
```

The test runner prints green `[PASS]` and red `[FAIL]` status badges across all 14 checks (including exact `251,619`-parameter baseline verification) and exits with status code `0` only when all checks pass.
Full code architecture flowchart, core logic code blocks, and step-by-step reproduction commands for every manuscript figure (Figs. 1–7, Fig. C.1) and table (Tables 1–2, Tables A.1–C.3) are provided in [code_report.pdf](code_report.pdf).
