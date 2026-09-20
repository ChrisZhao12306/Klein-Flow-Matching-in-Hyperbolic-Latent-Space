# Klein Flow Matching in Hyperbolic Latent Space

## Installation

Run from the repository root on Linux with CUDA. Requires Conda, `g++`, and `curl`.

```bash
conda env create -f environment.yml
conda activate Klein_FM
python scripts/build_orca.py
python scripts/prepare_data.py
```

## Training

Choose a dataset and replace `cuda:0` with your GPU.

```bash
# Planar
python scripts/train.py --dataset planar --device cuda:0

# Tree
python scripts/train.py --dataset tree --device cuda:0

# Grid
python scripts/train.py --dataset grid --device cuda:0

# Ego
python scripts/train.py --dataset ego --device cuda:0

# Ego-small
python scripts/train.py --dataset ego-small --device cuda:0

# Community
python scripts/train.py --dataset community --device cuda:0

# Community-small
python scripts/train.py --dataset community-small --device cuda:0

# IMDBBINARY
python scripts/train.py --dataset IMDBBINARY --device cuda:0

# MUTAG
python scripts/train.py --dataset MUTAG --device cuda:0
```

Heun sampling defaults to analytic parallel transport along the connecting
geodesic (`lorentz`). Training and search configurations use this default and
record the selected transport. To explicitly select Heun with Lorentz transport:

```bash
python scripts/train.py --dataset MUTAG --device cuda:0 \
  --flow_integrator heun --flow_ptransp lorentz
```

The MUTAG search launcher runs in the background and accepts the same choice:

```bash
bash scripts/MUTAG_hypsearch.sh --device cuda:0 --flow-ptransp lorentz
```

All dataset search launchers accept `--flow-ptransp` (or `--flow_ptransp`).
For historical reproduction, explicitly select `--flow_ptransp legacy` in
training or `--flow-ptransp legacy` in search. The legacy formula fails the
same-point identity and is not exact geodesic parallel transport; the
second-order accuracy statement for exact Riemannian Heun does not apply to it.

## Tests

With PyTorch, NumPy, tqdm, and pytest installed, run the CPU tests from the
repository root:

```bash
python -m pytest tests
```

The tests cover transport identities, Heun dispatch, and training/search
configuration propagation without running training or downloading datasets.
