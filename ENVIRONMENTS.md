# Environments

LOPIT runs on three targets. Each has its own environment file.

| Target | File | Tool |
|---|---|---|
| WSL or Linux with an NVIDIA GPU (RAPIDS) | `environment.yml` | conda |
| Linux or WSL without a GPU | `environment.cpu.yml` | conda |
| Plain CPU Python (Windows, macOS, Linux) | `requirements-cpu.txt` | pip |

## GPU: `environment.yml`

Defines the `rapids-26.10` environment: RAPIDS 26.10 (cuDF, cuML, RMM, CuPy) for CUDA 13 on Python 3.14, plus the CPU libraries the program imports. Every conda package is pinned to its version; the Arrow libraries are pinned to their CUDA builds and PyTorch to its CPU build. GPUtil comes from pip. The file is for linux-64 (native Linux or WSL) and needs an NVIDIA driver for CUDA 13; it works with driver 592.82, which reports CUDA 13.1.

```bash
conda env create -f environment.yml
conda activate rapids-26.10
```

Activate the environment before running the program. CuPy finds the CUDA headers through `CONDA_PREFIX`, which activation sets; calling the environment's `python` by its path leaves it unset, and CuPy kernels then fail with `Failed to find CUDA headers`. Setting `CUDA_PATH` to the environment's `targets/x86_64-linux` folder also lets CuPy find the headers, but skips the environment's other activation scripts, so activation is the supported way.

PCA, t-SNE and UMAP run on the GPU once RMM initialises. If it fails to initialise, the program prints `Failed to initialize RMM` and runs all three on the CPU.

GPUtil is optional. Without it, the GPU name and memory are not printed after RMM initialises.

## Linux or WSL without a GPU: `environment.cpu.yml`

Defines `lopit-cpu` on Python 3.14, from conda-forge apart from imbalanced-learn, which comes from pip. NumPy, pandas and scikit-learn are pinned to the minor versions of the GPU environment, and imbalanced-learn to its exact version; the other packages are unpinned.

```bash
conda env create -f environment.cpu.yml
conda activate lopit-cpu
```

## Plain CPU Python: `requirements-cpu.txt`

The same packages under their PyPI names. NumPy, pandas, scikit-learn and imbalanced-learn are bounded to the minor versions of the GPU environment; the other packages are unpinned. GPUtil is optional and not listed. Install them into a Python 3.14 virtual environment:

```bash
python -m venv .venv-cpu             # a Python 3.14 interpreter; on Windows: py -3.14 -m venv .venv-cpu
source .venv-cpu/bin/activate        # Windows: .venv-cpu\Scripts\activate
pip install -r requirements-cpu.txt
```

## CPU behaviour

Without RAPIDS or a GPU:

- PCA runs scikit-learn `TruncatedSVD` with the same component search as cuML: no centring, components added one at a time until the cumulative explained variance reaches 0.99 or the component count reaches the smaller of rows and columns, minus one.
- t-SNE runs openTSNE's Barnes-Hut solver with theta 0.5 for all three methods, for speed: exact t-SNE grows with the square of the row count, and openTSNE's FFT solver is far slower at these iteration counts. Learning rate, iteration count and seed follow the chosen method, as in the GPU call. For `exact` and `fft` the program prints a line saying so.
- UMAP runs umap-learn after scikit-learn `StandardScaler`, with the same settings and seed as cuML.

GPU and CPU embeddings are not numerically identical: the libraries use different random number streams.

## Forcing CPU t-SNE

`--device cpu` on the `clustering` command runs t-SNE on the CPU even when a GPU is present. It affects t-SNE only; PCA and UMAP still use the GPU when one is available.

```bash
python bin/lopit_analyst.py clustering -i <input> -o <out_name> -g all -t exact --device cpu
```
