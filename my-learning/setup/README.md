# Quantum-HPC Environment (`quantum-hpc`)

Reproducible, cross-platform Python 3.14 environment specification for local macOS experimentation and future remote Linux/HPC migration. Kept under `my-learning/setup/` so upstream MQSC Orchestrator files (`pyproject.toml`, `uv.lock`, `.python-version`) remain untouched.

## Two environments, 1:1 Python 3.14 parity

| Environment | Python | Purpose | Managed by |
| --- | --- | --- | --- |
| `.venv-quantum-hpc` | `3.14.10` | Unified experimentation, notebooks (`Orchestrator_Lab.ipynb`), and upstream contribution testing (`mqt-core`, `qc-afqmc`, `qiskit`, `pennylane`, `cudaq`, `pyscf`, `numba`, `openfermion`, `mpi4py`, `pytest`, `ruff`, `ipykernel`) | `my-learning/setup/setup.sh` + `requirements.lock.txt` |
| `.venv` | `3.14.10` | Strict upstream MQSC Orchestrator workspace (`uv sync --locked --package qc-afqmc`) | Repo `pyproject.toml` + `uv.lock` |

Both environments run **Python 3.14.10** and pin the exact same upstream scientific stack from `uv.lock` (`mqt-core==4.2.1`, `pennylane==0.45.1`, `qiskit==2.6.2`, `pyscf==2.15.1`, `numba==0.68.1`, `openfermion==1.8.1`, `mpi4py==4.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`).

## Reproduce locally or on a remote Linux/HPC machine

1. Clone your fork (`my-learning` branch) and initialize the submodule:
   ```sh
   git submodule update --init --recursive
   ```
2. Install `uv` if not already present:
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. Build `.venv-quantum-hpc` from the universal lockfile:
   ```sh
   sh my-learning/setup/setup.sh
   ```
   - On **Linux x86_64/aarch64** (remote VM / HPC login node): installs prebuilt `manylinux` wheels for `pyscf`, `mqt-core`, and the full Linux `cudaq` GPU stack (platform markers in `requirements.lock.txt` handle macOS vs Linux automatically).
   - On **macOS ARM64**: automatically sets `CMAKE_CONFIGURE_ARGS="-DENABLE_XCFUN=OFF -DBUILD_XCFUN=OFF"` to work around the missing `libxcfun.patch` in PySCF 2.15.1's sdist while keeping `libcint` and `libxc`.
4. Verify every SDK and Orchestrator workflow end to end:
   ```sh
   .venv-quantum-hpc/bin/python my-learning/setup/verify.py
   ```

## Optional MPI note

`mpi4py==4.1.2` is installed in both environments.
- On a remote HPC cluster, load the site MPI module (for example `module load openmpi`) before launching `mpirun` / `srun`.
- Locally on macOS, `demos/qc-afqmc/run.py` defaults to Python multiprocessing (`--workers N`). Install Open MPI via `brew install open-mpi` only if you want to exercise `--mpi` natively outside Docker/Slurm.

## Updating dependencies

Edit `my-learning/setup/requirements.in`, recompile the universal lockfile, and re-sync:

```sh
uv pip compile --universal --python-version 3.14 \
    my-learning/setup/requirements.in \
    -o my-learning/setup/requirements.lock.txt
sh my-learning/setup/setup.sh
.venv-quantum-hpc/bin/python my-learning/setup/verify.py
```
