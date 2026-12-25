# Sample-Based Quantum Diagonalization (SQD)

This application implements a single-pass sample-based quantum diagonalization
(SQD) baseline for H₂ on the MQSC Orchestrator with QDMI, compiler-backed MQT
Core PennyLane execution, Slater-Condon subspace projection, and MPI batch
diagonalization.

The sampling and projection steps follow Robledo-Moreno et al., *Chemistry
Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer*
([arXiv:2405.05068v3](https://arxiv.org/html/2405.05068v3)).
The demo samples a four-wire double-excitation circuit, discards shots outside
the target spin-resolved electron counts and draws whole determinants without
replacement using their empirical frequencies. Each MPI rank solves one or more
independent dense eigenproblems when enough batches are available. The paper
uses a truncated LUCJ circuit, combines spin strings into a product basis and
adds a total-spin penalty (Eqs. 11 and 12). It also uses batch eigenstates to
guide repeated repairs of the original noisy samples. The demo omits those
steps. Fixing both electron counts alone does not ensure a singlet.

Run it in the shared MQSC Orchestrator environment. `run.py --stage measure`
compiles and samples the four-wire H₂ trial circuit on the allocated QDMI device
and writes `measurements.json`, releasing the quantum allocation as soon as
sampling completes. `run.py --stage diagonalize` reads `measurements.json` on
classical compute nodes without quantum access, filters measured bitstrings to
the conserved `(1 alpha, 1 beta)` electron sector, distributes determinant
batches across MPI ranks, and compares the projected subspace energy against
exact diagonalization in the full `(1 alpha, 1 beta)` sector and PySCF FCI. The
default `--stage all` executes both stages locally.

In a Slurm login shell (or inside the Docker Compose reference cluster):

```bash
mkdir -p results
measurement=$(sbatch --parsable /workspace/demos/sqd/measure.sh --smoke)
sbatch --dependency=afterok:$measurement --kill-on-invalid-dep=yes \
  /workspace/demos/sqd/diagonalize.sh "results/$measurement"
```

Outside Slurm, run the reproducible baseline directly:

```bash
uv sync --locked --package sqd
.venv/bin/python demos/sqd/run.py --output build/sqd-local
.venv/bin/python tests/slurm/check_sqd.py
```

## Spin-orbital ordering and scope

The default geometry is H₂ at 0.75 Å in STO-3G (`M = 2` spatial orbitals, four
wires, and four determinants in the `(1 alpha, 1 beta)` sector). Wires `0..1`
encode the spin-up orbitals `alpha_0, alpha_1` and wires `2..3` encode the
spin-down orbitals `beta_0, beta_1`. Measured bitstrings follow descending bit
order `q3 q2 q1 q0` (`beta_1 beta_0 alpha_1 alpha_0`), so `"0101"` represents
the Hartree-Fock determinant and `"1010"` represents the doubly excited
determinant.

The default 0.60-radian angle is intentionally unoptimized. Sampling both
determinants suffices for the exact ground energy here because the classical
solve reoptimizes the amplitudes. Both fit in every default batch, so the four
MPI ranks in the smoke run repeat the same small solve.

In `summary.json`, `best_batch_sqd_energy` is the minimum over drawn batches.
`union_sqd_energy` uses **all valid measured determinants**, even those absent
from every batch. `energy_error` compares this second solve with the full-sector
energy. Try `--batches 1 --batch-size 1` to see how a batch can miss correlation
even when the all-valid result matches FCI. These checks cover integration and
small-system correctness. They provide no evidence of scaling or quantum
advantage.
