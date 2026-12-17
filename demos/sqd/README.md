# Sample-Based Quantum Diagonalization (SQD)

This application implements a single-pass sample-based quantum diagonalization
(SQD) baseline for H₂ on the MQSC Orchestrator with QDMI, compiler-backed MQT
Core PennyLane execution, Slater-Condon subspace projection, and MPI batch
diagonalization.

The core workflow follows Robledo-Moreno et al., *Chemistry Beyond the Scale of
Exact Diagonalization on a Quantum-Centric Supercomputer*
([arXiv:2405.05068](https://arxiv.org/abs/2405.05068), 2024): sample
computational-basis bitstrings from a quantum trial circuit, filter to the
conserved `(n_alpha, n_beta)` electron sector, draw determinant batches weighted
by empirical counts, project the second-quantized Hamiltonian onto each sampled
subspace, and diagonalize classically in parallel. This single-pass H₂
baseline omits iterative self-consistent configuration recovery (S-CORE),
cross-iteration carryover, and separate `(alpha, beta)` spin-product closure
(using a minimal four-wire double-excitation circuit rather than LUCJ).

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
python demos/sqd/run.py --output build/sqd-local
```

## Spin-orbital ordering and scope

The default geometry is H₂ at 0.75 Å in STO-3G (`M = 2` spatial orbitals, four
wires, and four determinants in the `(1 alpha, 1 beta)` sector). Wires `0..1`
encode the spin-up orbitals `alpha_0, alpha_1` and wires `2..3` encode the
spin-down orbitals `beta_0, beta_1`. Measured bitstrings follow descending bit
order `q3 q2 q1 q0` (`beta_1 beta_0 alpha_1 alpha_0`), so `"0101"` represents
the Hartree-Fock determinant and `"1010"` represents the doubly excited
determinant.

Because classical diagonalization optimizes amplitudes inside the sampled
subspace, the default 0.60-radian trial angle is intentionally unoptimized; as
long as both `"0101"` and `"1010"` are sampled, the subspace projection recovers
the exact FCI ground-state energy. This single-pass baseline omits iterative
self-consistent configuration recovery (S-CORE) and cross-iteration determinant
carryover; out-of-sector bitstrings are discarded rather than repaired. The
`--smoke` workload checks end-to-end integration, not active-space scaling.
