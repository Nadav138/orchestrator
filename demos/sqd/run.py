# Copyright (c) 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.

"""Run the sample-based quantum diagonalization (SQD) H2 workflow with MQT Core and QDMI.

Follows the single-pass SQD core of Robledo-Moreno et al., "Chemistry Beyond the
Scale of Exact Diagonalization on a Quantum-Centric Supercomputer"
(arXiv:2405.05068, 2024): sample a trial circuit in the computational basis,
filter bitstrings to the conserved (n_alpha, n_beta) electron sector, subsample
determinant batches, and project/diagonalize the molecular Hamiltonian
classically (sequentially or across MPI ranks). Self-consistent configuration
recovery, spin-product closure, the spin penalty and LUCJ circuits are omitted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qc-afqmc"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pennylane as qml
from matplotlib.figure import Figure
from mqt.core.mlir import CompilationOptions
from mqt.core.plugins.pennylane import DDSIMDevice, QDMIDevice
from mqt.core.qdmi import builtin_driver
from pyscf import fci, gto, lib
from pyscf.scf import hf as pyscf_hf

from allocated_device import resolve_device
from configurations import (
    enumerate_sector_configurations,
    map_bitstrings_to_configurations,
    subsample_configuration_batches,
)
from sqd import (
    SQDResult,
    build_h2_hamiltonian,
    build_subspace_hamiltonian,
    diagonalize_subspace,
    format_sqd_report,
    local_sqd,
    mpi_sqd,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mpi4py.MPI import Comm

DEFAULT_DEVICE_ID = "mqt.ddsim.default"
DEFAULT_TRIAL_ANGLE = 0.6
WORKLOADS: dict[str, dict[str, int]] = {
    "smoke": {"shots": 32, "batches": 4, "batch_size": 2},
    "default": {"shots": 128, "batches": 4, "batch_size": 2},
    "full": {"shots": 2048, "batches": 16, "batch_size": 2},
}


def sqd_device(device_id: str, seed: int) -> QDMIDevice:
    """Open the selected device for four-wire H2 sampling with seeded compilation.

    Returns:
        Core's PennyLane device, compiling for and executing on the same QDMI device.
    """
    options = CompilationOptions(seed=seed)
    if device_id == DEFAULT_DEVICE_ID:
        os.environ.setdefault("MQT_CORE_DD_WORKER_BUDGET", os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        return DDSIMDevice(wires=4, seed=seed, compile_options=options)
    return QDMIDevice(device_id, wires=4, compile_options=options)


def apply_h2_trial_operations(trial_angle: float) -> None:
    """Queue the four-wire H2 double-excitation ansatz in blocked ``(alpha, beta)`` order.

    At ``trial_angle = 0``, prepares the Hartree-Fock determinant
    ``|q3 q2 q1 q0> = |0101>`` (``q0 = alpha_0 = 1``, ``q2 = beta_0 = 1``).
    Nonzero ``trial_angle`` mixes in the doubly excited determinant ``|1010>``:
    ``|psi(theta)> = cos(theta / 2) |0101> - sin(theta / 2) |1010>``.
    """
    qml.PauliX(0)
    qml.RY(trial_angle, wires=0)
    qml.CNOT(wires=[0, 2])
    qml.PauliX(1)
    qml.CNOT(wires=[0, 1])
    qml.PauliX(3)
    qml.CNOT(wires=[0, 3])


def sample_h2_trial(device: QDMIDevice, *, shots: int, trial_angle: float) -> dict[str, int]:
    """Compile and sample the four-wire H2 trial state on ``device``.

    Returns:
        Counts keyed by ``q3 q2 q1 q0`` bitstrings (``beta_1 beta_0 alpha_1 alpha_0``).
    """

    @qml.qnode(device)
    def circuit(theta: float) -> dict[str, int]:
        apply_h2_trial_operations(theta)
        return qml.counts(wires=[3, 2, 1, 0])

    raw_counts = qml.set_shots(circuit, shots=shots)(trial_angle)
    return {str(bits): int(count) for bits, count in sorted(raw_counts.items()) if count > 0}


def _log_qdmi_job_ids(device: QDMIDevice) -> None:
    """Record remote QDMI job handles to stderr, including when execution fails."""
    job = device.last_job
    job_ids = list(
        dict.fromkeys(a.handle.id for e in (job.entries if job else ()) for a in e.attempts if a.handle is not None)
    )
    sys.stderr.write(f"QDMI job IDs: {job_ids}\n")


def _resolved_workload(args: argparse.Namespace) -> dict[str, int]:
    """Build workload parameters from preset and optional CLI overrides.

    Returns:
        Resolved ``shots``, ``batches``, and ``batch_size`` dictionary.
    """
    preset = dict(WORKLOADS[args.workload])
    if args.shots is not None:
        preset["shots"] = args.shots
    if args.batches is not None:
        preset["batches"] = args.batches
    if args.batch_size is not None:
        preset["batch_size"] = args.batch_size
    return preset


def measure(args: argparse.Namespace) -> None:
    """Sample computational-basis bitstrings on the allocated device and save ``measurements.json``."""
    workload = _resolved_workload(args)
    device_id = resolve_device(args.device, builtin_driver.registered_device_ids(), default=DEFAULT_DEVICE_ID)
    device = sqd_device(device_id, args.seed)
    try:
        counts = sample_h2_trial(device, shots=workload["shots"], trial_angle=args.trial_angle)
    finally:
        _log_qdmi_job_ids(device)

    assert sum(counts.values()) == workload["shots"]
    args.output.mkdir(parents=True, exist_ok=True)
    measurements = {
        "molecule": {
            "bond_length_angstrom": args.bond_length,
            "basis": "sto-3g",
            "trial_angle_radians": args.trial_angle,
        },
        "workload": {"name": args.workload, **workload},
        "device": device_id,
        "seed": args.seed,
        "qdmi_jobs": device.submitted_jobs,
        "counts": counts,
    }
    (args.output / "measurements.json").write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")


def diagonalize(args: argparse.Namespace, comm: Comm | None = None) -> SQDResult | None:
    """Project and diagonalize the H2 Hamiltonian on sampled subspaces and save results.

    Returns:
        Completed ``SQDResult`` on rank zero (or locally); ``None`` on other MPI ranks.
    """
    measurements = json.loads((args.output / "measurements.json").read_text(encoding="utf-8"))
    molecule, workload = measurements["molecule"], measurements["workload"]
    lib.num_threads(1)

    bond_length = float(molecule["bond_length_angstrom"])
    basis = str(molecule["basis"])
    hamiltonian = build_h2_hamiltonian(bond_length, basis=basis)

    pyscf_hf.MUTE_CHKFILE = True
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {bond_length}", basis=basis, unit="Angstrom", verbose=0)
    hf = mol.RHF().run()
    assert hf.converged, "Hartree-Fock did not converge."
    pyscf_fci_energy, _ = fci.FCI(hf).kernel()
    assert np.isfinite(pyscf_fci_energy)
    assert pyscf_fci_energy <= hf.e_tot + 1e-8, "FCI reference exceeds the variational Hartree-Fock energy."

    mapping = map_bitstrings_to_configurations(
        measurements["counts"],
        n_orbitals=hamiltonian.n_orbitals,
        n_alpha=hamiltonian.n_alpha,
        n_beta=hamiltonian.n_beta,
    )
    batches = subsample_configuration_batches(
        mapping.kept_counts,
        n_orbitals=hamiltonian.n_orbitals,
        num_batches=int(workload["batches"]),
        batch_size=int(workload["batch_size"]),
        seed=int(measurements["seed"]),
    )

    if comm is not None:
        workers = comm.size
        batch_evaluations = mpi_sqd(comm, (batches, hamiltonian))
        if comm.rank != 0:
            return None
        assert batch_evaluations is not None
    else:
        workers = 1
        batch_evaluations = local_sqd(batches, hamiltonian)

    union_h = build_subspace_hamiltonian(mapping.configurations, hamiltonian)
    union_energy, union_vec = diagonalize_subspace(union_h)

    full_configs = enumerate_sector_configurations(
        n_orbitals=hamiltonian.n_orbitals,
        n_alpha=hamiltonian.n_alpha,
        n_beta=hamiltonian.n_beta,
    )
    exact_h = build_subspace_hamiltonian(full_configs, hamiltonian)
    exact_energy, exact_vec = diagonalize_subspace(exact_h)

    assert abs(exact_energy - float(pyscf_fci_energy)) < 1e-10
    best_batch = min(batch_evaluations, key=lambda item: item.energy)
    assert np.isfinite(best_batch.energy)
    assert np.isfinite(union_energy)
    assert union_energy >= exact_energy - 1e-10
    assert best_batch.energy >= union_energy - 1e-10
    if workload["name"] == "smoke":
        assert abs(best_batch.energy - exact_energy) < 0.05

    result = SQDResult(
        bond_length_angstrom=bond_length,
        basis=basis,
        device=str(measurements["device"]),
        seed=int(measurements["seed"]),
        shots=int(workload["shots"]),
        trial_angle=float(molecule["trial_angle_radians"]),
        mapping=mapping,
        batches=batch_evaluations,
        best_batch=best_batch,
        subspace_hamiltonian=union_h,
        subspace_energy=union_energy,
        subspace_eigenvector=union_vec,
        full_configurations=full_configs,
        exact_hamiltonian=exact_h,
        exact_energy=exact_energy,
        exact_eigenvector=exact_vec,
        hartree_fock_energy=hamiltonian.hartree_fock_energy,
    )

    batch_energies = np.array([item.energy for item in batch_evaluations], dtype=float)
    batch_dimensions = np.array([item.dimension for item in batch_evaluations], dtype=int)
    np.savez_compressed(
        args.output / "results.npz",
        batch_energies=batch_energies,
        batch_dimensions=batch_dimensions,
        subspace_hamiltonian=union_h,
        subspace_eigenvector=union_vec,
        exact_hamiltonian=exact_h,
        exact_eigenvector=exact_vec,
    )
    summary = {
        "molecule": molecule,
        "workload": workload,
        "device": measurements["device"],
        "seed": measurements["seed"],
        "qdmi_jobs": measurements["qdmi_jobs"],
        "workers": workers,
        "kept_shots": mapping.kept_shots,
        "discarded_shots": mapping.discarded_shots,
        "sampled_bitstrings": [cfg.bitstring for cfg in mapping.configurations],
        "sampled_subspace_dimension": result.subspace_dimension,
        "full_sector_dimension": result.full_sector_dimension,
        "hartree_fock_energy": result.hartree_fock_energy,
        "fci_energy": float(pyscf_fci_energy),
        "exact_sector_energy": result.exact_energy,
        "best_batch_sqd_energy": best_batch.energy,
        "union_sqd_energy": result.subspace_energy,
        "energy_error": result.energy_error,
        "versions": {name: version(name) for name in ("mqt-core", "pennylane", "pyscf")},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figure = Figure(figsize=(7, 4))
    axis = figure.subplots()
    batch_indices = np.arange(len(batch_evaluations))
    axis.plot(batch_indices, batch_energies, "o-", label="SQD batch energy")
    axis.axhline(result.subspace_energy, color="tab:green", linestyle="-.", label="SQD sampled union")
    axis.axhline(result.exact_energy, color="black", linestyle="--", label="Exact sector (FCI)")
    axis.axhline(result.hartree_fock_energy, color="gray", linestyle=":", label="Hartree-Fock")
    axis.set(xlabel="Batch index", ylabel="Energy (hartree)", title="H2 sample-based quantum diagonalization")
    axis.set_xticks(batch_indices)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output / "energies.png", dpi=160)
    return result


def run_sqd_h2(
    *,
    bond_length_angstrom: float = 0.75,
    basis: str = "sto-3g",
    shots: int = 128,
    seed: int = 7,
    trial_angle: float = DEFAULT_TRIAL_ANGLE,
    num_batches: int = 1,
    batch_size: int | None = None,
    device_id: str | None = None,
) -> SQDResult:
    """Execute an in-memory H2 SQD run through MQT Core and compare against exact FCI.

    Args:
        bond_length_angstrom: H-H bond distance in angstrom (default 0.75, matching QC-AFQMC).
        basis: Gaussian basis set (default ``"sto-3g"``).
        shots: Number of computational-basis measurement shots.
        seed: Fixed preparation, compilation, and sampling seed.
        trial_angle: Double-excitation mixing angle in radians.
        num_batches: Number of subsampled determinant batches (default 1 for single-pass).
        batch_size: Maximum determinants per batch, or ``None`` for full union.
        device_id: Explicit QDMI device ID (defaults to ``mqt.ddsim.default`` outside Slurm).

    Returns:
        ``SQDResult`` containing sampled counts, projected Hamiltonian, and exact reference.

    Raises:
        ValueError: If parameters are invalid or basis does not yield a two-orbital H2 space.
    """
    if shots < 1 or not 0 < seed < 2**31 or not math.isfinite(trial_angle):
        msg = "shots must be positive, seed must be in 1..2147483647, and trial_angle must be finite."
        raise ValueError(msg)
    hamiltonian = build_h2_hamiltonian(bond_length_angstrom, basis=basis)
    if hamiltonian.n_orbitals != 2:
        msg = f"H2 trial circuit expects 2 spatial orbitals (sto-3g), got {hamiltonian.n_orbitals}."
        raise ValueError(msg)

    selected_device = resolve_device(device_id, builtin_driver.registered_device_ids(), default=DEFAULT_DEVICE_ID)
    device = sqd_device(selected_device, seed)
    counts = sample_h2_trial(device, shots=shots, trial_angle=trial_angle)

    mapping = map_bitstrings_to_configurations(
        counts,
        n_orbitals=hamiltonian.n_orbitals,
        n_alpha=hamiltonian.n_alpha,
        n_beta=hamiltonian.n_beta,
    )
    batches = subsample_configuration_batches(
        mapping.kept_counts,
        n_orbitals=hamiltonian.n_orbitals,
        num_batches=num_batches,
        batch_size=batch_size,
        seed=seed,
    )
    batch_evaluations = local_sqd(batches, hamiltonian)
    best_batch = min(batch_evaluations, key=lambda item: item.energy)

    union_h = build_subspace_hamiltonian(mapping.configurations, hamiltonian)
    union_energy, union_vec = diagonalize_subspace(union_h)

    full_configs = enumerate_sector_configurations(
        n_orbitals=hamiltonian.n_orbitals,
        n_alpha=hamiltonian.n_alpha,
        n_beta=hamiltonian.n_beta,
    )
    exact_h = build_subspace_hamiltonian(full_configs, hamiltonian)
    exact_energy, exact_vec = diagonalize_subspace(exact_h)

    return SQDResult(
        bond_length_angstrom=bond_length_angstrom,
        basis=basis,
        device=selected_device,
        seed=seed,
        shots=shots,
        trial_angle=trial_angle,
        mapping=mapping,
        batches=batch_evaluations,
        best_batch=best_batch,
        subspace_hamiltonian=union_h,
        subspace_energy=union_energy,
        subspace_eigenvector=union_vec,
        full_configurations=full_configs,
        exact_hamiltonian=exact_h,
        exact_energy=exact_energy,
        exact_eigenvector=exact_vec,
        hartree_fock_energy=hamiltonian.hartree_fock_energy,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Prepare H2, sample its trial circuit through QDMI, and diagonalize the sampled subspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "measure", "diagonalize"),
        default="all",
        help="Run the full workflow or one Slurm stage.",
    )
    parser.add_argument("--device", help=f"QDMI device ID (allocated device in Slurm; locally {DEFAULT_DEVICE_ID}).")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--full", dest="workload", action="store_const", const="full", help="Use a larger multi-batch workload."
    )
    workload.add_argument(
        "--smoke", dest="workload", action="store_const", const="smoke", help="Use a minimal integration workload."
    )
    parser.set_defaults(workload="default")
    parser.add_argument("--shots", type=int, help="Override preset measurement shot count.")
    parser.add_argument("--batches", type=int, help="Override preset number of determinant batches.")
    parser.add_argument("--batch-size", type=int, help="Override preset determinants per batch.")
    parser.add_argument("--bond-length", type=float, default=0.75, help="H2 bond length in angstrom (STO-3G).")
    parser.add_argument(
        "--trial-angle",
        type=float,
        default=DEFAULT_TRIAL_ANGLE,
        help=f"Double-excitation mixing angle in radians (default: {DEFAULT_TRIAL_ANGLE}).",
    )
    parser.add_argument("--seed", type=int, default=7, help="Deterministic compilation, sampling, and batching seed.")
    parser.add_argument("--mpi", action="store_true", help="Distribute batch diagonalization across MPI ranks.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory (default: results).")
    args = parser.parse_args(argv)

    if not math.isfinite(args.bond_length) or args.bond_length <= 0:
        parser.error("--bond-length must be positive and finite")
    if not math.isfinite(args.trial_angle):
        parser.error("--trial-angle must be finite")
    if not 0 < args.seed < 2**31:
        parser.error("--seed must be between 1 and 2147483647")
    for flag_name, value in (("--shots", args.shots), ("--batches", args.batches), ("--batch-size", args.batch_size)):
        if value is not None and value < 1:
            parser.error(f"{flag_name} must be positive")
    if args.mpi and args.stage != "diagonalize":
        parser.error("--mpi requires --stage diagonalize")

    if args.mpi:
        from mpi4py import MPI  # ruff: ignore[import-outside-top-level] - Only the distributed stage initializes MPI.

        if MPI.COMM_WORLD.rank == 0:
            result = diagonalize(args, MPI.COMM_WORLD)
            assert result is not None
            sys.stdout.write(format_sqd_report(result) + "\n")
        else:
            mpi_sqd(MPI.COMM_WORLD)
        return

    if args.stage in {"all", "measure"}:
        measure(args)
    if args.stage in {"all", "diagonalize"}:
        result = diagonalize(args)
        assert result is not None
        sys.stdout.write(format_sqd_report(result) + "\n")


if __name__ == "__main__":
    main()
