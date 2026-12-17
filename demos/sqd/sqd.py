# Copyright (c) 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.

"""Slater-Condon subspace projection, diagonalization, and MPI batch execution for SQD.

Implements the classical subspace-projection and distributed eigensolver stage
of SQD (Robledo-Moreno et al., arXiv:2405.05068, 2024), using dense ``eigh`` on
the sampled determinants in this small-molecule baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo, gto
from pyscf.scf import hf as pyscf_hf

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mpi4py.MPI import Comm

    from configurations import ElectronicConfiguration, SubspaceMapping


@dataclass(frozen=True)
class MolecularHamiltonian:
    """Born-Oppenheimer electronic Hamiltonian in an orthonormal spatial MO basis.

    ``two_body`` uses chemist's notation ``(pq|rs)`` so that
    ``two_body[p, q, r, s] = integral phi_p(1) phi_q(1) (1/r_12) phi_r(2) phi_s(2)``.
    """

    nuclear_repulsion: float
    one_body: np.ndarray
    two_body: np.ndarray
    n_orbitals: int
    n_alpha: int
    n_beta: int
    hartree_fock_energy: float


@dataclass(frozen=True)
class BatchEvaluation:
    """Subspace diagonalization result for one determinant batch."""

    batch_index: int
    configurations: tuple[ElectronicConfiguration, ...]
    energy: float
    eigenvector: np.ndarray

    @property
    def dimension(self) -> int:
        """Number of determinants in this batch subspace."""
        return len(self.configurations)


@dataclass(frozen=True)
class SQDResult:
    """SQD calculation output paired with exact diagonalization in the same sector."""

    bond_length_angstrom: float
    basis: str
    device: str
    seed: int
    shots: int
    trial_angle: float
    mapping: SubspaceMapping
    batches: tuple[BatchEvaluation, ...]
    best_batch: BatchEvaluation
    subspace_hamiltonian: np.ndarray
    subspace_energy: float
    subspace_eigenvector: np.ndarray
    full_configurations: tuple[ElectronicConfiguration, ...]
    exact_hamiltonian: np.ndarray
    exact_energy: float
    exact_eigenvector: np.ndarray
    hartree_fock_energy: float

    @property
    def subspace_dimension(self) -> int:
        """Number of unique valid determinants in the sampled union subspace."""
        return len(self.mapping.configurations)

    @property
    def full_sector_dimension(self) -> int:
        """Total number of determinants in the full ``(n_alpha, n_beta)`` sector."""
        return len(self.full_configurations)

    @property
    def energy_error(self) -> float:
        """Variational error ``E_SQD - E_exact`` for the sampled union subspace in hartree."""
        return self.subspace_energy - self.exact_energy


def build_molecular_hamiltonian(
    atom: str,
    *,
    basis: str = "sto-3g",
    charge: int = 0,
    spin: int = 0,
) -> MolecularHamiltonian:
    """Compute canonical RHF molecular-orbital integrals in memory with PySCF.

    Args:
        atom: PySCF geometry specification in angstrom.
        basis: Gaussian basis set name.
        charge: Total molecular charge.
        spin: Unpaired electron count ``2S = n_alpha - n_beta``.

    Returns:
        Second-quantized molecular Hamiltonian in the RHF MO basis.

    Raises:
        RuntimeError: If restricted Hartree-Fock fails to converge.
    """
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", charge=charge, spin=spin, verbose=0)
    pyscf_hf.MUTE_CHKFILE = True
    hf = mol.RHF().run()
    if not hf.converged:
        msg = "Restricted Hartree-Fock did not converge."
        raise RuntimeError(msg)

    mo_coeff = np.asarray(hf.mo_coeff, dtype=float)
    n_orbitals = int(mo_coeff.shape[1])
    one_body = mo_coeff.T @ np.asarray(hf.get_hcore(), dtype=float) @ mo_coeff
    packed_eri = ao2mo.incore.full(mol.intor("int2e"), mo_coeff)
    two_body = np.asarray(ao2mo.restore(1, packed_eri, n_orbitals), dtype=float)
    n_alpha, n_beta = (int(count) for count in mol.nelec)

    return MolecularHamiltonian(
        nuclear_repulsion=float(mol.energy_nuc()),
        one_body=one_body,
        two_body=two_body,
        n_orbitals=n_orbitals,
        n_alpha=n_alpha,
        n_beta=n_beta,
        hartree_fock_energy=float(hf.e_tot),
    )


def build_h2_hamiltonian(
    bond_length_angstrom: float = 0.75,
    *,
    basis: str = "sto-3g",
) -> MolecularHamiltonian:
    """Build the H2 molecular-orbital Hamiltonian at a given H-H bond length.

    Args:
        bond_length_angstrom: Internuclear H-H separation in angstrom.
        basis: Gaussian basis set name (default ``"sto-3g"``, giving 2 spatial MOs / 4 wires).

    Returns:
        Molecular Hamiltonian in the canonical RHF basis.

    Raises:
        ValueError: If ``bond_length_angstrom`` is not positive and finite.
    """
    if not math.isfinite(bond_length_angstrom) or bond_length_angstrom <= 0:
        msg = f"bond_length_angstrom must be positive and finite, got {bond_length_angstrom}."
        raise ValueError(msg)
    return build_molecular_hamiltonian(f"H 0 0 0; H 0 0 {bond_length_angstrom}", basis=basis)


def _single_excitation_diff(
    bra_occ: tuple[int, ...],
    ket_occ: tuple[int, ...],
) -> tuple[int, int, int]:
    """Return ``(i, a, sign)`` when ``bra_occ`` and ``ket_occ`` differ by one orbital ``a -> i``."""
    (i,) = tuple(orbital for orbital in bra_occ if orbital not in ket_occ)
    (a,) = tuple(orbital for orbital in ket_occ if orbital not in bra_occ)
    sign = -1 if (bra_occ.index(i) + ket_occ.index(a)) % 2 else 1
    return i, a, sign


def _double_excitation_diff(
    bra_occ: tuple[int, ...],
    ket_occ: tuple[int, ...],
) -> tuple[int, int, int, int, int]:
    """Return ``(i, j, a, b, sign)`` when ``bra_occ`` and ``ket_occ`` differ by two orbitals."""
    i, j = (orbital for orbital in bra_occ if orbital not in ket_occ)
    a, b = (orbital for orbital in ket_occ if orbital not in bra_occ)
    parity = bra_occ.index(i) + bra_occ.index(j) + ket_occ.index(a) + ket_occ.index(b)
    sign = -1 if parity % 2 else 1
    return i, j, a, b, sign


def slater_condon_element(
    bra: ElectronicConfiguration,
    ket: ElectronicConfiguration,
    hamiltonian: MolecularHamiltonian,
) -> float:
    """Evaluate ``<bra | H | ket>`` between two Slater determinants via the Slater-Condon rules.

    Determinants are ordered as ``a^dag_{alpha_0} ... a^dag_{alpha_{N_a-1}}
    a^dag_{beta_0} ... a^dag_{beta_{N_b-1}} |vac>`` with ascending spatial indices.

    Args:
        bra: Left determinant ``<Phi_I|``.
        ket: Right determinant ``|Phi_J>``.
        hamiltonian: Molecular Hamiltonian in the spatial MO basis.

    Returns:
        Real matrix element ``H_{IJ}`` in hartree.
    """
    if bra.n_alpha != ket.n_alpha or bra.n_beta != ket.n_beta:
        return 0.0

    diff_alpha = len(set(bra.alpha) - set(ket.alpha))
    diff_beta = len(set(bra.beta) - set(ket.beta))
    excitation_degree = diff_alpha + diff_beta
    if excitation_degree > 2:
        return 0.0

    h1 = hamiltonian.one_body
    h2 = hamiltonian.two_body

    if excitation_degree == 0:
        energy = hamiltonian.nuclear_repulsion
        energy += sum(float(h1[p, p]) for p in bra.alpha)
        energy += sum(float(h1[p, p]) for p in bra.beta)
        energy += 0.5 * sum(float(h2[p, p, q, q] - h2[p, q, q, p]) for p in bra.alpha for q in bra.alpha)
        energy += 0.5 * sum(float(h2[p, p, q, q] - h2[p, q, q, p]) for p in bra.beta for q in bra.beta)
        energy += sum(float(h2[p, p, q, q]) for p in bra.alpha for q in bra.beta)
        return float(energy)

    if excitation_degree == 1:
        if diff_alpha == 1:
            i, a, sign = _single_excitation_diff(bra.alpha, ket.alpha)
            same_spin_common = tuple(orbital for orbital in bra.alpha if orbital in ket.alpha)
            other_spin = bra.beta
        else:
            i, a, sign = _single_excitation_diff(bra.beta, ket.beta)
            same_spin_common = tuple(orbital for orbital in bra.beta if orbital in ket.beta)
            other_spin = bra.alpha
        value = float(h1[i, a])
        value += sum(float(h2[i, a, k, k] - h2[i, k, k, a]) for k in same_spin_common)
        value += sum(float(h2[i, a, k, k]) for k in other_spin)
        return float(sign * value)

    # Remaining case: two-electron (double) excitation, either opposite-spin or same-spin.
    if diff_alpha == 1 and diff_beta == 1:
        i, a, sign_alpha = _single_excitation_diff(bra.alpha, ket.alpha)
        j, b, sign_beta = _single_excitation_diff(bra.beta, ket.beta)
        return float(sign_alpha * sign_beta * h2[i, a, j, b])

    if diff_alpha == 2:
        i, j, a, b, sign = _double_excitation_diff(bra.alpha, ket.alpha)
    else:
        i, j, a, b, sign = _double_excitation_diff(bra.beta, ket.beta)
    return float(sign * (h2[i, a, j, b] - h2[i, b, j, a]))


def build_subspace_hamiltonian(
    configurations: Sequence[ElectronicConfiguration],
    hamiltonian: MolecularHamiltonian,
) -> np.ndarray:
    """Project the molecular Hamiltonian onto the span of ``configurations``.

    Args:
        configurations: Ordered sequence of unique valid Slater determinants.
        hamiltonian: Molecular Hamiltonian in the spatial MO basis.

    Returns:
        Symmetric matrix ``H_sub`` of shape ``(d, d)`` with ``H_sub[I, J] = <Phi_I|H|Phi_J>``.

    Raises:
        ValueError: If ``configurations`` is empty.
    """
    dimension = len(configurations)
    if dimension == 0:
        msg = "Cannot construct a subspace Hamiltonian from zero valid configurations."
        raise ValueError(msg)

    matrix = np.zeros((dimension, dimension), dtype=float)
    for row in range(dimension):
        matrix[row, row] = slater_condon_element(configurations[row], configurations[row], hamiltonian)
        for col in range(row + 1, dimension):
            element = slater_condon_element(configurations[row], configurations[col], hamiltonian)
            matrix[row, col] = element
            matrix[col, row] = element
    return matrix


def diagonalize_subspace(hamiltonian_matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the lowest eigenvalue and ground eigenvector of a symmetric subspace matrix.

    Args:
        hamiltonian_matrix: Real symmetric projected Hamiltonian ``H_sub``.

    Returns:
        Tuple ``(ground_energy, ground_eigenvector)`` with canonical positive dominant amplitude.

    Raises:
        ValueError: If ``hamiltonian_matrix`` is not a non-empty square matrix.
    """
    if hamiltonian_matrix.ndim != 2 or hamiltonian_matrix.shape[0] != hamiltonian_matrix.shape[1]:
        msg = f"Expected a non-empty square matrix, got shape {hamiltonian_matrix.shape}."
        raise ValueError(msg)
    if hamiltonian_matrix.shape[0] == 0:
        msg = "Cannot diagonalize an empty Hamiltonian matrix."
        raise ValueError(msg)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian_matrix)
    ground_vector = np.asarray(eigenvectors[:, 0], dtype=float)
    dominant_index = int(np.argmax(np.abs(ground_vector)))
    if ground_vector[dominant_index] < 0:
        ground_vector = -ground_vector
    return float(eigenvalues[0]), ground_vector


def _evaluate_one_batch(
    batch_index: int,
    configurations: tuple[ElectronicConfiguration, ...],
    hamiltonian: MolecularHamiltonian,
) -> BatchEvaluation:
    """Project and diagonalize ``hamiltonian`` on one determinant batch.

    Returns:
        Completed ``BatchEvaluation`` for ``batch_index``.
    """
    matrix = build_subspace_hamiltonian(configurations, hamiltonian)
    energy, vector = diagonalize_subspace(matrix)
    return BatchEvaluation(
        batch_index=batch_index,
        configurations=configurations,
        energy=energy,
        eigenvector=vector,
    )


def local_sqd(
    batches: Sequence[tuple[ElectronicConfiguration, ...]],
    hamiltonian: MolecularHamiltonian,
) -> tuple[BatchEvaluation, ...]:
    """Project and diagonalize every determinant batch sequentially in one process.

    Args:
        batches: Sequence of determinant batches.
        hamiltonian: Molecular Hamiltonian in the RHF MO basis.

    Returns:
        Ordered tuple of ``BatchEvaluation`` records.
    """
    return tuple(_evaluate_one_batch(index, batch, hamiltonian) for index, batch in enumerate(batches))


def mpi_sqd(
    comm: Comm,
    inputs: tuple[tuple[tuple[ElectronicConfiguration, ...], ...], MolecularHamiltonian] | None = None,
) -> tuple[BatchEvaluation, ...] | None:
    """Distribute determinant-batch diagonalizations across MPI ranks and gather on rank zero.

    Rank zero supplies ``inputs`` as ``(batches, hamiltonian)``; non-zero ranks
    pass only ``comm``. Each rank evaluates batches ``range(comm.rank, len(batches), comm.size)``.

    Args:
        comm: Active MPI communicator.
        inputs: Tuple ``(batches, hamiltonian)`` on rank zero, ``None`` on other ranks.

    Returns:
        Ordered tuple of ``BatchEvaluation`` records on rank zero; ``None`` on other ranks.
    """
    batches, hamiltonian = comm.bcast(inputs, root=0)
    local_evaluations = [
        _evaluate_one_batch(index, batches[index], hamiltonian) for index in range(comm.rank, len(batches), comm.size)
    ]
    gathered = comm.gather(local_evaluations, root=0)
    if comm.rank != 0:
        return None
    assert gathered is not None
    ordered = sorted(
        (evaluation for rank_list in gathered for evaluation in rank_list), key=lambda item: item.batch_index
    )
    return tuple(ordered)


def format_sqd_report(result: SQDResult) -> str:
    """Format a human-readable summary of an SQD calculation.

    Args:
        result: Completed ``SQDResult``.

    Returns:
        Multi-line summary of sampled determinants, subspace size, and energies.
    """
    lines = [
        f"H2 SQD ({result.basis}, bond length = {result.bond_length_angstrom:.2f} A, device = {result.device})",
        (
            f"Sampling: shots = {result.shots}, seed = {result.seed}, "
            f"trial_angle = {result.trial_angle:.3f} rad, batches = {len(result.batches)}"
        ),
        f"Raw bitstring counts (q3 q2 q1 q0 = beta_1 beta_0 alpha_1 alpha_0): {result.mapping.raw_counts}",
        (
            f"Sector filter (n_alpha=1, n_beta=1): kept {result.mapping.kept_shots}/{result.shots} shots, "
            f"discarded {result.mapping.discarded_shots} shots"
        ),
        (
            f"Sampled subspace size: {result.subspace_dimension} / {result.full_sector_dimension} "
            "determinants in the (1 alpha, 1 beta) sector (16 in the full 4-qubit space)"
        ),
        "Sampled configurations:",
    ]
    for index, (config, amplitude) in enumerate(
        zip(result.mapping.configurations, result.subspace_eigenvector, strict=True)
    ):
        shots_for_config = result.mapping.kept_counts[config.bitstring]
        lines.append(
            f"  [{index}] bitstring={config.bitstring}  qubits(q0..q3)={config.qubit_occupations}  "
            f"alpha={config.alpha} beta={config.beta}  shots={shots_for_config}  "
            f"c_SQD={amplitude:+.6f}"
        )
    lines.extend((
        f"Hartree-Fock energy : {result.hartree_fock_energy:.8f} Ha",
        (
            f"Best batch energy   : {result.best_batch.energy:.8f} Ha "
            f"(batch {result.best_batch.batch_index}, dim={result.best_batch.dimension})"
        ),
        f"SQD subspace energy : {result.subspace_energy:.8f} Ha",
        f"Exact sector energy : {result.exact_energy:.8f} Ha",
        f"Error (SQD - exact) : {result.energy_error:+.3e} Ha",
    ))
    return "\n".join(lines)
