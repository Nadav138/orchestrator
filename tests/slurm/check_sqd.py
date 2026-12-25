# Copyright (c) 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.

"""Check SQD trial-circuit bit ordering, Slater-Condon projection, MPI parity, and two-stage execution."""

from __future__ import annotations

import json
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np
import pennylane as qml
from pyscf import fci, gto
from pyscf.scf import hf as pyscf_hf

DEMO = Path(__file__).resolve().parents[2] / "demos" / "sqd"
sys.path.insert(0, str(DEMO.parent / "qc-afqmc"))
sys.path.insert(0, str(DEMO))

configurations = import_module("configurations")
sqd_core = import_module("sqd")
sqd_run = import_module("run")


class _LoopbackComm:
    """Single-process stand-in verifying rank-partitioned mpi_sqd assembly."""

    def __init__(self, rank: int, size: int, shared: list[object]) -> None:
        self.rank = rank
        self.size = size
        self._shared = shared

    def bcast(self, value: object, root: int = 0) -> object:
        assert root == 0
        if self.rank == 0:
            self._shared[0] = value
        return self._shared[0]

    def gather(self, value: object, root: int = 0) -> list[object] | None:
        assert root == 0
        gathered = self._shared[1]
        assert isinstance(gathered, list)
        gathered[self.rank] = value
        return list(gathered) if self.rank == 0 else None


def check_h4_projection() -> None:
    """Compare every signed H4 matrix element with PySCF's FCI operator action."""
    atom = "H 0 0 0; H 0 0 0.9; H 0 0 1.95; H 0 0 2.85"
    ham = sqd_core.build_molecular_hamiltonian(atom, basis="sto-3g")
    sector = configurations.enumerate_sector_configurations(n_orbitals=4, n_alpha=2, n_beta=2)
    matrix = sqd_core.build_subspace_hamiltonian(sector, ham)
    # PySCF orders each spin sector by integer mask, the demo by occupied indices.
    masks = list(fci.cistring.make_strings(range(4), 2))
    addresses = [
        (masks.index(sum(1 << i for i in cfg.alpha)), masks.index(sum(1 << i for i in cfg.beta))) for cfg in sector
    ]
    assert len(set(addresses)) == len(sector) == 36
    integrals = fci.direct_spin1.absorb_h1e(ham.one_body, ham.two_body, 4, (2, 2), 0.5)
    for column, address in enumerate(addresses):
        basis = np.zeros((6, 6))
        basis[address] = 1
        applied = fci.direct_spin1.contract_2e(integrals, basis, 4, (2, 2)) + ham.nuclear_repulsion * basis
        np.testing.assert_allclose(matrix[:, column], [applied[idx] for idx in addresses], rtol=0, atol=1e-11)
    energy, vector = sqd_core.diagonalize_subspace(matrix)
    np.testing.assert_allclose(vector @ vector, 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix @ vector, energy * vector, rtol=0, atol=1e-11)
    mol = gto.M(atom=atom, basis="sto-3g", unit="Angstrom", verbose=0)
    hf = mol.RHF().run()
    assert hf.converged
    reference, _ = fci.FCI(hf).kernel()
    np.testing.assert_allclose(energy, reference, rtol=0, atol=1e-11)


def check_science() -> None:
    """Verify trial amplitudes, DDSIM readout order, Slater-Condon FCI parity, and two-stage outputs."""
    # 1. Exact statevector check of the 4-wire double-excitation ansatz.
    angle = 0.6
    ref_dev = qml.devices.DefaultQubit(wires=4)

    @qml.qnode(ref_dev)
    def trial_state() -> np.ndarray:
        sqd_run.apply_h2_trial_operations(angle)
        return qml.state()

    # In PennyLane wire order (q0, q1, q2, q3):
    # |q0=1, q1=0, q2=1, q3=0> = index 0b1010 = 10 -> bitstring(q3..q0) = "0101"
    # |q0=0, q1=1, q2=0, q3=1> = index 0b0101 =  5 -> bitstring(q3..q0) = "1010"
    expected_state = np.zeros(16, dtype=complex)
    expected_state[10] = np.cos(angle / 2)
    expected_state[5] = -np.sin(angle / 2)
    np.testing.assert_allclose(trial_state(), expected_state, rtol=0, atol=1e-14)

    # 2. Asymmetric readout check through MQT Core DDSIMDevice.
    ddsim = sqd_run.sqd_device("mqt.ddsim.default", seed=7)

    @qml.qnode(ddsim)
    def asymmetric_alpha0() -> dict[str, int]:
        qml.PauliX(0)
        return qml.counts(wires=[3, 2, 1, 0])

    @qml.qnode(ddsim)
    def asymmetric_beta0() -> dict[str, int]:
        qml.PauliX(2)
        return qml.counts(wires=[3, 2, 1, 0])

    assert qml.set_shots(asymmetric_alpha0, shots=16)() == {"0001": 16}
    assert qml.set_shots(asymmetric_beta0, shots=16)() == {"0100": 16}

    # 3. Slater-Condon matrix agreement with PySCF RHF and FCI on H2 and 4-orbital H4.
    pyscf_hf.MUTE_CHKFILE = True
    for bond_length in (0.75, 1.50):
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {bond_length}", basis="sto-3g", unit="Angstrom", verbose=0)
        hf = mol.RHF().run()
        assert hf.converged
        fci_energy, _ = fci.FCI(hf).kernel()
        hamiltonian = sqd_core.build_h2_hamiltonian(bond_length)
        hf_det = configurations.ElectronicConfiguration(alpha=(0,), beta=(0,), n_orbitals=2)
        np.testing.assert_allclose(
            sqd_core.slater_condon_element(hf_det, hf_det, hamiltonian), hf.e_tot, rtol=0, atol=1e-12
        )
        sector = configurations.enumerate_sector_configurations(n_orbitals=2, n_alpha=1, n_beta=1)
        exact_energy, _ = sqd_core.diagonalize_subspace(sqd_core.build_subspace_hamiltonian(sector, hamiltonian))
        np.testing.assert_allclose(exact_energy, fci_energy, rtol=0, atol=1e-12)

    check_h4_projection()

    # 4. MPI rank-distribution parity against local sequential batch evaluation.
    batches = configurations.subsample_configuration_batches(
        {"0101": 90, "1010": 15, "0110": 4, "1001": 3},
        n_orbitals=2,
        num_batches=6,
        batch_size=2,
        seed=7,
    )
    ham_h2 = sqd_core.build_h2_hamiltonian(0.75)
    local_evals = sqd_core.local_sqd(batches, ham_h2)
    shared: list[object] = [None, [None] * 4]
    rank_zero = _LoopbackComm(0, 4, shared)
    rank_zero.bcast((batches, ham_h2))
    for rank in range(1, 4):
        assert sqd_core.mpi_sqd(_LoopbackComm(rank, 4, shared)) is None
    mpi_evals = sqd_core.mpi_sqd(rank_zero, (batches, ham_h2))
    assert mpi_evals is not None
    for distributed, local in zip(mpi_evals, local_evals, strict=True):
        assert distributed.batch_index == local.batch_index
        assert distributed.configurations == local.configurations
        assert distributed.energy == local.energy
        np.testing.assert_allclose(distributed.eigenvector, local.eigenvector, rtol=0, atol=1e-12)

    # 5. End-to-end two-stage execution + missed-configuration check.
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "sqd-smoke"
        sqd_run.main(["--stage", "measure", "--smoke", "--output", str(out_dir)])
        sqd_run.main(["--stage", "diagonalize", "--output", str(out_dir)])
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["qdmi_jobs"] == 1
        assert summary["device"] == "mqt.ddsim.default"
        np.testing.assert_allclose(summary["union_sqd_energy"], summary["fci_energy"], rtol=0, atol=1e-12)
        assert (out_dir / "results.npz").is_file()
        assert (out_dir / "energies.png").is_file()

        # Replay the same shots with a single one-determinant batch. The separate
        # all-valid solve still includes the determinant omitted by this batch.
        path = out_dir / "measurements.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["workload"].update(name="default", batches=1, batch_size=1)
        path.write_text(json.dumps(data), encoding="utf-8")
        sqd_run.main(["--stage", "diagonalize", "--output", str(out_dir)])
        replay = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert replay["sampled_subspace_dimension"] == 2
        assert replay["best_batch_sqd_energy"] - replay["fci_energy"] > 0.02
        assert abs(replay["union_sqd_energy"] - replay["fci_energy"]) < 1e-12

    missed = sqd_run.run_sqd_h2(bond_length_angstrom=0.75, shots=16, seed=7, trial_angle=0.0)
    assert missed.subspace_dimension == 1
    np.testing.assert_allclose(missed.subspace_energy, missed.hartree_fock_energy, rtol=0, atol=1e-12)
    assert missed.energy_error > 0.02


if __name__ == "__main__":
    check_science()
    sys.stdout.write("PASS SQD: trial amplitudes, DDSIM readout order, Slater-Condon FCI parity, two-stage run\n")
