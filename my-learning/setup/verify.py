#!/usr/bin/env python3
"""End-to-end verification for the quantum-hpc Python 3.14 environment."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def check_versions() -> None:
    """Print core runtime and library versions."""
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    assert sys.version_info >= (3, 14), f"Expected Python >= 3.14, got {sys.version}"
    packages = [
        "mqt-core",
        "pennylane",
        "qiskit",
        "pyscf",
        "numba",
        "openfermion",
        "mpi4py",
        "cudaq",
        "numpy",
        "scipy",
        "matplotlib",
        "pandas",
        "ipykernel",
        "pytest",
    ]
    for pkg in packages:
        print(f"  {pkg}: {importlib.metadata.version(pkg)}")


def check_qiskit() -> None:
    """Verify Qiskit statevector sampling."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    state = Statevector.from_instruction(circuit)
    state.seed(7)
    counts = state.sample_counts(64)
    assert set(counts).issubset({"00", "11"}), f"Unexpected Bell counts: {counts}"
    print(f"Qiskit Bell OK: {dict(counts)}")


def check_cudaq() -> None:
    """Verify CUDA-Q CPU backend execution."""
    import cudaq

    cudaq.set_target("qpp-cpu")
    cudaq.set_random_seed(7)
    kernel = cudaq.make_kernel()
    q = kernel.qalloc(2)
    kernel.h(q[0])
    kernel.cx(q[0], q[1])
    kernel.mz(q)
    counts = dict(cudaq.sample(kernel, shots_count=64).items())
    assert set(counts).issubset({"00", "11"}), f"Unexpected CUDA-Q Bell counts: {counts}"
    print(f"CUDA-Q (qpp-cpu) Bell OK: {counts}")


def check_chemistry_and_jit() -> None:
    """Verify PySCF, OpenFermion, Numba, and h5py."""
    import h5py
    import numba
    import openfermion
    from pyscf import gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 0.75", basis="sto-3g", verbose=0)
    e_hf = scf.RHF(mol).kernel()
    assert -1.12 < e_hf < -1.11, f"Unexpected H2 RHF energy: {e_hf}"

    @numba.njit
    def add_one(x: int) -> int:
        return x + 1

    assert add_one(41) == 42
    _ = (h5py.__version__, openfermion.__version__)
    print(f"PySCF + Numba + OpenFermion + h5py OK (H2 RHF={e_hf:.6f} Ha)")


def check_orchestrator() -> None:
    """Run upstream check_workflows.py, QC-AFQMC smoke run, and host pytest suite."""
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/check_workflows.py")], check=True)
    print("MQSC check_workflows.py (MLIR / QASM3 / QIR / QDMI / Qiskit / PennyLane) OK")

    smoke_out = REPO_ROOT / "build/afqmc-smoke-qhpc"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "demos/qc-afqmc/run.py"), "--smoke", "--output", str(smoke_out)],
        check=True,
    )
    print(f"QC-AFQMC smoke run OK -> {smoke_out}")

    subprocess.run([sys.executable, "-m", "pytest", "-q", str(REPO_ROOT / "tests")], check=True)
    print("Host pytest suite OK")


def main() -> None:
    check_versions()
    check_qiskit()
    check_cudaq()
    check_chemistry_and_jit()
    check_orchestrator()
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
