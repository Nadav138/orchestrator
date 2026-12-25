# Copyright (c) 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.

"""Host contracts for SQD bitstring mapping, batching, and Slurm job scripts."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SQD_DIR = ROOT / "demos" / "sqd"

spec = importlib.util.spec_from_file_location("sqd_configurations", SQD_DIR / "configurations.py")
assert spec is not None
assert spec.loader is not None
configurations = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = configurations
spec.loader.exec_module(configurations)


def test_asymmetric_bitstring_ordering_roundtrip() -> None:
    """Verify descending q_{2M-1}..q_0 bitstrings map unambiguously to blocked (alpha, beta) orbitals."""
    cases = [
        ("0001", (0,), (), (1, 0, 0, 0)),
        ("0010", (1,), (), (0, 1, 0, 0)),
        ("0100", (), (0,), (0, 0, 1, 0)),
        ("1000", (), (1,), (0, 0, 0, 1)),
        ("0110", (1,), (0,), (0, 1, 1, 0)),
        ("1001", (0,), (1,), (1, 0, 0, 1)),
        ("0101", (0,), (0,), (1, 0, 1, 0)),
        ("1010", (1,), (1,), (0, 1, 0, 1)),
    ]
    for bitstring, expected_alpha, expected_beta, expected_qubits in cases:
        decoded = configurations.bitstring_to_configuration(bitstring, n_orbitals=2)
        assert decoded.alpha == expected_alpha
        assert decoded.beta == expected_beta
        assert decoded.qubit_occupations == expected_qubits
        assert decoded.bitstring == bitstring


def test_sector_filtering_discards_wrong_particle_or_spin_counts() -> None:
    """Retain only bitstrings matching (n_alpha, n_beta) and track discarded leakage."""
    noisy_counts = {
        "0101": 90,
        "1010": 8,
        "0011": 5,
        "0001": 3,
        "1101": 2,
    }
    mapping = configurations.map_bitstrings_to_configurations(noisy_counts, n_orbitals=2, n_alpha=1, n_beta=1)
    assert mapping.kept_counts == {"0101": 90, "1010": 8}
    assert mapping.discarded_counts == {"0001": 3, "0011": 5, "1101": 2}
    assert mapping.kept_shots == 98
    assert mapping.discarded_shots == 10
    assert [cfg.bitstring for cfg in mapping.configurations] == ["0101", "1010"]


def test_sector_enumeration_and_deterministic_batching() -> None:
    """Verify full-sector counts and per-batch deterministic weighted subsampling."""
    h2_sector = configurations.enumerate_sector_configurations(n_orbitals=2, n_alpha=1, n_beta=1)
    h4_sector = configurations.enumerate_sector_configurations(n_orbitals=4, n_alpha=2, n_beta=2)
    assert len(h2_sector) == 4
    assert len(h4_sector) == 36

    counts = {"0101": 100, "1010": 15, "0110": 2, "1001": 1}
    first = configurations.subsample_configuration_batches(counts, n_orbitals=2, num_batches=8, batch_size=2, seed=7)
    second = configurations.subsample_configuration_batches(counts, n_orbitals=2, num_batches=8, batch_size=2, seed=7)
    assert first == second
    assert len(first) == 8
    assert all(len(batch) == 2 for batch in first)
    with pytest.raises(ValueError, match="No valid configurations"):
        configurations.subsample_configuration_batches({}, n_orbitals=2)


def test_replay_rejects_duplicate_determinant_aliases() -> None:
    """Whitespace must not turn a single determinant into two basis vectors."""
    counts = {"0101": 1, " 0101": 1}
    with pytest.raises(ValueError, match="4-bit binary string"):
        configurations.map_bitstrings_to_configurations(counts, n_orbitals=2, n_alpha=1, n_beta=1)
    with pytest.raises(ValueError, match="4-bit binary string"):
        configurations.subsample_configuration_batches(counts, n_orbitals=2)


def test_batches_use_whole_determinants_and_empirical_weights() -> None:
    """Distinguish weighted draws from uniform sampling and spin-product expansion."""
    single = configurations.subsample_configuration_batches({"1001": 3}, n_orbitals=2, batch_size=4)
    assert [cfg.bitstring for cfg in single[0]] == ["1001"]
    draws = configurations.subsample_configuration_batches(
        {"0101": 3, "1010": 1}, n_orbitals=2, num_batches=4096, batch_size=1, seed=7
    )
    assert all(len(batch) == 1 for batch in draws)
    fraction = sum(batch[0].bitstring == "0101" for batch in draws) / len(draws)
    assert abs(fraction - 0.75) < 0.04


def test_slurm_scripts_separate_quantum_and_compute_resources() -> None:
    """Only measure.sh requests the quantum partition and HRES slot; both request explicit memory."""
    measure_directives = [
        line.removeprefix("#SBATCH ").strip()
        for line in (SQD_DIR / "measure.sh").read_text(encoding="utf-8").splitlines()
        if line.startswith("#SBATCH ")
    ]
    diagonalize_directives = [
        line.removeprefix("#SBATCH ").strip()
        for line in (SQD_DIR / "diagonalize.sh").read_text(encoding="utf-8").splitlines()
        if line.startswith("#SBATCH ")
    ]
    assert "--partition=quantum" in measure_directives
    assert "--licenses=mqt.ddsim.default:1" in measure_directives
    assert any(item.startswith("--mem=") for item in measure_directives)

    assert "--partition=compute" in diagonalize_directives
    assert "--nodes=2" in diagonalize_directives
    assert "--ntasks=4" in diagonalize_directives
    assert any(item.startswith("--mem=") for item in diagonalize_directives)
    assert not any(item.startswith("--licenses=") for item in diagonalize_directives)
