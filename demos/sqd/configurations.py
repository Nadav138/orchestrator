# Copyright (c) 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.

"""Spin-orbital bitstring decoding, electron-sector filtering, and batch subsampling.

Implements the configuration-mapping and batch-sampling steps of SQD
(Robledo-Moreno et al., arXiv:2405.05068, 2024) in a single-pass form without
iterative S-CORE configuration recovery or spin-product closure.

Spin-orbital and bitstring convention (blocked spin order, descending bit labels):
    * Wires ``0 .. M-1`` encode alpha (spin-up) spatial orbitals ``0 .. M-1``.
    * Wires ``M .. 2M-1`` encode beta (spin-down) spatial orbitals ``0 .. M-1``.
    * Measured bitstrings list ``q_{2M-1} ... q_1 q_0`` left to right (wire 0 is
      the rightmost character), matching QDMI ``c[2M-1]..c[0]`` and PennyLane
      ``qml.counts(wires=[2M-1, ..., 0])``. Thus the left half holds the beta
      register and the right half holds the alpha register.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, order=True)
class ElectronicConfiguration:
    """A single Slater determinant in blocked ``(alpha, beta)`` spatial-orbital order.

    Attributes:
        alpha: Sorted occupied spatial-orbital indices for spin-up electrons.
        beta: Sorted occupied spatial-orbital indices for spin-down electrons.
        n_orbitals: Total number of spatial molecular orbitals ``M``.
    """

    alpha: tuple[int, ...]
    beta: tuple[int, ...]
    n_orbitals: int

    def __post_init__(self) -> None:
        """Validate orbital indices and canonical sorting.

        Raises:
            ValueError: If ``n_orbitals`` is non-positive or orbital indices are invalid.
        """
        if self.n_orbitals < 1:
            msg = f"n_orbitals must be positive, got {self.n_orbitals}."
            raise ValueError(msg)
        for label, indices in (("alpha", self.alpha), ("beta", self.beta)):
            if tuple(sorted(set(indices))) != indices:
                msg = f"{label} orbital indices must be strictly increasing, got {indices}."
                raise ValueError(msg)
            if any(index < 0 or index >= self.n_orbitals for index in indices):
                msg = f"{label} orbital indices out of range 0..{self.n_orbitals - 1}: {indices}."
                raise ValueError(msg)

    @property
    def n_alpha(self) -> int:
        """Number of spin-up electrons."""
        return len(self.alpha)

    @property
    def n_beta(self) -> int:
        """Number of spin-down electrons."""
        return len(self.beta)

    @property
    def qubit_occupations(self) -> tuple[int, ...]:
        """Occupations ``(q_0, ..., q_{2M-1})`` with ``alpha`` in ``0..M-1`` and ``beta`` in ``M..2M-1``."""
        alpha_set = set(self.alpha)
        beta_set = set(self.beta)
        alpha_bits = tuple(1 if orbital in alpha_set else 0 for orbital in range(self.n_orbitals))
        beta_bits = tuple(1 if orbital in beta_set else 0 for orbital in range(self.n_orbitals))
        return alpha_bits + beta_bits

    @property
    def bitstring(self) -> str:
        """Computational-basis string ``q_{2M-1}...q_1 q_0`` (wire 0 on the right)."""
        return "".join(str(bit) for bit in reversed(self.qubit_occupations))


@dataclass(frozen=True)
class SubspaceMapping:
    """Result of mapping raw measurement bitstrings into a fixed electron sector."""

    raw_counts: dict[str, int]
    kept_counts: dict[str, int]
    discarded_counts: dict[str, int]
    configurations: tuple[ElectronicConfiguration, ...]

    @property
    def kept_shots(self) -> int:
        """Total number of shots landing in the target ``(n_alpha, n_beta)`` sector."""
        return sum(self.kept_counts.values())

    @property
    def discarded_shots(self) -> int:
        """Total number of shots discarded for leaving the target electron sector."""
        return sum(self.discarded_counts.values())


def bitstring_to_configuration(bitstring: str, *, n_orbitals: int) -> ElectronicConfiguration:
    """Decode a bitstring ``q_{2M-1}...q_0`` into an ``ElectronicConfiguration``.

    Reversing the string aligns index ``q`` with wire ``q``:
        * ``qubits[0 : n_orbitals]`` -> alpha spatial orbitals ``0 .. n_orbitals - 1``
        * ``qubits[n_orbitals : 2 * n_orbitals]`` -> beta spatial orbitals ``0 .. n_orbitals - 1``

    Args:
        bitstring: Measured binary string of length ``2 * n_orbitals``.
        n_orbitals: Number of spatial orbitals ``M``.

    Returns:
        Decoded spin-resolved electronic configuration.

    Raises:
        ValueError: If ``n_orbitals < 1`` or ``bitstring`` is not a ``2 * n_orbitals`` binary string.
    """
    if n_orbitals < 1:
        msg = f"n_orbitals must be positive, got {n_orbitals}."
        raise ValueError(msg)
    clean = bitstring.strip()
    expected_width = 2 * n_orbitals
    if len(clean) != expected_width or any(ch not in {"0", "1"} for ch in clean):
        msg = f"Expected a {expected_width}-bit binary string, got {bitstring!r}."
        raise ValueError(msg)

    qubits = tuple(int(ch) for ch in reversed(clean))
    alpha = tuple(orbital for orbital, occupied in enumerate(qubits[:n_orbitals]) if occupied)
    beta = tuple(orbital for orbital, occupied in enumerate(qubits[n_orbitals:]) if occupied)
    return ElectronicConfiguration(alpha=alpha, beta=beta, n_orbitals=n_orbitals)


def map_bitstrings_to_configurations(
    counts: Mapping[str, int],
    *,
    n_orbitals: int,
    n_alpha: int,
    n_beta: int,
) -> SubspaceMapping:
    """Filter measured bitstrings to the conserved ``(n_alpha, n_beta)`` electron sector.

    Args:
        counts: Measured bitstring counts.
        n_orbitals: Number of spatial orbitals ``M``.
        n_alpha: Target number of spin-up electrons.
        n_beta: Target number of spin-down electrons.

    Returns:
        ``SubspaceMapping`` with kept/discarded counts and sorted unique determinants.
    """
    raw_counts = {str(bitstring): int(count) for bitstring, count in sorted(counts.items()) if count > 0}
    kept_counts: dict[str, int] = {}
    discarded_counts: dict[str, int] = {}
    valid_configs: list[ElectronicConfiguration] = []

    for bitstring, count in raw_counts.items():
        config = bitstring_to_configuration(bitstring, n_orbitals=n_orbitals)
        if config.n_alpha == n_alpha and config.n_beta == n_beta:
            kept_counts[bitstring] = count
            valid_configs.append(config)
        else:
            discarded_counts[bitstring] = count

    return SubspaceMapping(
        raw_counts=raw_counts,
        kept_counts=kept_counts,
        discarded_counts=discarded_counts,
        configurations=tuple(sorted(set(valid_configs))),
    )


def enumerate_sector_configurations(
    *,
    n_orbitals: int,
    n_alpha: int,
    n_beta: int,
) -> tuple[ElectronicConfiguration, ...]:
    """Enumerate every determinant in the ``(n_alpha, n_beta)`` FCI sector.

    Args:
        n_orbitals: Number of spatial orbitals ``M``.
        n_alpha: Number of spin-up electrons.
        n_beta: Number of spin-down electrons.

    Returns:
        Sorted tuple of all ``comb(M, n_alpha) * comb(M, n_beta)`` determinants.
    """
    configs = [
        ElectronicConfiguration(alpha=alpha, beta=beta, n_orbitals=n_orbitals)
        for alpha in itertools.combinations(range(n_orbitals), n_alpha)
        for beta in itertools.combinations(range(n_orbitals), n_beta)
    ]
    return tuple(sorted(configs))


def subsample_configuration_batches(
    kept_counts: Mapping[str, int],
    *,
    n_orbitals: int,
    num_batches: int = 1,
    batch_size: int | None = None,
    seed: int = 7,
) -> tuple[tuple[ElectronicConfiguration, ...], ...]:
    """Draw deterministic determinant batches weighted by empirical shot counts.

    Each batch ``b`` uses an independent stream seeded from ``(seed, b)`` and
    samples without replacement via Efraimidis-Spirakis exponential keys
    ``u_i ** (1 / count_i)``, so single-process and MPI executions produce
    identical batches regardless of worker count. When ``batch_size`` is ``None``
    or at least the number of unique valid configurations, each batch contains
    the full sampled union.

    Args:
        kept_counts: Valid-sector bitstring counts.
        n_orbitals: Number of spatial orbitals ``M``.
        num_batches: Number of subspace batches ``K`` to generate.
        batch_size: Maximum determinants per batch, or ``None`` for full union.
        seed: Base deterministic integer seed.

    Returns:
        Tuple of ``num_batches`` sorted determinant tuples.

    Raises:
        ValueError: If ``kept_counts`` is empty, ``num_batches < 1``, or ``batch_size < 1``.
    """
    items = [(str(bits), int(count)) for bits, count in sorted(kept_counts.items()) if count > 0]
    if not items:
        msg = "No valid configurations in the target (n_alpha, n_beta) electron sector."
        raise ValueError(msg)
    if num_batches < 1:
        msg = f"num_batches must be positive, got {num_batches}."
        raise ValueError(msg)
    if batch_size is not None and batch_size < 1:
        msg = f"batch_size must be positive when specified, got {batch_size}."
        raise ValueError(msg)

    decoded = {bits: bitstring_to_configuration(bits, n_orbitals=n_orbitals) for bits, _ in items}
    target = len(items) if batch_size is None else min(batch_size, len(items))
    if target == len(items):
        full_union = tuple(sorted(decoded.values()))
        return tuple(full_union for _ in range(num_batches))

    batches: list[tuple[ElectronicConfiguration, ...]] = []
    for batch_index in range(num_batches):
        rng = random.Random(  # ruff: ignore[suspicious-non-cryptographic-random-usage] - Deterministic statistical subsampling.
            f"{seed}:{batch_index}"
        )
        keyed = sorted(
            ((rng.random() ** (1.0 / count), bits) for bits, count in items),
            reverse=True,
        )
        chosen = tuple(sorted(decoded[bits] for _, bits in keyed[:target]))
        batches.append(chosen)
    return tuple(batches)
