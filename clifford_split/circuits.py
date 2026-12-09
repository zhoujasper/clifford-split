"""A minimal Clifford circuit format, random circuits, and conversions.

A circuit is a list of gates, each a tuple:
    ("H", q), ("S", q), ("SDG", q), ("Z", q), ("CX", control, target), ("CZ", a, b).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pyzx as zx
import stim

Gate = tuple
Circuit = list

TWO_QUBIT = {"CX", "CZ"}


def random_clifford_circuit(n: int, num_gates: int, rng: np.random.Generator) -> Circuit:
    """Random Clifford circuit with gates drawn uniformly from {H, S, CNOT}."""
    circ: Circuit = []
    for _ in range(num_gates):
        kind = rng.choice(["H", "S", "CX"])
        if kind in TWO_QUBIT:
            a, b = rng.choice(n, size=2, replace=False)
            circ.append((str(kind), int(a), int(b)))
        else:
            circ.append((str(kind), int(rng.integers(n))))
    return circ


def random_cnot_circuit(n: int, num_gates: int, rng: np.random.Generator) -> Circuit:
    """Random circuit of CNOT gates only."""
    circ: Circuit = []
    for _ in range(num_gates):
        c, t = rng.choice(n, size=2, replace=False)
        circ.append(("CX", int(c), int(t)))
    return circ


def crossing_gates(circ: Circuit, alice: set[int]) -> int:
    """Number of two-qubit gates acting on one qubit of Alice and one of Bob."""
    return sum(1 for g in circ if g[0] in TWO_QUBIT and ((g[1] in alice) != (g[2] in alice)))


def to_stim(circ: Circuit, n: int) -> stim.Circuit:
    names = {"H": "H", "S": "S", "SDG": "S_DAG", "Z": "Z", "CX": "CX", "CZ": "CZ"}
    c = stim.Circuit()
    for g in circ:
        c.append(names[g[0]], list(g[1:]))
    # make sure all n qubits exist
    c.append("I", list(range(n)))
    return c


def tableau(circ: Circuit, n: int) -> stim.Tableau:
    return stim.Tableau.from_circuit(to_stim(circ, n))


def to_pyzx(circ: Circuit, n: int) -> zx.Circuit:
    c = zx.Circuit(n)
    for g in circ:
        if g[0] == "H":
            c.add_gate("HAD", g[1])
        elif g[0] == "S":
            c.add_gate("ZPhase", g[1], phase=Fraction(1, 2))
        elif g[0] == "SDG":
            c.add_gate("ZPhase", g[1], phase=Fraction(3, 2))
        elif g[0] == "Z":
            c.add_gate("ZPhase", g[1], phase=Fraction(1))
        elif g[0] == "CX":
            c.add_gate("CNOT", g[1], g[2])
        elif g[0] == "CZ":
            c.add_gate("CZ", g[1], g[2])
        else:
            raise ValueError(f"unknown gate {g}")
    return c


def phase_gates(q: int, phase: Fraction) -> Circuit:
    """Z-phase gate exp(i*pi*phase*|1><1|) on qubit q, for multiples of 1/2."""
    phase = Fraction(phase) % 2
    return {
        Fraction(0): [],
        Fraction(1, 2): [("S", q)],
        Fraction(1): [("Z", q)],
        Fraction(3, 2): [("SDG", q)],
    }[phase]
