"""The routine: split a Clifford circuit between Alice and Bob.

Step 1  rewrite C into the normal form LC - CZ - PNF - H - CZ - LC
        (lecture notes, Sec. 15.2-16.1; computed with PyZX).
Step 2  turn the crossing CZ gates of each CZ layer into CNOTs from Alice to Bob,
        conjugated by Hadamards on Bob's qubits. This gives the CNOT layers
        L0, L1 (the PNF) and L2.
Step 3  (fold) each layer is described by its own parity matrix; the matrix of the
        folded diagram is block diagonal with one block per layer.
Step 4  bring the Alice-Bob blocks of every layer to Smith normal form with
        row and column additions restricted to one machine; each addition is a
        local CNOT before or after the layer.
Step 5  implement each remaining crossing wire with one Bell state (see protocol.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import pyzx as zx
from pyzx.utils import EdgeType

from . import f2
from .circuits import Circuit, phase_gates, to_pyzx


# --------------------------------------------------------------------------- Step 1


@dataclass
class NormalForm:
    """C = H_in . P_in . CZ(gamma_in) . CNOT(m) . H . CZ(gamma_out) . P_out . H_out."""

    n: int
    h_in: list[bool]
    phase_in: list[Fraction]
    gamma_in: np.ndarray  # adjacency matrix of the first CZ layer
    m: np.ndarray  # parity matrix of the PNF (rows: outputs, columns: inputs)
    gamma_out: np.ndarray  # adjacency matrix of the second CZ layer
    phase_out: list[Fraction]
    h_out: list[bool]

    def circuit(self) -> Circuit:
        n = self.n
        c: Circuit = [("H", q) for q in range(n) if self.h_in[q]]
        for q in range(n):
            c += phase_gates(q, self.phase_in[q])
        c += [("CZ", a, b) for a in range(n) for b in range(a + 1, n) if self.gamma_in[a, b]]
        c += [("CX", ctrl, tgt) for ctrl, tgt in f2.cnot_synthesis(self.m)]
        c += [("H", q) for q in range(n)]
        c += [("CZ", a, b) for a in range(n) for b in range(a + 1, n) if self.gamma_out[a, b]]
        for q in range(n):
            c += phase_gates(q, self.phase_out[q])
        c += [("H", q) for q in range(n) if self.h_out[q]]
        return c


def normal_form(circ: Circuit, n: int) -> NormalForm:
    """Step 1: the normal form of diagram (59) of the lecture notes.

    A CNOT circuit is phase-free, so it reduces directly to its parity normal
    form (lecture notes, Cor. 12.2) and both CZ layers are empty. Any other
    Clifford circuit goes through the graph-like reduction of Sec. 15.2-16.1.
    """
    if all(g[0] == "CX" for g in circ):
        return NormalForm(
            n=n,
            h_in=[False] * n,
            phase_in=[Fraction(0)] * n,
            gamma_in=np.zeros((n, n), dtype=np.uint8),
            m=f2.parity_matrix([g[1:] for g in circ], n),
            gamma_out=np.zeros((n, n), dtype=np.uint8),
            phase_out=[Fraction(0)] * n,
            h_out=[True] * n,  # cancels the Hadamard layer of the normal form
        )

    g = to_pyzx(circ, n).to_graph()
    zx.simplify.full_reduce(g, quiet=True)
    g.normalize()

    inputs = list(g.inputs())
    outputs = list(g.outputs())
    v_in = [next(iter(g.neighbors(i))) for i in inputs]
    v_out = [next(iter(g.neighbors(o))) for o in outputs]
    spiders = set(g.vertices()) - set(inputs) - set(outputs)
    if len(set(v_in)) != n or len(set(v_out)) != n or set(v_in) & set(v_out) or spiders != set(v_in) | set(v_out):
        raise RuntimeError("diagram is not in the expected normal form")
    for v in spiders:
        if (Fraction(g.phase(v)) * 2).denominator != 1:
            raise ValueError("circuit is not Clifford")

    def adjacency(vs, ws):
        return np.array([[1 if (v != w and g.connected(v, w)) else 0 for w in ws] for v in vs], dtype=np.uint8)

    return NormalForm(
        n=n,
        h_in=[g.edge_type(g.edge(inputs[q], v_in[q])) == EdgeType.HADAMARD for q in range(n)],
        phase_in=[Fraction(g.phase(v)) for v in v_in],
        gamma_in=adjacency(v_in, v_in),
        m=adjacency(v_out, v_in),
        gamma_out=adjacency(v_out, v_out),
        phase_out=[Fraction(g.phase(v)) for v in v_out],
        h_out=[g.edge_type(g.edge(v_out[q], outputs[q])) == EdgeType.HADAMARD for q in range(n)],
    )


# --------------------------------------------------------------------------- Steps 2-4


@dataclass
class Layer:
    """One CNOT layer L_l, with its reduction M' = P M Q (Step 4)."""

    m: np.ndarray  # parity matrix (time order: rows outputs, columns inputs)
    reduced: np.ndarray  # M'
    before: list[tuple[int, int]] = field(default_factory=list)  # local CNOTs for Q^{-1}
    after: list[tuple[int, int]] = field(default_factory=list)  # local CNOTs for P^{-1}

    def crossing_wires(self, alice: set[int]) -> list[tuple[int, int]]:
        """(output, input) pairs of M' that join Alice and Bob."""
        n = self.reduced.shape[0]
        return [
            (i, j)
            for i in range(n)
            for j in range(n)
            if self.reduced[i, j] and ((i in alice) != (j in alice))
        ]


@dataclass
class SplitResult:
    n: int
    alice: set[int]
    nf: NormalForm
    local_cz_in: list[tuple[int, int]]
    local_cz_out: list[tuple[int, int]]
    layers: list[Layer]  # L0, L1, L2

    @property
    def bob(self) -> list[int]:
        return [q for q in range(self.n) if q not in self.alice]

    @property
    def k(self) -> int:
        """Number of crossing wires, i.e. Bell states used by Step 5."""
        return sum(len(layer.crossing_wires(self.alice)) for layer in self.layers)

    def k_per_layer(self) -> list[int]:
        return [len(layer.crossing_wires(self.alice)) for layer in self.layers]

    def circuit(self) -> Circuit:
        """Undistributed circuit from the output of Steps 1-4 (for checking)."""
        n, nf = self.n, self.nf
        hb = [("H", q) for q in self.bob]

        def layer_gates(layer: Layer) -> Circuit:
            return (
                [("CX", c, t) for c, t in layer.before]
                + [("CX", c, t) for c, t in f2.cnot_synthesis(layer.reduced)]
                + [("CX", c, t) for c, t in layer.after]
            )

        c: Circuit = [("H", q) for q in range(n) if nf.h_in[q]]
        for q in range(n):
            c += phase_gates(q, nf.phase_in[q])
        c += [("CZ", a, b) for a, b in self.local_cz_in]
        c += hb + layer_gates(self.layers[0]) + hb
        c += layer_gates(self.layers[1])
        c += [("H", q) for q in range(n)]
        c += [("CZ", a, b) for a, b in self.local_cz_out]
        c += hb + layer_gates(self.layers[2]) + hb
        for q in range(n):
            c += phase_gates(q, nf.phase_out[q])
        c += [("H", q) for q in range(n) if nf.h_out[q]]
        return c


def _crossing_cz_layer(gamma: np.ndarray, alice: set[int]):
    """Step 2: split a CZ layer into local CZs and a CNOT layer from Alice to Bob."""
    n = gamma.shape[0]
    local, m = [], np.eye(n, dtype=np.uint8)
    for a in range(n):
        for b in range(a + 1, n):
            if not gamma[a, b]:
                continue
            if (a in alice) == (b in alice):
                local.append((a, b))
            else:
                ctrl, tgt = (a, b) if a in alice else (b, a)
                m[tgt, ctrl] ^= 1  # CNOT from Alice's ctrl to Bob's tgt
    return local, m


def reduce_layer(m: np.ndarray, alice: set[int]) -> Layer:
    """Step 4 for one layer: Smith normal form of the blocks M_AB and M_BA."""
    n = m.shape[0]
    a_idx = [q for q in range(n) if q in alice]
    b_idx = [q for q in range(n) if q not in alice]
    row_ops, col_ops = [], []
    for rows, cols in ((a_idx, b_idx), (b_idx, a_idx)):  # M_AB, then M_BA
        if not rows or not cols:
            continue
        r_ops, c_ops, _, _ = f2.smith_form(m[np.ix_(rows, cols)])
        row_ops += [(rows[i], rows[j]) for i, j in r_ops]
        col_ops += [(cols[i], cols[j]) for i, j in c_ops]
    reduced = f2.apply_col_ops(f2.apply_row_ops(m, row_ops), col_ops)
    # column op (i, j) adds column i to column j: CNOT from qubit j to qubit i on the inputs
    before = [(j, i) for i, j in col_ops]
    # row op (i, j) adds row i to row j: CNOT from qubit i to qubit j on the outputs, in reverse order
    after = [(i, j) for i, j in reversed(row_ops)]
    return Layer(m=f2.f2(m), reduced=reduced, before=before, after=after)


def split(circ: Circuit, n: int, alice) -> SplitResult:
    """Run Steps 1-4 of the routine for the split given by Alice's qubits."""
    alice = set(alice)
    nf = normal_form(circ, n)
    local_in, m0 = _crossing_cz_layer(nf.gamma_in, alice)
    local_out, m2 = _crossing_cz_layer(nf.gamma_out, alice)
    layers = [reduce_layer(m, alice) for m in (m0, nf.m, m2)]
    return SplitResult(n=n, alice=alice, nf=nf, local_cz_in=local_in, local_cz_out=local_out, layers=layers)
