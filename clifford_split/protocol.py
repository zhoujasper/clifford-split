"""Step 5: the distributed protocol, as a stim circuit with feed-forward.

Every qubit belongs to Alice or Bob. The only operations acting on both
machines are the preparations of the shared Bell states; everything else is
a local gate, a measurement, or a Pauli gate controlled by a measurement
outcome (classical communication).

A CNOT layer with reduced parity matrix M' is implemented in three rounds:
  copy     for each crossing wire (output i, input j), the owner of input j
           copies x_j onto a fresh qubit and teleports it to the owner of
           output i (one Bell state);
  compute  each machine applies a local CNOT circuit that writes its outputs
           y = M' x using its own inputs and the received copies;
  clean up the leftover qubits are measured in the X basis, and the outcomes
           only require Pauli Z corrections on the outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import stim

from . import f2
from .circuits import Circuit, phase_gates
from .routine import SplitResult


@dataclass
class Protocol:
    n: int
    owner: list[str] = field(default_factory=list)  # "A" or "B" for every qubit
    ops: list[tuple] = field(default_factory=list)  # (name, targets, tag)
    num_measurements: int = 0
    bell_states: int = 0

    def __post_init__(self):
        if not self.owner:
            self.owner = []

    def new_qubit(self, machine: str) -> int:
        self.owner.append(machine)
        return len(self.owner) - 1

    def gate(self, name: str, *qubits: int) -> None:
        self.ops.append((name, list(qubits), "gate"))

    def bell_state(self, a: int, b: int) -> None:
        self.ops.append(("H", [a], "bell"))
        self.ops.append(("CX", [a, b], "bell"))
        self.bell_states += 1

    def measure(self, basis: str, q: int) -> int:
        """Measure q in the Z or X basis; returns the index of the outcome."""
        self.ops.append(("M" if basis == "Z" else "MX", [q], "measure"))
        self.num_measurements += 1
        return self.num_measurements - 1

    def controlled_pauli(self, pauli: str, outcome: int, q: int) -> None:
        """Apply pauli ("X" or "Z") to q if measurement ``outcome`` was 1."""
        self.ops.append(("C" + pauli, [("rec", outcome), q], "feedforward"))

    def nonlocal_gates(self) -> list[tuple]:
        """Gates acting on both machines other than Bell state preparations."""
        bad = []
        for name, targets, tag in self.ops:
            if tag in ("gate",) and len(targets) == 2:
                if self.owner[targets[0]] != self.owner[targets[1]]:
                    bad.append((name, targets))
        return bad

    def to_stim(self, offset: int = 0) -> stim.Circuit:
        c = stim.Circuit()
        seen = 0
        for name, targets, tag in self.ops:
            if tag == "feedforward":
                (_, outcome), q = targets
                c.append(name, [stim.target_rec(outcome - seen), q + offset])
                continue
            c.append(name, [q + offset for q in targets])
            if tag == "measure":
                seen += 1
        return c


def _add_gates(p: Protocol, circ: Circuit) -> None:
    names = {"H": "H", "S": "S", "SDG": "S_DAG", "Z": "Z", "CX": "CX", "CZ": "CZ"}
    for g in circ:
        p.gate(names[g[0]], *g[1:])


def _distributed_cnot_layer(p: Protocol, mred: np.ndarray, machine: list[str]) -> None:
    n = mred.shape[0]
    crossings = [(i, j) for i in range(n) for j in range(n) if mred[i, j] and machine[i] != machine[j]]

    # round 1: copy and teleport x_j to the owner of output i
    copies: dict[str, list[tuple[int, int, int]]] = {"A": [], "B": []}  # (copy qubit, output i, input j)
    for i, j in crossings:
        sender, receiver = machine[j], machine[i]
        t = p.new_qubit(sender)
        e_s = p.new_qubit(sender)
        e_r = p.new_qubit(receiver)
        p.bell_state(e_s, e_r)
        p.gate("CX", j, t)  # local copy of x_j
        p.gate("CX", t, e_s)  # teleport t through the Bell state (e_s, e_r)
        p.gate("H", t)
        m_t = p.measure("Z", t)
        m_e = p.measure("Z", e_s)
        p.controlled_pauli("X", m_e, e_r)
        p.controlled_pauli("Z", m_t, e_r)
        copies[receiver].append((e_r, i, j))

    m_inv = f2.inverse(mred)
    leftovers: list[tuple[int, np.ndarray]] = []  # (register, the value it holds as a row vector in x)
    for x in ("A", "B"):
        own = [q for q in range(n) if machine[q] == x]
        regs = own + [c for c, _, _ in copies[x]]
        # value held by each register, as a linear function of the layer input x (row vectors)
        held = np.zeros((len(regs), n), dtype=np.uint8)
        for r, q in enumerate(own):
            held[r, q] = 1
        for r, (_, _, j) in enumerate(copies[x], start=len(own)):
            held[r, j] = 1
        # round 2: rows of the local map; output i needs M'[i, own] and its copies
        rows = np.zeros((len(regs), len(regs)), dtype=np.uint8)
        for r, i in enumerate(own):
            for s, q in enumerate(own):
                rows[r, s] = mred[i, q]
            for s, (_, i2, _) in enumerate(copies[x], start=len(own)):
                if i2 == i:
                    rows[r, s] = 1
        # complete to an invertible matrix with unit vectors
        filled = len(own)
        for s in range(len(regs)):
            if filled == len(regs):
                break
            trial = rows[: filled + 1].copy()
            trial[filled] = 0
            trial[filled, s] = 1
            if f2.rank(trial) == filled + 1:
                rows[filled] = trial[filled]
                filled += 1
        if f2.rank(rows) != len(regs):
            raise RuntimeError("local map is not invertible")
        for c, t in f2.cnot_synthesis(rows):
            p.gate("CX", regs[c], regs[t])
        values = (rows.astype(np.int64) @ held.astype(np.int64)) & 1
        leftovers += [(regs[r], values[r]) for r in range(len(own), len(regs))]

    # round 3 (after both machines have computed their outputs y = M' x):
    # a leftover register holds z = v . x = (v M'^{-1}) . y; measuring it in the
    # X basis with outcome b gives the phase (-1)^(b z), undone by Z gates on y
    for reg, v in leftovers:
        out = p.measure("X", reg)
        u = (v.astype(np.int64) @ m_inv.astype(np.int64)) & 1
        for q in np.nonzero(u)[0]:
            p.controlled_pauli("Z", out, int(q))


def build_protocol(res: SplitResult) -> Protocol:
    """The full protocol for C produced by Steps 1-5."""
    n, nf = res.n, res.nf
    machine = ["A" if q in res.alice else "B" for q in range(n)]
    p = Protocol(n=n, owner=list(machine))
    hb = [("H", q) for q in res.bob]

    def layer(l: int) -> None:
        lay = res.layers[l]
        _add_gates(p, [("CX", c, t) for c, t in lay.before])
        _distributed_cnot_layer(p, lay.reduced, machine)
        _add_gates(p, [("CX", c, t) for c, t in lay.after])

    pre: Circuit = [("H", q) for q in range(n) if nf.h_in[q]]
    for q in range(n):
        pre += phase_gates(q, nf.phase_in[q])
    pre += [("CZ", a, b) for a, b in res.local_cz_in]
    _add_gates(p, pre + hb)
    layer(0)
    _add_gates(p, hb)
    layer(1)
    _add_gates(p, [("H", q) for q in range(n)] + [("CZ", a, b) for a, b in res.local_cz_out] + hb)
    layer(2)
    post: Circuit = list(hb)
    for q in range(n):
        post += phase_gates(q, nf.phase_out[q])
    post += [("H", q) for q in range(n) if nf.h_out[q]]
    _add_gates(p, post)
    return p


def implements(p: Protocol, target: stim.Tableau, seed: int) -> bool:
    """Check that the protocol implements the Clifford ``target`` exactly.

    The system qubits are maximally entangled with n reference qubits; for
    random measurement outcomes, the final state must be stabilised by
    X_R (x) U X U^dag and Z_R (x) U Z U^dag for every qubit.
    """
    n = p.n
    total = len(p.owner)
    ref = list(range(total, total + n))
    sim = stim.TableauSimulator(seed=seed)
    prep = stim.Circuit()
    for q in range(n):
        prep.append("H", [ref[q]])
        prep.append("CX", [ref[q], q])
    sim.do(prep)
    sim.do(p.to_stim())
    for q in range(n):
        for pauli, image in (("X", target.x_output(q)), ("Z", target.z_output(q))):
            ps = stim.PauliString(total + n)
            ps[ref[q]] = pauli
            for s in range(n):
                ps[s] = image[s]
            ps.sign = image.sign
            if sim.peek_observable_expectation(ps) != 1:
                return False
    return True
