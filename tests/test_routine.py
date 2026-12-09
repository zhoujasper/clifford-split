import numpy as np
import pytest

from clifford_split import (
    build_protocol,
    crossing_gates,
    implements,
    lower_bound,
    random_clifford_circuit,
    random_cnot_circuit,
    split,
    tableau,
)
from clifford_split import f2
from clifford_split.routine import normal_form


def random_split(n, rng):
    a = int(rng.integers(1, n))
    return set(rng.choice(n, size=a, replace=False).tolist())


def test_smith_form():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.integers(0, 2, size=(rng.integers(1, 7), rng.integers(1, 7)))
        r_ops, c_ops, r, red = f2.smith_form(x)
        assert r == f2.rank(x)
        assert np.array_equal(f2.apply_col_ops(f2.apply_row_ops(x, r_ops), c_ops), red)
        expected = np.zeros_like(red)
        expected[np.arange(r), np.arange(r)] = 1
        assert np.array_equal(red, expected)


def test_cnot_synthesis():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(1, 8))
        m = f2.parity_matrix([tuple(rng.choice(n, 2, replace=False)) for _ in range(20)] if n > 1 else [], n)
        assert np.array_equal(f2.parity_matrix(f2.cnot_synthesis(m), n), m)


@pytest.mark.parametrize("family", ["clifford", "cnot"])
def test_routine_is_correct(family):
    rng = np.random.default_rng(2)
    gen = random_clifford_circuit if family == "clifford" else random_cnot_circuit
    for _ in range(60):
        n = int(rng.integers(2, 8))
        circ = gen(n, int(rng.integers(1, 60)), rng)
        alice = random_split(n, rng)
        t = tableau(circ, n)
        assert tableau(normal_form(circ, n).circuit(), n) == t
        res = split(circ, n, alice)
        assert tableau(res.circuit(), n) == t
        for layer in res.layers:  # every added CNOT stays inside one machine
            assert all((c in alice) == (q in alice) for c, q in layer.before + layer.after)
        p = build_protocol(res)
        assert not p.nonlocal_gates()
        assert p.bell_states == res.k
        assert all(implements(p, t, seed=s) for s in range(3))
        lb = lower_bound(t, alice)
        assert res.k >= lb
        if family == "cnot":
            assert res.k == lb


def test_check_detects_wrong_protocol():
    rng = np.random.default_rng(3)
    n = 4
    circ = random_clifford_circuit(n, 30, rng)
    other = circ + [("CX", 0, 3)]
    res = split(circ, n, {0, 1})
    assert not implements(build_protocol(res), tableau(other, n), seed=0)


def test_swap_uses_two_bell_states():
    swap = [("CX", 0, 1), ("CX", 1, 0), ("CX", 0, 1)]
    res = split(swap, 2, {0})
    assert crossing_gates(swap, {0}) == 3
    assert res.k == 2 == lower_bound(tableau(swap, 2), {0})
