"""Benchmarks for the routine.

E1  correctness: for random Clifford and CNOT circuits, check that Steps 1-4
    give a circuit equal to C, that every added CNOT is local, and that the full
    protocol of Step 5 (Bell states, measurements, feed-forward) implements C
    exactly for random measurement outcomes, using k Bell states.
E2  CNOT circuits: compare k with the lower bound rank S^{BA}.
E3  crossing wires k versus the number of crossing gates in C, as the number of
    gates grows (n = 12, Alice holds 6 qubits).

Usage:  python experiments/run_benchmarks.py [--out results] [--seed 2026]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clifford_split import (  # noqa: E402
    build_protocol,
    crossing_gates,
    implements,
    lower_bound,
    random_clifford_circuit,
    random_cnot_circuit,
    split,
    tableau,
)

FAMILIES = {"clifford": random_clifford_circuit, "cnot": random_cnot_circuit}


def evaluate(circ, n, alice, verify: bool, seeds=(0, 1, 2)) -> dict:
    t = tableau(circ, n)
    res = split(circ, n, alice)
    row = {
        "k": res.k,
        "k_L0": res.k_per_layer()[0],
        "k_L1": res.k_per_layer()[1],
        "k_L2": res.k_per_layer()[2],
        "lower_bound": lower_bound(t, alice),
        "crossing_gates": crossing_gates(circ, alice),
    }
    if verify:
        p = build_protocol(res)
        row["steps1to4_equal"] = int(tableau(res.circuit(), n) == t)
        row["added_cnots_local"] = int(
            all((c in alice) == (q in alice) for layer in res.layers for c, q in layer.before + layer.after)
        )
        row["only_bell_states_nonlocal"] = int(not p.nonlocal_gates())
        row["bell_states_equal_k"] = int(p.bell_states == res.k)
        row["protocol_implements_C"] = int(all(implements(p, t, seed=s) for s in seeds))
    return row


def splits(n: int, rng: np.random.Generator):
    yield "balanced", set(range(n // 2))
    yield "one_qubit", {0}
    a = int(rng.integers(1, n))
    yield "random", set(rng.choice(n, size=a, replace=False).tolist())


def run_e1(out: str, rng: np.random.Generator) -> None:
    rows = []
    for family, gen in FAMILIES.items():
        for n in (4, 8, 12, 16, 20):
            for gates in (10, 50, 200, 500):
                for _ in range(10):
                    circ = gen(n, gates, rng)
                    for kind, alice in splits(n, rng):
                        row = {"family": family, "n": n, "gates": gates, "split": kind, "a": len(alice)}
                        row.update(evaluate(circ, n, alice, verify=True))
                        rows.append(row)
    write(os.path.join(out, "e1_e2_correctness.csv"), rows)


def run_e3(out: str, rng: np.random.Generator) -> None:
    rows = []
    n, alice = 12, set(range(6))
    for family, gen in FAMILIES.items():
        for gates in (10, 20, 50, 100, 200, 500, 1000):
            for rep in range(50):
                circ = gen(n, gates, rng)
                row = {"family": family, "n": n, "a": len(alice), "gates": gates, "rep": rep}
                row.update(evaluate(circ, n, alice, verify=False))
                rows.append(row)
    write(os.path.join(out, "e3_crossing_vs_gates.csv"), rows)


def write(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    run_e1(args.out, rng)
    run_e3(args.out, rng)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
