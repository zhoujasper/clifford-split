"""Print the summary tables of the benchmarks from the CSV files in results/."""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(__file__)


def load(path):
    with open(path) as f:
        return [{k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in row.items()} for row in csv.DictReader(f)]


def main(results: str) -> None:
    e1 = load(os.path.join(results, "e1_e2_correctness.csv"))
    checks = [
        "steps1to4_equal",
        "added_cnots_local",
        "only_bell_states_nonlocal",
        "bell_states_equal_k",
        "protocol_implements_C",
    ]
    print("E1: correctness")
    for fam in ("clifford", "cnot"):
        rows = [r for r in e1 if r["family"] == fam]
        passed = sum(all(r[c] for c in checks) for r in rows)
        print(f"  {fam:8s} {passed}/{len(rows)} instances pass every check")

    print("E2: k versus the lower bound rank S^BA")
    for fam in ("cnot", "clifford"):
        rows = [r for r in e1 if r["family"] == fam]
        eq = sum(r["k"] == r["lower_bound"] for r in rows)
        gap = [r["k"] - r["lower_bound"] for r in rows]
        print(f"  {fam:8s} k = LB in {eq}/{len(rows)}; mean gap {sum(gap) / len(gap):.2f}, max gap {max(gap)}")

    e3 = load(os.path.join(results, "e3_crossing_vs_gates.csv"))
    print("E3: crossing gates in C versus k (n = 12, Alice holds 6 qubits; mean over circuits)")
    groups = defaultdict(list)
    for r in e3:
        groups[(r["family"], r["gates"])].append(r)
    for (fam, gates), rows in sorted(groups.items()):
        m = len(rows)
        naive = sum(r["crossing_gates"] for r in rows) / m
        k = sum(r["k"] for r in rows) / m
        lb = sum(r["lower_bound"] for r in rows) / m
        fewer = sum(r["k"] < r["crossing_gates"] for r in rows)
        print(f"  {fam:8s} gates {gates:5d}: crossing gates {naive:6.1f}, k {k:5.1f}, LB {lb:5.1f}, k < crossing gates in {fewer}/{m}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results"))
