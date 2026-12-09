# clifford-split

Split an *n*-qubit Clifford circuit between two machines, Alice and Bob, using
few shared Bell states. The routine works on the ZX-diagram of the circuit:

1. **Normal form.** Rewrite the circuit into the form
   LC – CZ – PNF – H – CZ – LC (local Cliffords, a CZ layer, a parity normal
   form, a Hadamard layer, a CZ layer, local Cliffords). A CNOT circuit is
   phase-free and reduces directly to its parity normal form; any other Clifford
   circuit goes through the graph-like reduction (computed with
   [PyZX](https://github.com/zxcalc/pyzx)).
2. **CZ to CNOT.** In each CZ layer, every CZ between Alice and Bob becomes a
   CNOT from Alice to Bob, conjugated by Hadamards on Bob's side. This gives
   three CNOT layers L0, L1 (the PNF) and L2.
3. **Fold.** Each layer is described by its parity matrix over F2.
4. **Gaussian elimination.** In every layer, the Alice–Bob blocks of the parity
   matrix are brought to Smith normal form by row and column additions that stay
   inside one machine; each addition is a local CNOT. Afterwards there are exactly
   k = rank M_AB + rank M_BA crossing wires.
5. **Crossing wire to Bell state.** Each crossing wire is implemented with one
   shared Bell state (teleportation), local gates, measurements and classical
   feed-forward.

## Install

```bash
python -m pip install -r requirements.txt
```

## Use

```python
from clifford_split import split, build_protocol, random_clifford_circuit, tableau, implements
import numpy as np

n = 6
circ = random_clifford_circuit(n, 100, np.random.default_rng(0))   # list of gates
res = split(circ, n, alice={0, 1, 2})                               # Steps 1-4
print("Bell states:", res.k, "per layer:", res.k_per_layer())

protocol = build_protocol(res)                                      # Step 5, as a stim circuit
print(protocol.to_stim())
assert implements(protocol, tableau(circ, n), seed=0)               # exact for random outcomes
```

A circuit is a list of gates `("H", q)`, `("S", q)`, `("SDG", q)`, `("Z", q)`,
`("CX", control, target)` and `("CZ", a, b)`.

## Tests and benchmarks

```bash
python -m pytest -q                              # unit tests
python experiments/run_benchmarks.py --out results
python experiments/summarize.py results          # summary tables, also in results/summary.txt
python experiments/make_figure.py results        # crossing wires versus circuit size
```

The benchmarks check, for random circuits with 4 to 20 qubits whose gates are drawn
uniformly from {H, S, CNOT} (Clifford) or are all CNOTs (CNOT):

* **correctness**: the output of Steps 1–4 equals the input circuit (as a stabilizer
  tableau), every added CNOT is local, and the full protocol of Step 5, simulated
  with Bell states, measurements and feed-forward, implements the circuit exactly
  for random measurement outcomes, using exactly k Bell states;
* **CNOT circuits**: k equals the lower bound rank S^{BA} on the number of Bell
  states (the log of the operator Schmidt rank);
* **crossing wires**: k compared with the number of two-qubit gates between Alice
  and Bob in the input circuit, as the circuit grows.

## Results

`experiments/summarize.py` writes the summary tables to `results/summary.txt`, and
`experiments/make_figure.py` draws `results/crossing_vs_gates.png`: the number of Bell
states needed with one Bell state per crossing gate, and by the routine, as the circuit grows.

![Bell states versus circuit size](results/crossing_vs_gates.png)

## Layout

```
clifford_split/
  f2.py         linear algebra over F2 (rank, inverse, Smith normal form, CNOT synthesis)
  circuits.py   circuit format, random circuits, conversion to PyZX and stim
  routine.py    Steps 1-4
  protocol.py   Step 5 and the end-to-end check
  bounds.py     lower bound rank S^{BA}
experiments/    benchmark, summary and figure scripts
tests/          unit tests
results/        benchmark output
```
