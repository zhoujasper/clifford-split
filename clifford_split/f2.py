"""Linear algebra over the two-element field F2.

Matrices are numpy arrays of 0/1 entries (dtype uint8). A row operation
``(i, j)`` means "add row i to row j", and a column operation ``(i, j)``
means "add column i to column j".
"""

from __future__ import annotations

import numpy as np


def f2(a) -> np.ndarray:
    """Return a copy of ``a`` as a 0/1 matrix of dtype uint8."""
    return (np.array(a, dtype=np.int64) & 1).astype(np.uint8)


def rank(a) -> int:
    """Rank of ``a`` over F2."""
    m = f2(a)
    if m.size == 0:
        return 0
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        pivots = np.nonzero(m[r:, c])[0]
        if len(pivots) == 0:
            continue
        p = r + pivots[0]
        if p != r:
            m[[r, p]] = m[[p, r]]
        for i in np.nonzero(m[:, c])[0]:
            if i != r:
                m[i] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def inverse(a) -> np.ndarray:
    """Inverse of a square matrix over F2 (raises ValueError if singular)."""
    m = f2(a)
    n = m.shape[0]
    aug = np.concatenate([m, np.eye(n, dtype=np.uint8)], axis=1)
    for c in range(n):
        pivots = np.nonzero(aug[c:, c])[0]
        if len(pivots) == 0:
            raise ValueError("matrix is singular over F2")
        p = c + pivots[0]
        if p != c:
            aug[[c, p]] = aug[[p, c]]
        for i in np.nonzero(aug[:, c])[0]:
            if i != c:
                aug[i] ^= aug[c]
    return aug[:, n:].copy()


def smith_form(x):
    """Bring ``x`` to the form [[I_r, 0], [0, 0]] using only row and column additions.

    Returns ``(row_ops, col_ops, r, reduced)``. Applying the row operations
    (from the left) and the column operations (from the right) to ``x``, each
    list in its given order, gives ``reduced``. A swap is written as three
    additions, so every operation corresponds to a single CNOT.
    """
    m = f2(x)
    rows, cols = m.shape
    row_ops: list[tuple[int, int]] = []
    col_ops: list[tuple[int, int]] = []

    def add_row(i: int, j: int) -> None:
        m[j] ^= m[i]
        row_ops.append((i, j))

    def add_col(i: int, j: int) -> None:
        m[:, j] ^= m[:, i]
        col_ops.append((i, j))

    p = 0
    while p < min(rows, cols):
        nonzero = np.argwhere(m[p:, p:])
        if len(nonzero) == 0:
            break
        i, j = (int(v) + p for v in nonzero[0])
        if i != p:  # swap rows p and i
            add_row(p, i)
            add_row(i, p)
            add_row(p, i)
        if j != p:  # swap columns p and j
            add_col(p, j)
            add_col(j, p)
            add_col(p, j)
        for t in np.nonzero(m[:, p])[0]:
            if t != p:
                add_row(p, int(t))
        for t in np.nonzero(m[p, :])[0]:
            if t != p:
                add_col(p, int(t))
        p += 1
    return row_ops, col_ops, p, m


def apply_row_ops(m, ops) -> np.ndarray:
    m = f2(m)
    for i, j in ops:
        m[j] ^= m[i]
    return m


def apply_col_ops(m, ops) -> np.ndarray:
    m = f2(m)
    for i, j in ops:
        m[:, j] ^= m[:, i]
    return m


def cnot_synthesis(m) -> list[tuple[int, int]]:
    """CNOTs (control, target), in time order, whose parity matrix is ``m``.

    Gaussian elimination writes E_k ... E_1 m = I with elementary row
    additions E_t, so m = E_1 ... E_k and the circuit applies E_k first.
    """
    m = f2(m)
    n = m.shape[0]
    ops: list[tuple[int, int]] = []
    for c in range(n):
        pivots = np.nonzero(m[c:, c])[0]
        if len(pivots) == 0:
            raise ValueError("matrix is singular over F2")
        p = c + int(pivots[0])
        if p != c:  # row c += row p makes the pivot 1
            m[c] ^= m[p]
            ops.append((p, c))
        for i in np.nonzero(m[:, c])[0]:
            if i != c:
                m[i] ^= m[c]
                ops.append((c, int(i)))
    # each row addition (i -> j) is the CNOT with control i and target j
    return list(reversed(ops))


def parity_matrix(cnots, n: int) -> np.ndarray:
    """Parity matrix of a list of CNOTs (control, target) acting on n qubits."""
    m = np.eye(n, dtype=np.uint8)
    for c, t in cnots:
        m[t] ^= m[c]
    return m
