"""The lower bound rank S^{BA} on the number of Bell states for a Clifford unitary."""

from __future__ import annotations

import numpy as np
import stim

from . import f2


def lower_bound(t: stim.Tableau, alice) -> int:
    """rank of the block of the symplectic matrix from Alice's inputs to Bob's outputs.

    For a Clifford unitary U this equals log2 of the operator Schmidt rank
    between Alice and Bob, a lower bound on the number of Bell states of any
    exact protocol (Matsui et al., Lemma 8).
    """
    n = len(t)
    alice = sorted(set(alice))
    bob = [q for q in range(n) if q not in set(alice)]
    cols = []
    for a in alice:
        for image in (t.x_output(a), t.z_output(a)):
            xs, zs = image.to_numpy()
            cols.append(np.concatenate([xs[bob], zs[bob]]).astype(np.uint8))
    if not cols or not bob:
        return 0
    return f2.rank(np.array(cols).T)
