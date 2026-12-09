"""gcss.py

Generalized column subset selection (GCSS) is the problem of selecting a small number of columns
from a "source" matrix A, such that their span optimally captures the columns of a "target" matrix B.

Specifically, we measure "optimal" by the Frobenius norm. Equivalently, we either maximize the norm
of B projected onto the span of the chosen columns, or minimize the norm of the residual (the kernel)
between B and the projected B.

The truly optimal choice is a combinatorically large problem. If there are l columns being chosen from n
columns in A, then only trying all n-choose-l possibilities will find the exact best set.

However, the obvious greedy algorithm can be used: select columns one at a time according to which would
improve the penalty function the most. Such a function is easy to implement inefficiently, but the paper
by Farahat et al (2013) at https://arxiv.org/abs/1312.6820/ shows a fast method that avoids computing
unneeded intermediate results. The function `gcss()` implements that method.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def gcss(A: ArrayLike, B: ArrayLike, ncol: int) -> NDArray:  # noqa: PLR0914
    """Greedy generalized column subset selection (GCSS).

    Choose the size-`ncol` subset of columns of `A`, such that their span optimally captures the columns of a
    "target" matrix B. Here "optimally" means that a projection of B onto the span of the chosen columns has
    the largest possible Frobenius norm (equivalently, that the difference between `B` and the projection has
    minimal norm).

    This function returns an approximation to the optimal GCSS solution, found by selecting one new column at a time,
    choosing whichever most improves the intermediate result. The algorithm for fast computation is that given by
    Farahat et al (2013) at https://arxiv.org/abs/1312.6820/

    Parameters
    ----------
    A : ArrayLike
        A source matrix of size (m, n), from which to select `ncol` of `n` columns
    B : ArrayLike
        A target matrix of size (m, r), which should be well-explained by the selected columns of the source.
    ncol : int
        How many columns to choose from the source. Require 1 <= ncol < n.

    Returns
    -------
    NDArray
        The indices of the selected columns
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    m, n = A.shape
    mb, r = B.shape
    assert m == mb, "A and B must have equal number of rows"
    assert ncol > 0, "Must select at least one column of A"
    assert ncol <= n, f"Must select no more than the number of columns in A, {n}"

    BtA = B.T @ A
    AtA = A.T @ A

    g = np.diag(AtA).copy()
    f = (BtA**2).sum(axis=0)

    chosen: list[int] = []
    omega = np.zeros((ncol, n), dtype=float)
    v = np.zeros((ncol, r), dtype=float)

    for iteration in range(ncol):
        # Tentatively choose to eliminate column p, the one with the biggest (f/g) ratio.
        # "Tentative" because we still have to check for numerical problems.
        denom = np.where(g > 0, g, 1.0)
        p = int(np.argmax(np.where(g > 0, f / denom, -np.inf)))
        delta = AtA[:, p].copy()
        gamma = BtA[:, p].copy()
        for k in range(iteration):
            delta -= omega[k, p] * omega[k]
            gamma -= omega[k, p] * v[k]

        # Test whether update rule is starting to fail: delta[p] should not be negative,
        # but in practice it gets so close as to cause numerical problems. Similarly, no surviving f should go negative.
        numerical_problems = (delta[p] <= AtA[p, p] * 1e-10) or np.any((f < 0) & np.isfinite(g))
        assert (p not in chosen) or numerical_problems
        if numerical_problems and not chosen:
            return np.arange(ncol)
        if numerical_problems:
            # Now that it is failing, we have to call gcss recursively with the chosen columns fully eliminated from
            # the source matrix and projected out of the data matrix. This might be inefficient, but I have no
            # better ideas on how to select further columns.
            retained = np.ones(n, dtype=bool)
            for c in chosen:
                retained[c] = False

            selected_col = A[:, ~retained]
            newA = A[:, retained] - selected_col @ np.linalg.lstsq(selected_col, A[:, retained])[0]
            newA[:, (newA**2).sum(axis=0) <= 1e-20 * (A[:, retained] ** 2).sum(axis=0)] = 0.0
            coef = np.linalg.lstsq(selected_col, B)[0]
            newB = B - selected_col @ coef
            subresult = gcss(newA, newB, ncol=ncol - len(chosen))

            # subresult numbers columns from the reduced set found in newA. We have to renumber
            # them according to the previous indices, which we compute in `idx_retained`.
            idx_retained = np.array([i for i in range(n) if retained[i]])
            sub_chosen = idx_retained[subresult]
            assert np.all([s not in chosen for s in sub_chosen])
            return np.sort(np.hstack((chosen, sub_chosen)))

        chosen.append(p)
        # Avoid divide-by-zero problems on next iteration, or accidentally choosing the same column twice.
        g[p] = np.inf

        rescaling = delta[p] ** -0.5
        omega[iteration] = delta * rescaling
        v[iteration] = gamma * rescaling

        Htv = v[iteration] @ BtA
        for rr in range(iteration):
            Htv -= (v[rr] @ v[iteration]) * omega[rr]
        f -= 2 * omega[iteration] * Htv
        f += (v[iteration] @ v[iteration]) * omega[iteration] ** 2
        g -= omega[iteration] ** 2

    return np.sort(chosen)


def css(A: ArrayLike, ncol: int) -> NDArray:
    """Greedy column subset selection (CSS).

    Choose the size-`ncol` subset of columns of `A`, such that their span optimally represents that matrix. Here
    "optimally" means that a projection of A onto the span of those columns has the largest possible Frobenius norm.

    This function returns an approximation to the optimal CSS solution, found by selecting one new column at a time,
    choosing whichever most improves the intermediate result. The algorithm for fast computation is that given by
    Farahat et al (2013) at https://arxiv.org/abs/1312.6820/

    TODO: this function currently calls `gcss(A, A, ncol)`. It is possible that such an approach performs
    redundant calculations. Consider rewriting rather than calling `gcss`.

    Parameters
    ----------
    A : ArrayLike
        A source matrix of size (m, n), from which to select `ncol` of `n` columns
    ncol : int
        How many columns to choose from the source. Require 1 <= ncol < n.

    Returns
    -------
    NDArray
        The indices of the selected columns
    """
    return gcss(A, A, ncol)
