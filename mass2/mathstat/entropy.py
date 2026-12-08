r"""
entropy.py

Estimates of the distribution entropy computed using kernel-density estimates
of the distribution.

* `laplace_entropy(x, w=1.0)` - Compute the entropy H(p) of data set `x` where the
kernel used to estimate p from x is the Laplace kernel k(x) \propto exp(-abs(x-x0)/w).
* `laplace_cross_entropy(x, y, w=1.0)` - Compute the cross entropy of q from p,
where q and p are the kernel-density estimates taken from data set
`y` and data set `x`, and where the kernel is the Laplace kernel.
* `KL_divergence(x, y, w=1.0)` - Compute the Kullback-Leibler Divergence
of data set `y` from `x`, where the kernel is the Laplace kernel.

The K-L divergence of Q(x) from P(x) is defined as the integral over the full
x domain of P(x) log[P(x)/Q(x)].

This equals the cross-entropy H(P,Q) - H(P). Note that cross-entropy and K-L divergence
are not symmetric with respect to reversal of `x` and `y`.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy as sp
from numba import njit

# We now need to fix a datatype for our arrays. I've used the variable
# DTYPE for this, which is assigned to the usual NumPy runtime
# type info object.
DTYPE = np.float64


def laplace_entropy(x_in: ArrayLike, w: float = 1.0, approx_mode: str = "size") -> float:
    """Compute the entropy of data set `x` where the kernel is the Laplace kernel,
    $k(x) \\propto$ exp(-abs(x-x0)/w).

    Parameters
    ----------
    x_in : ArrayLike
        The vector of data of which we want the entropy.
    w : float, optional
        The width (exponential scale length) of the Laplace distribution
            to be used in kernel-density estimation, by default 1.0
    approx_mode : str, optional
        How to balance execution speed and accuracy, by default "size"
        The `approx_mode` can be one of:
        ``exact``  The exact integral is computed (can take ~0.25 sec per 10^6 values).
        ``approx`` The integral is approximated by histogramming the data, smoothing
                that, and using Simpson's rule on the PDF samples that result.
        ``size``   Uses "approx" if len(x)>200000, or "exact" otherwise.

    Returns
    -------
    float
        The Laplace-kernel entropy.

    Raises
    ------
    ValueError
        If the input array `x` has no values, or `w` is not positive.
    """
    x_in = np.asarray(x_in)
    N = len(x_in)
    if N == 0:
        raise ValueError("laplace_entropy(x) needs at least 1 element in `x`.")
    if w <= 0.0:
        raise ValueError("laplace_entropy(x, w) needs `w>0`.")
    x = np.asarray(x_in, dtype=DTYPE)

    if approx_mode == "size":
        if N <= 200000:
            approx_mode = "exact"
        else:
            approx_mode = "approx"
    if approx_mode.startswith("exact"):
        return laplace_entropy_array(x, w)
    else:
        return laplace_entropy_approx(x, w)


@njit
def laplace_entropy_array(x: ArrayLike, w: float = 1.0) -> float:
    """Compute the entropy of data set `x` where the kernel is the Laplace kernel,
    $k(x) \\propto$ exp(-abs(x-x0)/w).

    Parameters
    ----------
    x : ArrayLike
        The vector of data of which we want the entropy.
    w : float, optional
        The width (exponential scale length) of the Laplace distribution
            to be used in kernel-density estimation, by default 1.0
    Returns
    -------
    float
        The exact Laplace-kernel entropy, regardless of the input array size.
    """
    x = np.asarray(x)
    N = len(x)
    c = np.zeros(N, dtype=DTYPE)
    d = np.zeros(N, dtype=DTYPE)
    y = np.sort(x) / w

    e = np.exp(-np.diff(y))
    stepsize = 1.0 / (2 * w * N)
    c[0] = stepsize
    for i in range(1, N):
        c[i] = e[i - 1] * c[i - 1] + stepsize
    d[N - 1] = stepsize
    for i in range(N - 2, -1, -1):
        d[i] = e[i] * d[i + 1] + stepsize

    H = w * d[0] * (1 - np.log(d[0])) + w * c[N - 1] * (1 - np.log(c[N - 1]))
    for i in range(N - 1):
        dp = d[i + 1] * e[i]
        r1 = c[i] / d[i + 1]
        e2 = np.sqrt(e[i])
        if e2 > 0.0:
            H += 4 * w * np.sqrt(c[i] * dp) * np.atan((e2 - 1.0 / e2) * r1**0.5 / (r1 + 1.0))
        H += w * (dp - c[i]) * (np.log(c[i] + dp) - 1)
        A, B = d[i + 1], c[i] * e[i]
        H -= w * (A - B) * (np.log(A + B) - 1)
    return H


def laplace_entropy_approx(x: ArrayLike, w: float = 1.0) -> float:
    """Approximage the entropy of data set `x` with a binned histogram and the Laplace-distribution
    kernel-density estimator of the probability distribtion.

    Parameters
    ----------
    x : ArrayLike
        The vector of data of which we want the entropy.
    w : float, optional
        The width (exponential scale length) of the Laplace distribution
            to be used in kernel-density estimation, by default 1.0
    Returns
    -------
    float
        The approximate Laplace-kernel entropy.
    """
    EXTEND_DATA = 5 * w
    BINS_PER_W = 20
    KERNEL_WIDTH_IN_WS = 15.0

    x = np.asarray(x)
    xmin = np.min(x) - EXTEND_DATA
    xmax = np.max(x) + EXTEND_DATA
    nbins = int(0.5 + (xmax - xmin) * BINS_PER_W / w)
    c, b = np.histogram(x, nbins, (xmin, xmax))
    db = b[1] - b[0]
    nx = int(0.5 + KERNEL_WIDTH_IN_WS * w / db)

    kernel = np.zeros(2 * nx + 1)
    for i in range(2 * nx + 1):
        kx = (i - nx) * db
        kernel[i] = np.exp(-np.abs(kx / w))

    # kde = unnormalized kernel-density estimator.
    kde = sp.signal.fftconvolve(c, kernel, mode="full")[nx:-nx]
    minkern = np.min(kernel)
    kde[kde < minkern] = minkern

    # p = normalized probability distribution.
    norm = 1.0 / sp.integrate.simpson(kde, dx=db)
    p = kde * norm
    return -sp.integrate.simpson(p * np.log(p), dx=db)


def _merge_orderedlists(x1_in: ArrayLike, x2_in: ArrayLike) -> tuple[NDArray, NDArray]:
    """Merge two lists that are assumed to be sorted (in ascending order).
    Behavior is undefined if either `x1` or `x2` is not sorted.

    Parameters
    ----------
    x1_in : ArrayLike
        One sorted input list
    x2_in : ArrayLike
        The other sorted input list

    Returns
    -------
    tuple[NDArray, NDArray]
        `(x, wasfirst)`, where `x` is an array that contains all the values
    from `x1` and `x2` in sorted order, and where `wasfirst` is a boolean array
    whose values are True if and only if the corresponding value of `x` was
    found in the `x1` input.


    Raises
    ------
    ValueError
        If both lists are empty
    """

    x1 = np.asarray(x1_in, dtype=DTYPE)
    x2 = np.asarray(x2_in, dtype=DTYPE)
    N1 = len(x1)
    N2 = len(x2)
    if N2 == 0:
        if N1 == 0:
            raise ValueError("_merge_orderedlists(x,y) requires at least one list of positive length.")
        return x1, np.ones(N1, dtype=bool)
    elif N1 == 0:
        return x2, np.zeros(N2, dtype=bool)

    out = np.zeros(N1 + N2, dtype=DTYPE)
    wasfirst = np.zeros(N1 + N2, dtype=bool)
    _merge_orderedlists_arrays(out, wasfirst, x1, x2)
    return out, wasfirst


@njit
def _merge_orderedlists_arrays(out: NDArray, wasfirst: NDArray, x1: ArrayLike, x2: ArrayLike) -> None:
    """Merge two lists that are assumed to be sorted (in ascending order).
    Behavior is undefined if either `x1` or `x2` is not sorted.

    Parameters
    ----------
    out : NDArray
        The merged list
    wasfirst : NDArray
        boolean array whose values are True if and only if the corresponding value of `x` was
        found in the `x1` input.
    x1 : ArrayLike
        One sorted input list
    x2 : ArrayLike
        The other sorted input list
    """
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    N1 = len(x1)
    N2 = len(x2)
    i = j = k = 0
    while True:
        if x1[i] < x2[j]:
            out[k] = x1[i]
            wasfirst[k] = True
            k += 1
            i += 1
            if i >= N1:
                out[k:] = x2[j:]
                wasfirst[k:] = False
                return
        else:
            out[k] = x2[j]
            wasfirst[k] = False
            k += 1
            j += 1
            if j >= N2:
                out[k:] = x1[i:]
                wasfirst[k:] = True
                return


def laplace_KL_divergence(x: ArrayLike, y: ArrayLike, w: float = 1.0, approx_mode: str = "size") -> float:
    r"""Compute the Kullback-Leibler divergence of data set `y` from data set `x`.

    Use kernel-density estimation, where the kernel is the Laplace kernel
    k(x) \propto exp(-abs(x-x0)/w).

    The `approx_mode` can be one of:
    ``exact``  The exact integral is computed (can take ~0.25 sec per 10^6 values).
    ``approx`` The integral is approximated by histogramming the data, smoothing
               that, and using Simpson's rule on the PDF samples that result.
    ``size``   Uses "approx" if len(x)+len(y)>200000, or "exact" otherwise.
    """
    if approx_mode == "size":
        approx_mode = "exact" if np.size(x) + np.size(y) <= 200000 else "approx"
    return laplace_cross_entropy(x, y, w, approx_mode=approx_mode) - laplace_entropy(x, w, approx_mode=approx_mode)


def laplace_cross_entropy(x: ArrayLike, y: ArrayLike, w: float = 1.0, approx_mode: str = "size") -> float:
    r"""`laplace_cross_entropy(x, y, w: float = 1.0, approx_mode="size")`

    Compute the cross-entropy of data set `x` from data set `y`, where the
    kernel for x is the Laplace kernel k(x) \propto exp(-abs(x-x0)/w).

    The kernel for the y data is the piecewise-constant (top-hat) kernel. We choose this
    because a Laplace kernel for y led to possible divergences when the y-distribtion q
    is exceedingly small, but the x-distribution p nevertheless is non-zero because of a
    random x-value lying far from any random y-values. The constant kernel is given a
    non-zero floor value, so that q is never so small as to make any x-value impossible.

    Args:
        x (array): One vector of data.
        y (array): The other vector of data.
        w (double): The width (exponential scale length) of the Laplace distribution
            to be used in kernel-density estimation.
        approx_mode (string): How to balance execution speed and accuracy
            (default "size").

    The `approx_mode` can be one of:
    ``exact``  The exact integral is computed (can take ~0.25 sec per 10^6 values).
    ``approx`` The integral is approximated by histogramming the data, smoothing
               that, and using Simpson's rule on the PDF samples that result.
    ``size``   Uses "approx" if len(x)+len(y)>200000, or "exact" otherwise.
    """
    if w <= 0.0:
        raise ValueError("laplace_cross_entropy(x, y, w) needs `w>0`.")
    x = np.asarray(x)
    y = np.asarray(y)
    Nx = len(x)
    Ny = len(y)
    if Nx == 0 or Ny == 0:
        raise ValueError("laplace_cross_entropy(x, y) needs at least 1 element apiece in `x` and `y`.")

    if approx_mode == "size":
        if Nx + Ny <= 200000:
            approx_mode = "exact"
        else:
            approx_mode = "approx"
    if approx_mode.startswith("exact"):
        xsorted = np.asarray(np.sort(x) / w, dtype=DTYPE)
        ysorted = np.asarray(np.sort(y) / w, dtype=DTYPE)
        return laplace_cross_entropy_arrays(xsorted, ysorted) + np.log(w)
    else:
        return laplace_cross_entropy_approx(np.asarray(x, dtype=DTYPE), np.asarray(y, dtype=DTYPE), w)


def laplace_cross_entropy_arrays(x: ArrayLike, y: ArrayLike) -> float:  # noqa: PLR0914
    """Compute the cross-entropy H(P, Q) between two empirical distributions P and Q,
    where P is estimated from data `x` using a Laplace kernel, and Q is estimated
    from data `y` using a piecewise-constant (top-hat) kernel.

    This function assumes both `x` and `y` are sorted and scaled by the kernel width.
    The cross-entropy is computed exactly by integrating over all points where the
    estimated densities change due to the presence of data points in `x` or `y`.

    Parameters
    ----------
    x : ArrayLike
        Sorted array of data points for the P distribution, scaled by kernel width.
    y : ArrayLike
        Sorted array of data points for the Q distribution, scaled by kernel width.

    Returns
    -------
    float
        The exact cross-entropy H(P, Q) between the two distributions.

    Notes
    -----
    - The Laplace kernel is defined as k(x) ∝ exp(-abs(x-x0)/w).
    - The Q distribution uses a top-hat kernel with a nonzero floor to avoid divergences.
    - This function is intended for internal use; see `laplace_cross_entropy` for the public API.
    """
    # List of all places where q(u) increases or decreases because of a y-point.
    Qstepwidth = 2 * np.sqrt(6)
    ynodes, qstep_is_up = _merge_orderedlists(y - 0.5 * Qstepwidth, y + 0.5 * Qstepwidth)

    # List of all places where p(u) or q(u) changes because of an x- a y-point.
    nodes, isx = _merge_orderedlists(x, ynodes)

    x = np.asarray(x)
    y = np.asarray(y)
    Nx = len(x)
    Ny = len(y)
    N = Nx + Ny * 2

    # Pretend q(u) is never lower than this value, and spread this probability across
    # the range 10 less than the lowest to 10 more than the highest node.
    Qmin_sum = 1.0 / np.sqrt(Ny + 3)
    Qmin = Qmin_sum / (nodes[-1] + 10 - (nodes[0] - 10))
    Qstep = (1.0 - Qmin_sum) / (Ny * Qstepwidth)

    # Initialize the vectors decayfactor, c, and d.
    decayfactor = np.zeros(N, dtype=DTYPE)
    for i in range(1, N):
        decayfactor[i] = np.exp(nodes[i - 1] - nodes[i])

    # c requires a left-right pass over all nodes.
    c = np.zeros(N, dtype=DTYPE)
    stepX = 1.0 / (2 * Nx)
    j = 0
    if isx[0]:
        c[0] = stepX
    else:
        j = 1
    for i in range(1, N):
        factor = decayfactor[i]
        c[i] = factor * c[i - 1]
        if isx[i]:
            c[i] += stepX

    # d requires a right-left pass over all nodes.
    d = np.zeros(N, dtype=DTYPE)
    if isx[N - 1]:
        d[N - 1] = stepX
    for i in range(N - 2, -1, -1):
        factor = decayfactor[i + 1]
        d[i] = factor * d[i + 1]
        if isx[i]:
            d[i] += stepX

    # Now a left-right pass over all nodes to compute the H integral.
    net_up_qsteps = 0
    if not isx[0]:
        net_up_qsteps = 1

    H = -d[0] * np.log(Qmin)  # H due to the open first interval [-inf, nodes[0]]
    for i in range(1, N):
        factor = decayfactor[i]
        q = Qmin + Qstep * net_up_qsteps
        H -= (c[i - 1] + d[i]) * (1 - factor) * np.log(q)

        if not isx[i]:
            if qstep_is_up[j]:
                net_up_qsteps += 1
            else:
                net_up_qsteps -= 1
            j += 1
    H -= c[-1] * np.log(Qmin)  # H due to the open last interval [nodes[-1], +inf]
    return H


def laplace_cross_entropy_approx(x: ArrayLike, y: ArrayLike, w: float = 1.0) -> float:  # noqa: PLR0914
    """
    Approximate the cross-entropy H(P, Q) between two empirical distributions P and Q,
    where P is estimated from data `x` using a Laplace kernel and Q from data `y` using
    the top-hat kernel with a floor of `laplace_cross_entropy_arrays`, on binned histograms.

    This method uses histograms and convolution with these kernels to estimate the
    probability distributions, then computes the cross-entropy using numerical integration.

    Parameters
    ----------
    x : ArrayLike
        Data points for the P distribution.
    y : ArrayLike
        Data points for the Q distribution.
    w : float, optional
        The width (exponential scale length) of the Laplace kernel, by default 1.0.

    Returns
    -------
    float
        The approximate cross-entropy H(P, Q) between the two distributions.

    Notes
    -----
    - This is an approximate method, suitable for large data sets.
    - The Laplace kernel is defined as k(x) ∝ exp(-abs(x-x0)/w).
    - Uses Simpson's rule for numerical integration.
    """
    EXTEND_DATA = 5 * w
    BINS_PER_W = 20
    KERNEL_WIDTH_IN_WS = 15.0

    x = np.asarray(x)
    y = np.asarray(y)
    xmin = min(np.min(x), np.min(y)) - EXTEND_DATA
    xmax = max(np.max(x), np.max(y)) + EXTEND_DATA
    nbins = int(0.5 + (xmax - xmin) * BINS_PER_W / w)
    cx, b = np.histogram(x, nbins, (xmin, xmax))
    cy, b = np.histogram(y, nbins, (xmin, xmax))
    db = b[1] - b[0]
    nx = int(0.5 + KERNEL_WIDTH_IN_WS * w / db)

    kernel = np.zeros(2 * nx + 1)
    for i in range(2 * nx + 1):
        kx = (i - nx) * db
        kernel[i] = np.exp(-abs(kx / w))

    # kde = unnormalized kernel-density estimator.
    kde = sp.signal.fftconvolve(cx, kernel, mode="full")[nx:-nx]
    min_k = np.min(kernel)
    kde[kde < min_k] = min_k

    # p = normalized probability distribution.
    norm = 1.0 / sp.integrate.simpson(kde, dx=db)
    p = kde * norm

    halfwidth = np.sqrt(6) * w
    ny = int(0.5 + halfwidth / db)
    tophat = np.ones(2 * ny + 1)
    kde = sp.signal.fftconvolve(cy, tophat, mode="full")[ny:-ny]
    Qmin_sum = 1.0 / np.sqrt(len(y) + 3)
    qrange = max(np.max(x), np.max(y) + halfwidth) - min(np.min(x), np.min(y) - halfwidth) + 20 * w
    q = Qmin_sum / qrange + (1.0 - Qmin_sum) * kde / (len(y) * tophat.sum() * db)
    return -sp.integrate.simpson(p * np.log(q), dx=db)
