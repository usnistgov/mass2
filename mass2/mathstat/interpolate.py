"""
interpolate.py

Module mass2.mathstat.interpolate

Contains interpolations functions not readily available elsewhere.

CubicSpline - Perform an exact cubic spline through the data, with either
    specified slope at the end of the interval or 'natural boundary conditions'
    (y''=0 at ends).

GPRSpline - Create a smoothing spline based on the theory of Gaussian process regression.
    Finds the curvature penalty by maximizing the Bayesian marginal likelihood.
    Intended to supercede `SmoothingSpline`, but very similar. Differs in how the
    curvature and data fidelity are balanced.

SmoothingSpline - Create a smoothing spline that does not exactly interpolate
    the data, but finds the cubic spline with lowest "curvature
    energy" among all splines that meet the maximum allowed value
    of chi-squared.

SmoothingSplineLog - Create a SmoothingSpline using the log of the x,y points.

NaturalBsplineBasis - A tool for expressing a spline basis using B-splines but
    also enforcing 'natural boundary conditions'.

Joe Fowler, NIST
Created Feb 2014
"""

import numpy as np
import scipy as sp
from numpy.typing import NDArray, ArrayLike
from scipy.interpolate import splev
from typing import overload


class CubicSpline:
    """An exact cubic spline, with either a specified slope or 'natural boundary
    conditions' (y''=0) at ends of interval.

    Note that the interface is similar to
    scipy.interpolate.InterpolatedUnivariateSpline, but the behavior is
    different. The scipy version will remove the 2nd and 2nd-to-last data points
    from the set of knots as a way of using the 2 extra degrees of freedom. This
    class instead sets the 1st or 2nd derivatives at the end of the interval to
    use the extra degrees of freedom.

    This code is inspired by section 3.3. of Numerical Recipes, 3rd Edition.

    Usage:
    x=np.linspace(4,12,20)
    y=(x-6)**2+np.random.standard_normal(20)
    cs = mass2.CubicSpline(x, y)
    plt.clf()
    plt.plot(x,y,'ok')
    xa = np.linspace(0,16,200)
    plt.plot(xa, cs(xa), 'b-')
    """

    def __init__(self, x: ArrayLike, y: ArrayLike, yprime1: float | None = None, yprimeN: float | None = None):
        """Create an exact cubic spline representation for the function y(x).

        Parameters
        ----------
        x : ArrayLike
            Indepdendent variable values. Will be sorted if not increasing.
        y : ArrayLike
            Dependent variable values.
        yprime1 : float | None, optional
            First derivative at the lower-x boundary, by default None
        yprimeN : float | None, optional
            First derivative at the upper-x boundary, by default None.
            slope of None means to use 'natural boundary conditions' by fixing the
            second derivative to zero at that boundary.
        """
        argsort = np.argsort(x)
        self._x = np.array(x, dtype=float)[argsort]
        self._y = np.array(y, dtype=float)[argsort]
        self._n = len(argsort)
        self._y2 = np.zeros(self._n, dtype=float)
        self.yprime1 = yprime1
        self.yprimeN = yprimeN
        self._compute_y2()

    def _compute_y2(self) -> None:
        """Compute the second derivatives at the knots."""
        self.ystep = self._y[1:] - self._y[:-1]
        self.xstep = self._x[1:] - self._x[:-1]

        u = self.ystep / self.xstep
        u[1:] -= u[:-1]

        # For natural boundary conditions, u[0]=y2[0]=0.
        if self.yprime1 is None:
            u[0] = 0
            self._y2[0] = 0
        else:
            u[0] = (3.0 / self.xstep[0]) * (self.ystep[0] / self.xstep[0] - self.yprime1)
            self._y2[0] = -0.5

        for i in range(1, self._n - 1):
            sig = self.xstep[i - 1] / (self._x[i + 1] - self._x[i - 1])
            p = sig * self._y2[i - 1] + 2.0
            self._y2[i] = (sig - 1.0) / p
            u[i] = (6 * u[i] / (self._x[i + 1] - self._x[i - 1]) - sig * u[i - 1]) / p

        # Again, the following is only for natural boundary conditions
        if self.yprimeN is None:
            qn = un = 0.0
        else:
            qn = 0.5
            un = (3.0 / self.xstep[-1]) * (self.yprimeN - self.ystep[-1] / self.xstep[-1])
        self._y2[self._n - 1] = (un - qn * u[self._n - 2]) / (qn * self._y2[self._n - 2] + 1.0)

        # Backsubstitution:
        for k in range(self._n - 2, -1, -1):
            self._y2[k] = self._y2[k] * self._y2[k + 1] + u[k]

        if self.yprime1 is None:
            self.yprime1 = self.ystep[0] / self.xstep[0] - self.xstep[0] * (self._y2[0] / 3.0 + self._y2[1] / 6.0)
        if self.yprimeN is None:
            self.yprimeN = self.ystep[-1] / self.xstep[-1] + self.xstep[-1] * (self._y2[-2] / 6.0 + self._y2[-1] / 3.0)

    def __call__(self, x: ArrayLike | float, der: int = 0) -> NDArray:
        """Return the value of the cubic spline (or its derivative) at x.

        Parameters
        ----------
        x : ArrayLike | float
            Independent variable value(s) at which to evaluate the spline.
        der : int, optional
            Derivative order, by default 0

        Returns
        -------
        NDArray
            Spline result
        """
        scalar = np.isscalar(x)
        x = np.asarray(x)
        if x.size == 0:
            return np.array([])
        elif x.size == 1:
            x = x.reshape((1,))
        result = np.zeros_like(x, dtype=float)

        # Find which interval 0,...self._n-2 contains the points (or extrapolates to the points)
        position = np.searchsorted(self._x, x) - 1
        position[x == self._x[0]] = 0

        # Here, position == -1 means extrapolate below the first interval.
        extrap_low = position < 0
        if extrap_low.any():
            if der == 0:
                h = x[extrap_low] - self._x[0]  # will be negative
                result[extrap_low] = self._y[0] + h * self.yprime1
            elif der == 1:
                result[extrap_low] = self.yprime1
            elif der > 1:
                result[extrap_low] = 0.0

        # position = self._n-1 means extrapolate above the last interval.
        extrap_hi = position >= self._n - 1
        if extrap_hi.any():
            if der == 0:
                h = x[extrap_hi] - self._x[-1]  # will be positive
                result[extrap_hi] = self._y[-1] + h * self.yprimeN
            elif der == 1:
                result[extrap_hi] = self.yprimeN
            elif der > 1:
                result[extrap_hi] = 0.0

        interp = np.logical_and(position >= 0, position < self._n - 1)
        if interp.any():
            klo = position[interp]
            khi = klo + 1
            dx = self.xstep[klo]
            a = (self._x[khi] - x[interp]) / dx
            b = (x[interp] - self._x[klo]) / dx

            if der == 0:
                result[interp] = (
                    a * self._y[klo] + b * self._y[khi] + ((a**3 - a) * self._y2[klo] + (b**3 - b) * self._y2[khi]) * dx * dx / 6.0
                )
            elif der == 1:
                result[interp] = (
                    -self._y[klo] / dx
                    + self._y[khi] / dx
                    + ((-(a**2) + 1.0 / 3) * self._y2[klo] + (b**2 - 1.0 / 3) * self._y2[khi]) * dx / 2.0
                )
            elif der == 2:
                result[interp] = a * self._y2[klo] + b * self._y2[khi]
            elif der == 3:
                result[interp] = (-self._y2[klo] + self._y2[khi]) / dx
            elif der > 3:
                result[interp] = 0.0

        if scalar:
            result = result[0]
        return result

    def variance(self, xtest: ArrayLike) -> NDArray:  # noqa: PLR6301
        """Return a dummy estimate of the variance at points `xtest`."""
        return np.zeros_like(xtest)


@overload
def k_spline(x: float, y: float) -> float: ...


@overload
def k_spline(
    x: NDArray,
    y: NDArray,
) -> NDArray: ...


def k_spline(x: NDArray | float, y: NDArray | float) -> NDArray | float:
    """Compute the spline covariance kernel, R&W eq 6.28."""
    v = np.minimum(x, y)
    return v**3 / 3 + v**2 / 2 * np.abs(x - y)


class GPRSpline(CubicSpline):
    """A callable object that performs a smoothing cubic spline operation

    The smoothing spline is the cubic spline minimizing the "curvature
    energy" subject to a constraint that the maximum allowed chi-squared is
    equal to the number of data points. Here curvature energy is defined as
    the integral of the square of the second derivative from the lowest to
    the highest knots.

    The value of `sigmaf` fixes the square root of the "function variance".
    Small values of `sigmaf` correspond to large penalties on the curvature,
    so they emphasize low curvature. Large `sigmaf` places emphasis on fidelity to
    the data and will have relatively higher curvature (and a higher uncertainty on
    the derived curve). Setting `sigmaf=None` (the default) will choose the value that
    maximizes the Bayesian marginal likelihood of the data and is probably smart.

    For further discussion, see Sections 2.2, 2.7, and 6.3 of
    Rasmussen, C. E., & Williams, K. I. (2006). Gaussian Processes for Machine Learning.
    Retrieved from http://www.gaussianprocess.org/gpml/chapters/

    This object is very similar to `SmoothingSpline` in this module but is based on
    Gaussian Process Regression theory. It improves on `SmoothingSpline` in that:
    1. The curvature/data fidelity trade-off is chosen by more principaled, Bayesian means.
    2. The uncertainty in the spline curve is estimated by GPR theory.
    """

    def __init__(self, x: ArrayLike, y: ArrayLike, dy: ArrayLike, dx: ArrayLike | None = None, sigmaf: float | None = None):
        """Set up the Gaussian Process Regression spline.

        Parameters
        ----------
        x : ArrayLike
            Indepdendent variable values. Will be sorted if not increasing.
        y : ArrayLike
            Dependent variable values.
        dy : ArrayLike
            Uncertainties in y values.
        dx : ArrayLike | None, optional
            Uncertainties in x values, by default None
        sigmaf : float | None, optional
            Allowed function variance, or None to maximize the data likelihood, by default None
        """
        self.x = np.array(x, dtype=float)
        self.y = np.array(y)
        self.dy = np.array(dy)
        self.Nk = len(self.x)
        self.xoff = 2 * np.min(self.x) - np.max(self.x)
        assert self.Nk == len(self.y)
        assert self.Nk == len(self.dy)

        if dx is None:
            self.dx = np.zeros_like(dy)
            self.err = np.array(np.abs(dy))
        else:
            self.dx = np.array(dx)
            roughfit = np.polyfit(self.x, self.y, 2)
            slope = np.poly1d(np.polyder(roughfit, 1))(self.x)
            self.err = np.sqrt((self.dx * slope) ** 2 + self.dy**2)
        assert self.Nk == len(self.dx)
        assert self.Nk == len(self.err)

        if sigmaf is None:
            sigmaf = self.best_sigmaf()
        self.sigmaf = sigmaf

        H = np.vstack((np.ones_like(self.x), self.x))
        K = np.zeros((self.Nk, self.Nk), dtype=float)
        sf2 = sigmaf**2
        for i in range(self.Nk):
            K[i, i] = sf2 * k_spline(self.x[i] - self.xoff, self.x[i] - self.xoff)
            for j in range(i + 1, self.Nk):
                K[i, j] = K[j, i] = sf2 * k_spline(self.x[i] - self.xoff, self.x[j] - self.xoff)
        Ky = K + np.diag(self.err**2)
        L = np.linalg.cholesky(Ky)
        LH = np.linalg.solve(L, H.T)
        A = LH.T @ LH
        KinvHT = np.linalg.solve(L.T, LH)
        self.L = L
        self.A = A
        self.KinvHT = KinvHT
        beta = np.linalg.solve(A, KinvHT.T) @ self.y

        # Compute at test points = self.x
        # We know that these are the knots of a natural cubic spline
        R = H - KinvHT.T @ K
        KyinvK = np.linalg.solve(L.T, np.linalg.solve(L, K))
        fbar = self.y @ KyinvK
        gbar = fbar + R.T @ beta
        CubicSpline.__init__(self, self.x, gbar)

    def best_sigmaf(self) -> float:
        """Return the sigmaf value that maximizes the marginal Bayesian likelihood."""
        guess = np.median(self.err / self.y)
        result = sp.optimize.minimize_scalar(lambda x: -self._marginal_like(x), [guess / 1e4, guess * 1e4])
        if result.success:
            # _marginal_like depends only on the abs(argument), so take minimizer as positive.
            return np.abs(result.x)
        raise (ValueError("Could not maximimze the marginal likelihood"))

    def _marginal_like(self, sigmaf: float) -> float:
        """Compute the marginal likelihood of the data given sigmaf.

        Parameters
        ----------
        sigmaf : float
            The square root of the function variance

        Returns
        -------
        float
            The marginal likelihood (up to an additive constant)
        """
        H = np.vstack((np.ones_like(self.x), self.x))
        K = np.zeros((self.Nk, self.Nk), dtype=float)
        sf2 = sigmaf**2
        for i in range(self.Nk):
            K[i, i] = sf2 * k_spline(self.x[i] - self.xoff, self.x[i] - self.xoff)
            for j in range(i + 1, self.Nk):
                K[i, j] = K[j, i] = sf2 * k_spline(self.x[i] - self.xoff, self.x[j] - self.xoff)
        Ky = K + np.diag(self.err**2)
        L = np.linalg.cholesky(Ky)
        LH = np.linalg.solve(L, H.T)
        A = LH.T @ LH
        KinvHT = np.linalg.solve(L.T, LH)
        result1 = np.linalg.solve(A, KinvHT.T)
        C = KinvHT @ result1
        yCy = self.y @ (C @ self.y)
        Linvy = np.linalg.solve(L, self.y)
        yKinvy = Linvy @ Linvy
        return -0.5 * ((self.Nk - 2) * np.log(2 * np.pi) + np.linalg.slogdet(A)[1] + np.linalg.slogdet(Ky)[1] - yCy + yKinvy)

    def variance(self, xtest: ArrayLike) -> NDArray:
        """Returns the variance for function evaluations at the test points `xtest`.

        This equals the diagonal of `self.covariance(xtest)`, but for large test sets,
        this method computes only the diagonal and should therefore be faster."""
        v = []
        for x in np.atleast_1d(xtest):
            Ktest = self.sigmaf**2 * k_spline(x - self.xoff, self.x - self.xoff)
            LinvKtest = np.linalg.solve(self.L, Ktest)
            cov_ftest = self.sigmaf**2 * k_spline(x - self.xoff, x - self.xoff) - (LinvKtest**2).sum()
            R = np.array((1, x)) - self.KinvHT.T @ Ktest
            result1 = np.linalg.solve(self.A, R)
            v.append(cov_ftest + R @ result1)
        if np.ndim(xtest) == 0:
            return v[0]
        return np.array(v)

    def covariance(self, xtest: ArrayLike) -> NDArray:
        """Returns the covariance between function evaluations at the test points `xtest`."""
        if np.ndim(xtest) == 0:
            return self.variance(xtest)
        xtest = np.asarray(xtest)

        Ktest = self.sigmaf**2 * np.vstack([k_spline(x - self.xoff, self.x - self.xoff) for x in xtest]).T
        LinvKtest = np.linalg.solve(self.L, Ktest)
        cov_ftest = self.sigmaf**2 * np.vstack([k_spline(x - self.xoff, xtest - self.xoff) for x in xtest])
        cov_ftest -= LinvKtest.T @ LinvKtest
        R = np.vstack((np.ones(len(xtest)), xtest))
        R -= self.KinvHT.T @ Ktest
        result1 = np.linalg.solve(self.A, R)
        return cov_ftest + R.T @ result1


class NaturalBsplineBasis:
    """Represent a cubic B-spline basis in 1D with natural boundary conditions.

    That is, f''(x)=0 at the first and last knots. This constraint reduces the
    effective number of basis functions from (2+Nknots) to Nknots.

    Usage:
    knots = [0,5,8,9,10,12]
    basis = NaturalBsplineBasis(knots)
    x = np.linspace(0, 12, 200)
    plt.clf()
    for id in range(len(knots)):
        plt.plot(x, basis(x, id))
    """

    def __init__(self, knots: ArrayLike):
        """Initialization requires only the list of knots."""
        knots = np.asarray(knots)
        Nk = len(knots)
        b, e = knots[0], knots[-1]
        padknots = np.hstack([[b, b, b], knots, [e, e, e]])

        # Combinations of basis function #1 into 2 and 3 (and #N+2 into N+1
        # and N) are used to enforce the natural B.C. of f''(x)=0 at the ends.
        lowfpp = np.zeros(3, dtype=float)
        hifpp = np.zeros(3, dtype=float)
        for i in (0, 1, 2):
            scoef = np.zeros(Nk + 2, dtype=float)
            scoef[i] = 1.0
            lowfpp[i] = splev(b, sp.interpolate.BSpline(padknots, scoef, 3), der=2)
        for i in (0, 1, 2):
            scoef = np.zeros(Nk + 2, dtype=float)
            scoef[Nk + 1 - i] = 1.0  # go from last to 3rd-to-last
            hifpp[i] = splev(e, sp.interpolate.BSpline(padknots, scoef, 3), der=2)
        self.coef_b = -lowfpp[1:3] / lowfpp[0]
        self.coef_e = -hifpp[1:3] / hifpp[0]

        self.Nk = Nk
        self.knots = np.array(knots)
        self.padknots = padknots

    def __call__(self, x: ArrayLike, id: int, der: int = 0) -> NDArray:
        """Compute the Basis-spline at the points `x` for basis function `id`, or its derivative of degree `der`.

        Parameters
        ----------
        x : ArrayLike
            Independent variable values at which to evaluate the basis function.
        id : int
            Which basis function to evaluate, 0 <= id < Nk
        der : int, optional
            Derivative degree, by default 0

        Returns
        -------
        NDArray
            Basis function values (or derivative values) at `x`.

        Raises
        ------
        ValueError
            If `id` is not in the range 0 <= id < Nk
        """
        if id < 0 or id >= self.Nk:
            raise ValueError(f"Require 0 <= id < Nk={self.Nk}")
        coef = np.zeros(self.Nk + 2, dtype=float)
        coef[id + 1] = 1.0
        if id < 2:
            coef[0] = self.coef_b[id]
        if id >= self.Nk - 2:
            coef[-1] = self.coef_e[self.Nk - id - 1]
        x = np.asarray(x, dtype=float)  # careful: FORTRAN in splev expects floats, not ints
        return splev(x, (self.padknots, coef, 3), der=der)

    def values_matrix(self, der: int = 0) -> NDArray:
        """Return matrix M where M_ij = value at knot i for basis function j.
        If der>0, then return the derivative of that order instead of the value."""
        # Note the array is naturally built by vstack as the Transpose of what we want.
        return np.vstack([self(self.knots, id, der=der) for id in range(self.Nk)]).T

    def expand_coeff(self, beta: NDArray) -> NDArray:
        """Given coefficients of this length-Nk basis, return the coefficients
        needed by FITPACK, which are of length Nk+2."""
        first = beta[0] * self.coef_b[0] + beta[1] * self.coef_b[1]
        last = beta[-1] * self.coef_e[0] + beta[-2] * self.coef_e[1]
        return np.hstack([first, beta, last])


class SmoothingSpline:
    """A callable object that performs a smoothing cubic spline operation, using
    the NaturalBsplineBasis object for the basis representation of splines.

    The smoothing spline is the cubic spline minimizing the "curvature
    energy" subject to a constraint that the maximum allowed chi-squared is
    equal to the number of data points. Here curvature energy is defined as
    the integral of the square of the second derivative from the lowest to
    the highest knots.

    For a proof see Reinsch, C. H. (1967). "Smoothing by spline functions."
    Numerische Mathematik, 10(3), 177-183. http://doi.org/10.1007/BF02162161
    """

    def __init__(self, x: ArrayLike, y: ArrayLike, dy: ArrayLike, dx: ArrayLike | None = None, maxchisq: float | None = None):
        """Smoothing spline for data {x,y} with errors {dy} on the y values
        and {dx} on the x values (or zero if not given).

        If dx errors are given, a global quadratic fit is done to the data to
        estimate the local slope. If that's a poor choice, then you should
        combine your dx and dy errors to create a sensible single error list,
        and you should pass that in as dy.

        maxchisq specifies the largest allowed value of chi-squared (the sum of
        the squares of the differences y_i-f(x_i), divided by the variance v_i).
        If not given, this defaults to the number of data values. When a
        (weighted) least squares fit of a line to the data meets the maxchisq
        constraint, then the actual chi-squared will be less than maxchisq.
        """
        order = np.argsort(x, kind="stable")
        self.x = np.array(x, dtype=float)[order]
        self.y = np.array(y)[order]
        self.dy = np.broadcast_to(dy, self.x.shape)[order]
        if dx is None:
            err = np.array(np.abs(self.dy), dtype=float)
            dx = np.zeros_like(err)
        else:
            dx = np.broadcast_to(dx, self.x.shape)[order]
            roughfit = np.polyfit(self.x, self.y, 2)
            slope = np.poly1d(np.polyder(roughfit, 1))(self.x)
            err = np.sqrt((dx * slope) ** 2 + self.dy**2)

        self.xoffset = self.x.mean()
        self.xscale = ((self.x - self.xoffset) ** 2).mean() ** 0.5
        self.x = (self.x - self.xoffset) / self.xscale
        self.dx = np.array(dx) / self.xscale
        self.err = err
        self.Nk = len(self.x)
        if maxchisq is None:
            self.maxchisq = float(self.Nk)
        else:
            self.maxchisq = maxchisq

        self.basis = NaturalBsplineBasis(self.x)
        self.N0 = self.basis.values_matrix(0)
        self.N2 = self.basis.values_matrix(2)
        self.Omega = self._compute_Omega(self.x, self.N2)
        self.smooth(chisq=self.maxchisq)

    @staticmethod
    def _compute_Omega(knots: NDArray, N2: NDArray) -> NDArray:
        """Given the matrix M2 of second derivates at the knots (that is, M2_ij is
        the value of B_j''(x_i), second derivative of basis function #j at knot i),
        compute the matrix Omega, where Omega_ij is the integral over the entire
        domain of the product B_i''(x) B_j''(x). This can be done because each B_i(x)
        is piecewise linear, with the slope changes at each knot location."""

        Nk = len(knots)
        assert N2.shape[0] == Nk
        assert N2.shape[1] == Nk
        Omega = np.zeros_like(N2)
        for i in range(Nk):
            for j in range(i + 1):
                for k in range(Nk - 1):
                    Omega[i, j] += (N2[k + 1, i] * N2[k, j] + N2[k + 1, j] * N2[k, i]) * (knots[k + 1] - knots[k]) / 6.0
                for k in range(Nk):
                    Omega[i, j] += N2[k, i] * N2[k, j] * (knots[min(k + 1, Nk - 1)] - knots[max(0, k - 1)]) / 3.0
                Omega[j, i] = Omega[i, j]
        return Omega

    def smooth(self, chisq: float | None = None) -> None:
        """Choose the value of the curve at the knots so as to achieve the
        smallest possible curvature subject to the constraint that the
        sum over all {x,y} pairs S = [(y-f(x))/dy]^2 <= chisq"""
        if chisq is None:
            chisq = self.Nk

        Dinv = self.err ** (-2)  # Vector but stands for diagonals of a diagonal matrix.
        NTDinv = self.N0.T * Dinv
        lhs = NTDinv @ self.N0
        rhs = self.N0.T @ (Dinv * self.y)

        def best_params(p: float) -> NDArray:
            """Return the best-fit parameters for a given curvature penalty p."""
            return np.linalg.solve(p * (lhs - self.Omega) + self.Omega, p * rhs)

        def chisq_difference(p: float, target_chisq: float) -> float:
            """Return the difference between the chi-squared for curvature penalty p
            and the target chi-squared."""
            # If curvature is too small, the computation can become singular.
            # Avoid this by returning a crazy-high chisquared, as needed.
            try:
                beta = best_params(p)
            except np.linalg.LinAlgError:
                return 1e99
            ys = self.N0 @ beta
            chisq = np.sum(((self.y - ys) / self.err) ** 2)
            return chisq - target_chisq

        H = np.vstack((np.ones_like(self.x), self.x)).T
        line = H @ np.linalg.solve(H.T @ (Dinv[:, None] * H), H.T @ (Dinv * self.y))
        if np.sum(Dinv * (self.y - line) ** 2) <= chisq:
            beta = np.linalg.solve(self.N0, line)
        else:
            mincurvature = 1e-20
            pbest = sp.optimize.brentq(chisq_difference, mincurvature, 1, args=(chisq,))
            beta = best_params(pbest)
        self.coeff = self.basis.expand_coeff(beta)
        ys = self.N0 @ beta
        self.actualchisq = np.sum(((self.y - ys) / self.err) ** 2)

        # Store the linear extrapolation outside the knotted region.
        endpoints = np.array([self.x[0], self.x[-1]]) * self.xscale + self.xoffset
        val = self.__eval(endpoints, 0, allow_extrapolate=False)
        slope = self.__eval(endpoints, 1, allow_extrapolate=False) * self.xscale
        self.lowline = np.poly1d([slope[0], val[0]])
        self.highline = np.poly1d([slope[1], val[1]])

    def __eval(self, x: ArrayLike, der: int = 0, allow_extrapolate: bool = True) -> NDArray:
        """Return the value of (the `der`th derivative of) the smoothing spline
        at data points `x`."""
        scalar = np.isscalar(x)
        x = (np.array(x, dtype=float) - self.xoffset) / self.xscale
        splresult = splev(x, (self.basis.padknots, self.coeff, 3), der=der)
        low = x < self.x[0]
        high = x > self.x[-1]
        if np.any(low) and allow_extrapolate:
            if der == 0:
                splresult[low] = self.lowline(x[low] - self.x[0])
            elif der == 1:
                splresult[low] = self.lowline.deriv()(0.0)
            elif der >= 2:
                splresult[low] = 0.0
        if np.any(high) and allow_extrapolate:
            if der == 0:
                splresult[high] = self.highline(x[high] - self.x[-1])
            elif der == 1:
                splresult[high] = self.highline.deriv()(0.0)
            elif der >= 2:
                splresult[high] = 0.0
        if der > 0:
            splresult /= self.xscale**der
        if scalar:
            splresult = splresult[()]
        return splresult

    def __call__(self, x: ArrayLike, der: int = 0) -> NDArray:
        """Return the value of (the `der`th derivative of) the smoothing spline
        at data points `x`."""
        return self.__eval(x, der=der)


class SmoothingSplineLog:
    """A smoothing spline in log-log space."""

    def __init__(self, x: ArrayLike, y: ArrayLike, dy: ArrayLike, dx: ArrayLike | None = None, maxchisq: float | None = None):
        """Set up a smoothing spline in log-log space.

        Parameters
        ----------
        x : ArrayLike
            Independent variable values. Must be positive and will be sorted if not increasing.
        y : ArrayLike
            Dependent variable values. Must be positive.
        dy : ArrayLike
            Uncertainties in y values.
        dx : ArrayLike | None, optional
            Uncertainties in x values, by default None
        maxchisq : float | None, optional
            Maximum allowed chi^2 value, by default None

        Raises
        ------
        ValueError
            If any x or y values are not positive.
        """
        x = np.asarray(x)
        y = np.asarray(y)
        dy = np.asarray(dy)
        if np.any(x <= 0) or np.any(y <= 0):
            raise ValueError("The x and y data must all be positive to use a SmoothingSplineLog")
        if dx is not None:
            dx = np.asarray(dx) / x
        self.linear_model = SmoothingSpline(np.log(x), np.log(y), dy / y, dx, maxchisq=maxchisq)

    def __call__(self, x: ArrayLike, der: int = 0) -> NDArray:
        """Compute the log-log smoothing spline or its derivative at the points `x`.

        Parameters
        ----------
        x : ArrayLike
            Independent variable values at which to evaluate the spline.
        der : int, optional
            Derivative degree, by default 0

        Returns
        -------
        NDArray
            Smoothing spline values (or derivative values) at `x`.
        """
        y = np.exp(self.linear_model(np.log(x)))
        if der == 0:
            return y
        if der == 1:
            return y * self.linear_model(np.log(x), der=1) / x
        raise NotImplementedError("SmoothingSplineLog supports only der=0 or 1")
