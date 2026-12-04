"""
Classes to create time-domain and Fourier-domain optimal filters.
"""

import numpy as np
import matplotlib.pylab as plt
from numba import njit

from typing import Any
from numpy.typing import ArrayLike, NDArray
from dataclasses import dataclass
from abc import ABC, abstractmethod

from .misc import plot_zoomable
from .noise_algorithms import NoiseModel


def band_limit(modelmatrix: np.ndarray, sample_time_sec: float, fmax: float | None, f_3db: float | None) -> None:
    """Band-limit the column-vectors in a model matrix with a hard and/or
    1-pole low-pass filter. Change the input `modelmatrix` in-place.

    No effect if both `fmax` and `f_3db` are `None`.

    Parameters
    ----------
    modelmatrix : np.ndarray
        The 1D or 2D array to band-limit. (If a 2D array, columns are independently band-limited.)
    sample_time_sec : float
        The sampling period, normally in seconds.
    fmax : Optional[float]
        The hard maximum frequency (units are inverse of `sample_time_sec` units, or Hz)
    f_3db : Optional[float]
        The low-pass filter's corner frequency (same units as `fmax`): amplitudes are scaled by
        1/(1 + (f/f_3db)^2), which is -6 dB at `f_3db` (the power response of a 1-pole filter)
    """
    if fmax is None and f_3db is None:
        return

    # Handle the 2D case by calling this function once per column.
    assert len(modelmatrix.shape) <= 2
    if len(modelmatrix.shape) == 2:
        for i in range(modelmatrix.shape[1]):
            band_limit(modelmatrix[:, i], sample_time_sec, fmax, f_3db)
        return

    vector = modelmatrix
    filt_length = len(vector)
    sig_ft = np.fft.rfft(vector)
    freq = np.fft.fftfreq(filt_length, d=sample_time_sec)
    freq = np.abs(freq[: len(sig_ft)])
    if fmax is not None:
        sig_ft[freq > fmax] = 0.0
    if f_3db is not None:
        sig_ft /= 1.0 + (1.0 * freq / f_3db) ** 2

    # n=filt_length is needed when filt_length is ODD
    vector[:] = np.fft.irfft(sig_ft, n=filt_length)


@dataclass(frozen=True)
class Filter(ABC):
    """A single optimal filter, possibly with optimal estimators of the Delta-t and of the DC level.

    Returns
    -------
    Filter
        A set of optimal filter values.

        These values are chosen with the following specifics:
        * one model of the pulses and of the noise, including pulse record length,
        * a first-order arrival-time detection filter is (optionally) computed
        * filtering model (1-lag, or other odd # of lags),
        * low-pass smoothing of the filter itself,
        * a fixed number of samples "cut" (given zero weight) at the start and/or end of records.

        The object also stores the pulse shape and (optionally) the delta-T shape used to generate it,
        and the low-pass filter's fmax or f_3db (cutoff or rolloff) frequency.

        It also stores the predicted `variance` due to noise and the resulting `predicted_v_over_dv`,
        the ratio of the filtered pulse height to the (FWHM) noise, in pulse height units. Both
        of these values assume pulses of the same size as that used to generate the filter: `nominal_peak`.

    """

    values: np.ndarray
    nominal_peak: float
    variance: float
    predicted_v_over_dv: float
    n_pretrigger: int
    dt_values: np.ndarray | None
    const_values: np.ndarray | None
    signal_model: np.ndarray | None
    dt_model: np.ndarray | None
    convolution_lags: int = 1
    fmax: float | None = None
    f_3db: float | None = None
    cut_pre: int = 0
    cut_post: int = 0

    @property
    @abstractmethod
    def is_arrival_time_safe(self) -> bool:
        """Is this an arrival-time-safe filter?"""
        return False

    @property
    @abstractmethod
    def _filter_type(self) -> str:
        """The name for this filter type"""
        return "illegal: this is supposed to be an abstract base class"

    def plot(self, axis: plt.Axes | None = None, **kwargs: Any) -> None:
        """Make a plot of the filter

        Parameters
        ----------
        axis : plt.Axes, optional
            A pre-existing axis to plot on, by default None
        """
        if axis is None:
            plt.clf()
            axis = plt.subplot(111)
        assert isinstance(axis, plt.Axes)
        t = np.arange(len(self.values)) - self.n_pretrigger
        axis.plot(t, self.values, label="mass 5lag filter", **kwargs)
        axis.grid()
        axis.set_title(f"Filter type={self._filter_type} V/dV={self.predicted_v_over_dv:.2f}")
        axis.set_ylabel("filter value")
        axis.set_xlabel("Samples")
        plot_zoomable()

    def report(self, std_energy: float = 5898.8) -> None:
        """Report on estimated V/dV for the filter.

        Parameters
        ----------
        std_energy : float, optional
            Energy (in eV) of a "standard" pulse.  Resolution will be given in eV at this energy,
                assuming linear devices, by default 5898.8
        """
        var = self.variance
        v_dv = self.predicted_v_over_dv
        fwhm_eV = std_energy / v_dv
        print(f"v/\u03b4v: {v_dv: .2f}, variance: {var:.2f} \u03b4E: {fwhm_eV:.2f} eV (FWHM), assuming standard E={std_energy:.2f} eV")

    @abstractmethod
    def filter_records(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Filter one microcalorimeter record or an array of records."""
        pass


@dataclass(frozen=True)
class Filter5Lag(Filter):
    """Represent an optimal filter, specifically one intended for 5-lag convolution with data

        The traditional 5-lag filter used by default until 2015.

    Returns
    -------
    Filter5Lag
        An optimal filter, for convolution with data (at 5 lags, obviously)
    """

    def __post_init__(self) -> None:
        """Post-init checks that this filter, indeed, is a 5-lag one"""
        assert self.convolution_lags == 5

    @property
    def is_arrival_time_safe(self) -> bool:
        """Is this an arrival-time-safe filter?"""
        return False

    @property
    def _filter_type(self) -> str:
        """Name for this filter type"""
        return "5lag"

    # These parameters fit a parabola to any 5 evenly-spaced points
    FIVELAG_FITTER = (
        np.array(
            (
                (-6, 24, 34, 24, -6),
                (-14, -7, 0, 7, 14),
                (10, -5, -10, -5, 10),
            ),
            dtype=float,
        )
        / 70.0
    )

    def filter_records(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Filter one microcalorimeter record or an array of records.

        Parameters
        ----------
        x : ArrayLike
            A 1-d array, a single pulse record, or a 2-d array, where `x[i, :]` is pulse record number `i`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            1. The optimally filtered value, or an array (one per row) if the input is a 2-d array.
            2. The phase, or arrival-time estimate in samples. Same shape as the filtered value.

        Raises
        ------
        AssertionError
            If the input array is the wrong length
        """
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape((1, len(x)))
        nrec, nsamp = x.shape
        nlags = self.convolution_lags
        assert nsamp == len(self.values) + nlags - 1
        nrec = x.shape[0]
        conv = np.zeros((nlags, nrec), dtype=float)
        for i in range(nlags - 1):
            conv[i, :] = x[:, i : i + 1 - nlags] @ self.values
        conv[nlags - 1, :] = x[:, nlags - 1 :] @ self.values

        # Least-squares fit of 5 values to a parabola.
        # Order is row 0 = constant ... row 2 = quadratic coefficients.
        if nlags != 5:
            raise NotImplementedError("Currently require 5 lags to estimate peak x, y")
        param = self.FIVELAG_FITTER @ conv
        peak_x = -0.5 * param[1, :] / param[2, :]
        peak_y = param[0, :] - 0.25 * param[1, :] ** 2 / param[2, :]
        return peak_y, peak_x


@dataclass(frozen=True)
class Filter1Lag(Filter):
    """Represent an optimal filter, specifically one intended for single-lag convolution with data

    Returns
    -------
    Filter1Lag
        An optimal filter, for single-lag convolution (i.e., a dot product) with the data
    """

    def __post_init__(self) -> None:
        """Post-init checks that this filter, indeed, is a 1-lag one"""
        assert self.convolution_lags == 1

    @property
    def is_arrival_time_safe(self) -> bool:
        """Is this an arrival-time-safe filter?"""
        return False

    @property
    def _filter_type(self) -> str:
        """Name for this filter type"""
        return "1lag"

    def filter_records(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Filter one microcalorimeter record or an array of records.

        Parameters
        ----------
        x : ArrayLike
            A 1-d array, a single pulse record, or a 2-d array, where `x[i, :]` is pulse record number `i`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            1. The optimally filtered value, or an array (one per row) if the input is a 2-d array.
            2. The phase, or arrival-time estimate in samples. Same shape as the filtered value.

        Raises
        ------
        AssertionError
            If the input array is the wrong length
        """
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape((1, len(x)))
        _, nsamp = x.shape
        assert nsamp == len(self.values)
        dotproduct = x @ self.values

        peak_x = np.zeros_like(dotproduct)
        peak_y = dotproduct
        return peak_y, peak_x


@dataclass(frozen=True)
class FilterATS(Filter):
    """Represent an optimal filter according to the arrival-time-safe, single-lag design of 2015.

    Returns
    -------
    FilterATS
        An optimal filter, for convolution with data (at 5 lags, obviously)
    """

    def __post_init__(self) -> None:
        """Post-init checks that this filter aexpects one lag, and has a dt_values array"""
        assert self.convolution_lags == 1
        assert self.dt_values is not None

    @property
    def is_arrival_time_safe(self) -> bool:
        """Is this an arrival-time-safe filter?"""
        return True

    @property
    def _filter_type(self) -> str:
        """Return the name for this filter type"""
        return "ats"

    def filter_records(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Filter one microcalorimeter record or an array of records.

        Parameters
        ----------
        x : ArrayLike
            A 1-d array, a single pulse record, or a 2-d array, each row a pulse records.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            1. The optimally filtered value, or an array (one per row) if the input is a 2-d array.
            2. The phase, or arrival-time estimate in samples. Same shape as the filtered value.

        Raises
        ------
        AssertionError
            If the input array is the wrong length
        """
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape((1, len(x)))
        _, nsamp = x.shape

        assert nsamp == len(self.values)
        assert self.dt_values is not None
        return _filter_records_ats(x, self.values, self.dt_values)


@njit
def _filter_records_ats(x: NDArray, values: NDArray, dt_values: NDArray) -> tuple[np.ndarray, np.ndarray]:
    "A numba-JIT speedup of the core computation"
    x = x.astype(values.dtype)
    conv0 = x @ values
    conv1 = x @ dt_values
    arrival_time = conv1 / conv0
    return conv0, arrival_time


@dataclass(frozen=True)
class FilterMaker:
    """An object capable of creating optimal filter based on a single signal and noise set.

    Parameters
    ---------
    signal_model : ArrayLike
        The average signal shape.  Filters will be rescaled so that the output
        upon putting this signal into the filter equals the *peak value* of this
        filter (that is, peak value relative to the baseline level).
    n_pretrigger : int
        The number of leading samples in the average signal that are considered
        to be pre-trigger samples.  The avg_signal in this section is replaced by
        its constant averaged value before creating filters.  Also, one filter
        (filt_baseline_pretrig) is designed to infer the baseline using only
        `n_pretrigger` samples at the start of a record.
    noise_model : NoiseModel
        An object meeting the NoiseModel standard, able to whiten vectors (or column vectors of a matrix),
        estimate the power spectral density of the noise, or give the noise autocorrelation function.
    sample_time_sec : float
        The time step between samples in `avg_signal` (in seconds).
        This must be given if `fmax` or `f_3db` are ever to be used.
    peak : float
        The peak amplitude of the standard signal

    Returns
    -------
    FilterMaker
        An object that can make a variety of optimal filters, assuming a single signal and noise analysis.
    """

    signal_model: NDArray
    n_pretrigger: int
    noise_model: NoiseModel
    dt_model: NDArray | None = None
    sample_time_sec: float = 0.0
    peak: float = 0.0

    def compute_constrained_1lag(
        self,
        constraints: ArrayLike | None = None,
        fmax: float | None = None,
        f_3db: float | None = None,
        cut_pre: int = 0,
        cut_post: int = 0,
    ) -> Filter:
        """Compute a single constrained optimal filter, with optional low-pass filtering, and with optional zero
        weights at the pre-trigger or post-trigger end of the filter. Can be used with 0-lag "convolution" only,
        so cannot estimate arrival time.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        constraints: ndarray, optional
            The vector or vectors to which the filter should be orthogonal. If a 2d array, each _row_
            is a constraint, and the number of columns should be equal to the len(self.signal_model)
            minus `(cut_pre+cut_post)`.
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 1-lag optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """

        if self.sample_time_sec <= 0 and not (fmax is None and f_3db is None):
            raise ValueError("FilterMaker must have a sample_time_sec if it's to be smoothed with fmax or f_3db")
        if cut_pre < 0 or cut_post < 0:
            raise ValueError(f"(cut_pre,cut_post)=({cut_pre},{cut_post}), but neither can be negative")

        avg_signal, peak, _ = self._normalize_signal(cut_pre, cut_post)
        pulse_model = avg_signal
        if not self.noise_model.project_offset:
            pulse_model = np.column_stack((avg_signal, np.ones_like(avg_signal)))
        if constraints is not None:
            pulse_model = np.column_stack((pulse_model, constraints))

        all_filters = self.noise_model.optimal_fitter(pulse_model)
        filt_noconst = all_filters[0]

        band_limit(filt_noconst, self.sample_time_sec, fmax, f_3db)

        self._normalize_filter(filt_noconst, avg_signal)
        variance = float(self.noise_model.variance_of_linear_combination(filt_noconst))

        # Set weights in the cut_pre and cut_post windows to 0
        if cut_pre > 0 or cut_post > 0:
            filt_noconst = np.hstack([np.zeros(cut_pre), filt_noconst, np.zeros(cut_post)])

        if variance <= 0:
            vdv = np.inf
        else:
            vdv = abs(peak) / (8 * np.log(2) * variance) ** 0.5
        return Filter1Lag(
            filt_noconst,
            peak,
            variance,
            vdv,
            self.n_pretrigger,
            None,
            None,
            avg_signal,
            None,
            1,
            fmax,
            f_3db,
            cut_pre,
            cut_post,
        )

    def compute_1lag(self, fmax: float | None = None, f_3db: float | None = None, cut_pre: int = 0, cut_post: int = 0) -> Filter:
        """Compute a single filter, with optional low-pass filtering, and with optional zero
        weights at the pre-trigger or post-trigger end of the filter. Can be used with 0-lag "convolution" only,
        so cannot estimate arrival time.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 1-lag optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """
        return self.compute_constrained_1lag(None, fmax=fmax, f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)

    def compute_constrained_5lag(
        self,
        constraints: ArrayLike | None = None,
        fmax: float | None = None,
        f_3db: float | None = None,
        cut_pre: int = 0,
        cut_post: int = 0,
    ) -> Filter:
        """Compute a single constrained optimal filter, with optional low-pass filtering, and with optional zero
        weights at the pre-trigger or post-trigger end of the filter.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        constraints: ndarray, optional
            The vector or vectors to which the filter should be orthogonal. If a 2d array, each _row_
            is a constraint, and the number of columns should be equal to the len(self.signal_model)
            minus `(cut_pre+cut_post)`.
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 5-lag optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """

        if self.sample_time_sec <= 0 and not (fmax is None and f_3db is None):
            raise ValueError("FilterMaker must have a sample_time_sec if it's to be smoothed with fmax or f_3db")
        if cut_pre < 0 or cut_post < 0:
            raise ValueError(f"(cut_pre,cut_post)=({cut_pre},{cut_post}), but neither can be negative")

        avg_signal, peak, _ = self._normalize_signal(cut_pre, cut_post)

        shorten = 2  # for 5-lag convolution
        truncated_signal = avg_signal[shorten:-shorten]
        pulse_model = truncated_signal
        if not self.noise_model.project_offset:
            pulse_model = np.column_stack((truncated_signal, np.ones_like(truncated_signal)))
        if constraints is not None:
            pulse_model = np.column_stack((pulse_model, constraints))

        N = len(truncated_signal)
        all_filters = self.noise_model.with_pulse_length(N).optimal_fitter(pulse_model)
        filt_noconst = all_filters[0]

        band_limit(filt_noconst, self.sample_time_sec, fmax, f_3db)

        self._normalize_5lag_filter(filt_noconst, avg_signal)
        variance = float(self.noise_model.variance_of_linear_combination(filt_noconst))

        # Set weights in the cut_pre and cut_post windows to 0
        if cut_pre > 0 or cut_post > 0:
            filt_noconst = np.hstack([np.zeros(cut_pre), filt_noconst, np.zeros(cut_post)])

        if variance <= 0:
            vdv = np.inf
        else:
            vdv = abs(peak) / (8 * np.log(2) * variance) ** 0.5
        return Filter5Lag(
            filt_noconst,
            peak,
            variance,
            vdv,
            self.n_pretrigger - 2,
            None,
            None,
            avg_signal,
            None,
            1 + 2 * shorten,
            fmax,
            f_3db,
            cut_pre,
            cut_post,
        )

    def compute_5lag(self, fmax: float | None = None, f_3db: float | None = None, cut_pre: int = 0, cut_post: int = 0) -> Filter:
        """Compute a single filter, with optional low-pass filtering, and with optional zero
        weights at the pre-trigger or post-trigger end of the filter.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 5-lag optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """
        return self.compute_constrained_5lag(None, fmax=fmax, f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)

    def compute_5lag_noexp(
        self, exp_time_seconds: float, fmax: float | None = None, f_3db: float | None = None, cut_pre: int = 0, cut_post: int = 0
    ) -> Filter:
        """Compute a single filter, with optional low-pass filtering, and with optional zero
        weights at the pre-trigger or post-trigger end of the filter.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        exp_time_seconds: float
            Generate a filter orthogonal to decaying exponentials of this time constant (must be positive)
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 5-lag optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """
        assert exp_time_seconds > 0
        n = len(self.signal_model) - 4 - (cut_pre + cut_post)
        log_per_sample = self.sample_time_sec / exp_time_seconds
        constraint = np.exp(-np.arange(n) * log_per_sample)
        return self.compute_constrained_5lag(constraint, fmax=fmax, f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)

    def compute_fourier(self, fmax: float | None = None, f_3db: float | None = None, cut_pre: int = 0, cut_post: int = 0) -> Filter:
        """Compute a single Fourier-domain filter, with optional low-pass filtering, and with optional
        zero weights at the pre-trigger or post-trigger end of the filter. Fourier domain calculation
        implicitly assumes periodic boundary conditions.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            A 5-lag optimal filter, computed in the Fourier domain.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """
        # Make sure we have either a noise PSD or an autocorrelation or a whitener
        if self.sample_time_sec <= 0 and not (fmax is None and f_3db is None):
            raise ValueError("FilterMaker must have a sample_time_sec if it's to be smoothed with fmax or f_3db")
        if cut_pre < 0 or cut_post < 0:
            raise ValueError(f"(cut_pre,cut_post)=({cut_pre},{cut_post}), but neither can be negative")

        avg_signal, peak, _ = self._normalize_signal(cut_pre, cut_post)

        # Terminology: the `avg_signal` vector will be "shortened" by `shorten` _on each end.
        # That's to permit 5-lag filtering (where we step the filter by ±2 lags either direction from 0 lag).
        # The `avg_signal` was already "reduced" in length by (cut_pre, cut_post), for a total
        # `reduction` of `2 * shorten + (cut_pre + cut_post)`.
        shorten = 2  # to use in 5-lag style

        truncated_avg_signal = avg_signal[shorten + cut_pre : -(shorten + cut_post)]
        window = 1.0
        sig_ft = np.fft.rfft(truncated_avg_signal * window)
        n_psd = len(sig_ft)
        _, noise_psd = self.noise_model.model_psd(n_psd)

        sig_ft_weighted = np.zeros_like(sig_ft, dtype=np.complex128)
        valid = np.isfinite(noise_psd) & (noise_psd > 0.0)
        sig_ft_weighted[valid] = sig_ft[valid] / noise_psd[valid]

        # Band-limit
        if fmax is not None or f_3db is not None:
            freq = np.fft.rfftfreq(len(truncated_avg_signal), d=self.sample_time_sec)
            if fmax is not None:
                sig_ft_weighted[freq > fmax] = 0.0
            if f_3db is not None:
                sig_ft_weighted /= 1 + (freq * 1.0 / f_3db) ** 2

        sig_ft_weighted[0] = 0.0
        filt_fourier = np.fft.irfft(sig_ft_weighted, n=len(truncated_avg_signal)) / window
        self._normalize_5lag_filter(filt_fourier, avg_signal)
        # Set weights in the cut_pre and cut_post windows to 0
        if cut_pre > 0 or cut_post > 0:
            filt_fourier = np.hstack([np.zeros(cut_pre), filt_fourier, np.zeros(cut_post)])

        variance_fourier = float(self.noise_model.variance_of_linear_combination(filt_fourier))
        vdv = abs(peak) / (8 * np.log(2) * variance_fourier) ** 0.5
        return Filter5Lag(
            filt_fourier,
            peak,
            variance_fourier,
            vdv,
            self.n_pretrigger - 2,
            None,
            None,
            truncated_avg_signal,
            None,
            1 + 2 * shorten,
            fmax,
            f_3db,
            cut_pre,
            cut_post,
        )

    def compute_ats(self, fmax: float | None = None, f_3db: float | None = None, cut_pre: int = 0, cut_post: int = 0) -> Filter:  # noqa: PLR0914
        """Compute a single "arrival-time-safe" filter, with optional low-pass filtering,
        and with optional zero weights at the pre-trigger or post-trigger end of the filter.

        Either or both of `fmax` and `f_3db` are allowed.

        Parameters
        ----------
        fmax : Optional[float], optional
            The strict maximum frequency to be passed in all filters, by default None
        f_3db : Optional[float], optional
            The 3 dB point for a one-pole low-pass filter to be applied to all filters, by default None
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Filter
            An arrival-time-safe optimal filter.

        Raises
        ------
        ValueError
            Under various conditions where arguments are inconsistent with the data
        """
        if self.dt_model is None:
            raise ValueError("FilterMaker must have dt_model to generate ATS filters")
        if self.sample_time_sec <= 0 and not (fmax is None and f_3db is None):
            raise ValueError("FilterMaker must have a sample_time_sec if it's to be smoothed with fmax or f_3db")

        avg_signal, peak, dt_model = self._normalize_signal(cut_pre, cut_post)

        ns = len(avg_signal)
        assert ns == len(dt_model)
        if cut_pre < 0 or cut_post < 0:
            raise ValueError(f"(cut_pre,cut_post)=({cut_pre},{cut_post}), but neither can be negative")
        if cut_pre + cut_post >= ns:
            raise ValueError(f"cut_pre+cut_post = {cut_pre + cut_post} but should be < {ns}")

        M = np.column_stack((avg_signal, dt_model))
        if not self.noise_model.project_offset:
            M = np.column_stack((M, np.ones(ns)))

        filt = self.noise_model.optimal_fitter(M)
        band_limit(filt.T, self.sample_time_sec, fmax, f_3db)
        filt = np.linalg.solve(filt @ M, filt)

        if cut_pre > 0 or cut_post > 0:
            nfilt = filt.shape[0]
            filt = np.hstack([np.zeros((nfilt, cut_pre), dtype=float), filt, np.zeros((nfilt, cut_post), dtype=float)])
        variance = float(self.noise_model.variance_of_linear_combination(filt[0]))

        filt_noconst = filt[0]
        filt_dt = filt[1]
        filt_baseline = np.zeros(len(filt_noconst))
        npre = self.n_pretrigger - cut_pre
        filt_baseline[:npre] += 1.0 / npre

        vdv = abs(peak) / (np.log(2) * 8 * variance) ** 0.5
        return FilterATS(
            filt_noconst,
            peak,
            variance,
            vdv,
            self.n_pretrigger,
            filt_dt,
            filt_baseline,
            avg_signal,
            dt_model,
            1,
            fmax,
            f_3db,
            cut_pre,
            cut_post,
        )

    def _compute_autocorr(self, cut_pre: int = 0, cut_post: int = 0) -> np.ndarray:
        """Return the noise autocorrelation, if any, cut down by the requested number of values at the start and end.

        Parameters
        ----------
        cut_pre : int, optional
            How many samples to remove from the start of the each pulse record, by default 0
        cut_post : int, optional
            How many samples to remove from the end of the each pulse record, by default 0

        Returns
        -------
        np.ndarray
            The noise autocorrelation of the appropriate length. Or a length-0 array if not known.
        """
        N = len(np.asarray(self.signal_model)) - (cut_pre + cut_post)
        return self.noise_model.model_autocorrelation(N, normalize=False)

    def _normalize_signal(self, cut_pre: int = 0, cut_post: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
        """Compute the normalized signal, peak value, and first-order arrival-time model.

        Parameters
        ----------
        cut_pre : int, optional
            How many samples to remove from the start of the each pulse record, by default 0
        cut_post : int, optional
            How many samples to remove from the end of the each pulse record, by default 0

        Returns
        -------
        tuple[np.ndarray, float, np.ndarray]
            (sig, pk, dsig), where `sig` is the nominal signal model (normalized to have unit amplitude), `pk` is the
            peak values of the nominal signal, and `dsig` is the delta between `sig` that differ by one sample in
            arrival time. The `dsig` will be an empty array if no arrival-time model is known.

        Raises
        ------
        ValueError
            If negative numbers of samples are to be cut, or the entire record is to be cut.
        """
        avg_signal = np.array(self.signal_model, dtype=float)
        ns = len(avg_signal)
        pre_start = cut_pre if cut_pre < self.n_pretrigger - 1 else 0
        pre_avg = avg_signal[pre_start : max(self.n_pretrigger - 1, 1)].mean()

        if cut_pre < 0 or cut_post < 0:
            raise ValueError(f"(cut_pre,cut_post)=({cut_pre},{cut_post}), but neither can be negative")
        if cut_pre + cut_post >= ns:
            raise ValueError(f"cut_pre+cut_post = {cut_pre + cut_post} but should be < {ns}")

        # Unless passed in, find the signal's peak value. This is normally peak=(max-pretrigger).
        # If signal is negative-going, however, then peak=(pretrigger-min).
        if self.peak > 0.0:
            peak_signal = self.peak
        else:
            a = avg_signal[cut_pre : ns - cut_post].min()
            b = avg_signal[cut_pre : ns - cut_post].max()
            is_negative = pre_avg - a > b - pre_avg
            if is_negative:
                peak_signal = a - pre_avg
            else:
                peak_signal = b - pre_avg

        # avg_signal: normalize to have unit peak
        avg_signal -= pre_avg

        lo, hi = np.min(avg_signal), np.max(avg_signal)
        rescale = 1 / (lo if -lo > hi else hi)
        avg_signal *= rescale
        avg_signal[: self.n_pretrigger] = 0.0
        avg_signal = avg_signal[cut_pre : ns - cut_post]
        if self.dt_model is None:
            dt_model = np.array([], dtype=float)
        else:
            dt_model = self.dt_model * rescale
            dt_model = dt_model[cut_pre : ns - cut_post]
        return avg_signal, peak_signal, dt_model

    @staticmethod
    def _normalize_5lag_filter(f: np.ndarray, avg_signal: np.ndarray) -> None:
        """Rescale 5-lag filter `f` in-place so that it gives unit response to `avg_signal`.
        Also subtract constant to make it have zero response to a constant.

        Parameters
        ----------
        f : np.ndarray
            Optimal filter values, which need to be renormalized
        avg_signal : np.ndarray
            The signal to which filter `f` should give unit response
        """
        assert len(f) <= len(avg_signal) - 4
        f -= f.mean()
        conv = np.zeros(5, dtype=float)
        for i in range(5):
            conv[i] = f @ avg_signal[i : i + len(f)]
        x = np.linspace(-2, 2, 5)
        fit = np.polyfit(x, conv, 2)
        fit_ctr = -0.5 * fit[1] / fit[0]
        fit_peak = np.polyval(fit, fit_ctr)
        f *= 1.0 / fit_peak

    @staticmethod
    def _normalize_filter(f: np.ndarray, avg_signal: np.ndarray) -> None:
        """Rescale single-lag filter `f` in-place so that it gives unit response to `avg_signal`.
        Also subtract constant to make it have zero response to a constant.

        Parameters
        ----------
        f : np.ndarray
            Optimal filter values, which need to be renormalized
        avg_signal : np.ndarray
            The signal to which filter `f` should give unit response
        """
        assert len(f) == len(avg_signal)
        f -= f.mean()
        f *= 1 / (f @ avg_signal)
