"""
Pulse summarizing algorithms.
"""

import numpy as np
from numba import njit
from numpy.typing import NDArray, ArrayLike
import lmfit
from ..calibration.line_models import LineModelResult

# Define the dtype for the structured array
result_dtype = np.dtype([
    ("pretrig_mean", np.float32),
    ("pretrig_rms", np.float32),
    ("pulse_average", np.float32),
    ("pulse_rms", np.float32),
    ("promptness", np.float32),
    ("rise_time", np.float32),
    ("postpeak_deriv", np.float32),
    ("peak_index", np.uint32),
    ("peak_value", np.float32),
    ("min_value", np.float32),
    ("shift1", np.uint16),
])

# Create a type alias for the structured array
ResultArrayType = NDArray


# @memory.cache
def summarize_data_numba(
    rawdata: NDArray,
    timebase: float,
    peak_samplenumber: int,
    pretrigger_ignore_samples: int,
    nPresamples: int,
) -> ResultArrayType:
    """Summarize one segment of the data file, loading it into cache."""
    rawdata = np.asarray(rawdata)
    is_integer = np.issubdtype(rawdata.dtype, np.integer)
    if not is_integer:
        rawdata = rawdata.astype(np.float64)
    return _summarize_data(rawdata, timebase, peak_samplenumber, pretrigger_ignore_samples, nPresamples, is_integer)


@njit
def _summarize_data(  # noqa: PLR0914
    rawdata: NDArray,
    timebase: float,
    peak_samplenumber: int,
    pretrigger_ignore_samples: int,
    nPresamples: int,
    round_baseline: bool,
) -> ResultArrayType:
    nPulses = rawdata.shape[0]
    nSamples = rawdata.shape[1]

    e_nPresamples = nPresamples - pretrigger_ignore_samples

    # Create the structured array for results
    results = np.zeros(nPulses, dtype=result_dtype)

    # TODO: this currently computes pretrigger mean, pulse average, pulse rms, and peak value, which
    # DASTARD also computes. Re-computing is generally a waste of effort. If it becomes worth
    # removing the redundnacy, you probably want a version of this that skips those (and passes ptm in)

    for j in range(nPulses):
        pulse = rawdata[j, :]
        pretrig_sum = 0.0
        pretrig_rms_sum = 0.0
        ptm = 0.0
        ptrms = 0.0
        pulse_sum = 0.0
        pulse_rms_sum = 0.0
        promptness_sum = 0.0
        peak_value = pulse[0]
        peak_index = 0
        low_idx = -1
        min_value = pulse[0]
        s_prompt = nPresamples + 2
        e_prompt = nPresamples + 8

        for k in range(nSamples):
            signal = pulse[k]

            if signal > peak_value:
                peak_value = signal
                peak_index = k
            min_value = min(min_value, signal)

            if k < e_nPresamples:
                pretrig_sum += signal
                pretrig_rms_sum += signal**2

            if s_prompt <= k < e_prompt:
                promptness_sum += signal

            if k == nPresamples - 1:
                ptm = pretrig_sum / e_nPresamples
                ptrms = np.sqrt(max(pretrig_rms_sum / e_nPresamples - ptm**2, 0.0))
                if signal - ptm > 4.3 * ptrms:
                    e_prompt -= 1
                    s_prompt -= 1
                    results["shift1"][j] = 1
                else:
                    results["shift1"][j] = 0

            if k >= nPresamples - 1:
                pulse_sum += signal
                pulse_rms_sum += signal**2

        results["pretrig_mean"][j] = ptm
        results["pretrig_rms"][j] = ptrms
        baseline = np.floor(ptm + 0.5) if round_baseline else ptm
        if baseline < peak_value:
            peak_value -= baseline
            results["promptness"][j] = (promptness_sum / 6.0 - ptm) / peak_value
            results["peak_value"][j] = peak_value
            results["peak_index"][j] = peak_index
        else:
            results["promptness"][j] = 0.0
            results["peak_value"][j] = 0
            results["peak_index"][j] = 0
        results["min_value"][j] = min_value
        pulse_avg = pulse_sum / (nSamples - nPresamples + 1) - ptm
        results["pulse_average"][j] = pulse_avg
        results["pulse_rms"][j] = np.sqrt(max(pulse_rms_sum / (nSamples - nPresamples + 1) - ptm * pulse_avg * 2 - ptm**2, 0.0))

        low_th = 0.1 * peak_value + ptm
        high_th = 0.9 * peak_value + ptm

        k = nPresamples
        low_value = high_value = pulse[k]
        while k < nSamples:
            signal = pulse[k]
            if signal > low_th:
                low_idx = k
                low_value = signal
                break
            k += 1

        high_value = low_value
        high_idx = -1

        while k < nSamples:
            signal = pulse[k]
            if signal > high_th:
                high_idx = k - 1
                high_value = pulse[high_idx]
                break
            k += 1

        if peak_value <= 0 or high_idx < 0 or high_value <= low_value:
            results["rise_time"][j] = np.nan
        else:
            results["rise_time"][j] = timebase * (high_idx - low_idx) * peak_value / (high_value - low_value)

        if not 0 <= peak_samplenumber <= nSamples - 7:
            results["postpeak_deriv"][j] = np.nan
            continue

        # The following is quite confusing, but it appears to be equivalent to
        # slope = -2 * pulse[peak_samplenumber:-4]
        # slope -= pulse[peak_samplenumber+1:-3]
        # slope += pulse[peak_samplenumber+3:-1]
        # slope += 2*pulse[peak_samplenumber+4:]
        # slope = np.minimum(slope[2:], slope[:-2])
        # results["postpeak_deriv"][j] = 0.1 * np.max(slope)
        # TODO: consider replacing, if the above is not slower?

        f0, f1, f3, f4 = 2, 1, -1, -2
        s0, s1, s2, s3 = (
            pulse[peak_samplenumber],
            pulse[peak_samplenumber + 1],
            pulse[peak_samplenumber + 2],
            pulse[peak_samplenumber + 3],
        )
        s4 = pulse[peak_samplenumber + 4]
        t0 = f4 * s0 + f3 * s1 + f1 * s3 + f0 * s4
        s0, s1, s2, s3 = s1, s2, s3, s4
        s4 = pulse[peak_samplenumber + 5]
        t1 = f4 * s0 + f3 * s1 + f1 * s3 + f0 * s4
        t_max_deriv = np.iinfo(np.int32).min

        for k in range(peak_samplenumber + 6, nSamples):
            s0, s1, s2, s3 = s1, s2, s3, s4
            s4 = pulse[k]
            t2 = f4 * s0 + f3 * s1 + f1 * s3 + f0 * s4

            t3 = min(t2, t0)
            t_max_deriv = max(t_max_deriv, t3)

            t0, t1 = t1, t2

        results["postpeak_deriv"][j] = 0.1 * t_max_deriv

    return results


def pulse_2exp_with_tail(
    t: ArrayLike, t0: float, a_tail: float, tau_tail: float, a: float, tau_rise: float, tau_fall_factor: float, baseline: float
) -> NDArray:
    """Create a pulse shape from two exponentials plus an exponential tail."""
    tt = np.asarray(t) - t0
    tau_fall = tau_rise * tau_fall_factor
    assert tau_fall_factor >= 1
    ttp = np.maximum(tt, 0)

    if tau_fall_factor > 1:
        # location of peak
        delta = (tau_fall_factor - 1) / tau_fall
        t_peak = np.log1p(tau_fall_factor - 1) / delta
        # value at peak
        max_val = -np.exp(-t_peak / tau_fall) * np.expm1(-t_peak * delta)
        shape = -np.exp(-ttp / tau_fall) * np.expm1(-ttp * delta) / max_val
    else:  # tau_fall == tau_rise
        shape = (ttp / tau_rise) * np.exp(1 - ttp / tau_rise)

    return (
        a_tail * np.exp(-(tt - tt[0]) / tau_tail)  # normalized tail
        + a * shape * np.greater(tt, 0)
        + baseline
    )


def fit_pulse_2exp_with_tail(data: ArrayLike, npre: int, dt: float = 1, guess_tau: float | None = None) -> LineModelResult:
    """Fit a pulse shape to data using two exponentials plus an exponential tail."""
    data = np.asarray(data)
    if guess_tau is None:
        guess_tau = dt * len(data) / 5
    model = lmfit.Model(pulse_2exp_with_tail)
    baseline = np.amin(data)
    params = model.make_params(
        t0=npre * dt,
        a_tail=data[0] - baseline,
        baseline=baseline,
        a=np.amax(data) - baseline,
        tau_tail=guess_tau,
        tau_rise=guess_tau,
        tau_fall_factor=2.0,
    )
    params["a_tail"].set(min=0)
    params["a"].set(min=0)
    params["tau_tail"].set(min=dt / 5)
    params["tau_rise"].set(min=dt / 5)
    params["tau_fall_factor"].set(min=1)
    params.add("tau_fall", expr="tau_rise*tau_fall_factor")

    result = model.fit(data, params, t=np.arange(len(data)) * dt)

    return result
