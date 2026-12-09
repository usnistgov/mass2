import numpy as np
import mass2
import polars as pl
from mass2.core.misc import PulseDataFromNumpy

# set seed to control shuffle in the function and random errors in make_truth_ph
rng = np.random.default_rng(1)


def make_truth_ph(
    e,
    e_spurious,
    e_err_scale,
    pfit_gain_truth=np.polynomial.Polynomial([6, -1e-6, -1e-10]),
) -> tuple[np.ndarray, np.ndarray]:
    # return peak heights by inverting a quadratic gain curve and adding energy errors
    cba_truth = pfit_gain_truth.convert().coef
    assert len(cba_truth) == 3

    def energy2ph_truth(energy):
        # ph2energy is equivalent to this with y=energy, x=ph
        # y = x/(c + b*x + a*x^2)
        # so
        # y*c + (y*b-1)*x + a*x^2 = 0
        # and given that we've selected for well formed calibrations,
        # we know which root we want
        c, bb, a = cba_truth * energy
        b = bb - 1
        ph = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
        return ph

    ph_truth_with_err = np.array([energy2ph_truth(ee) + rng.standard_normal() * e_err_scale for ee in e])
    ph_spurious_with_err = np.array([energy2ph_truth(ee) + rng.standard_normal() * e_err_scale for ee in e_spurious])
    ph = np.hstack([ph_truth_with_err, ph_spurious_with_err])
    return ph, ph_truth_with_err


def test_find_optimal_assignment_many() -> None:
    e = np.arange(1000, 9000, 1000)  # energies of "real" peaks
    e_spurious = [
        100,
        500,
        1500,
        1700,
        7900,
        2200,
        2300,
        2400,
        3300,
        3700,
        4500,
    ]  # energies of spurious or fake peaks
    ph, ph_truth_with_err = make_truth_ph(e=e, e_spurious=e_spurious, e_err_scale=10)
    # ph contains pulseheights of both real and spurious with errs,
    # first all the real peaks in e order, then all the spurious peaks in e_spurious order
    # ph_truth_with_err contains pulseheights of only real peaks, sorted to match the order of e
    # from all peaks (ph) find the one corresponding to energies e
    rng.shuffle(ph)  # in place shuffle
    result = mass2.core.rough_cal.find_optimal_assignment2(ph, e, list(map(str, e)))
    # test that assigned peaks match known peaks of energy e
    assert np.allclose(result.ph_assigned, ph_truth_with_err, rtol=0.001)
    assert np.allclose([result.ph2energy(result.energy2ph(ee)) for ee in e], e)


def test_find_optimal_assignment_1() -> None:
    e = np.array([1000])  # energies of "real" peaks
    e_spurious = [
        100,
        500,
        1500,
        1700,
        7900,
        2200,
        2300,
        2400,
        3300,
        3700,
        4500,
    ]  # energies of spurious or fake peaks
    ph, ph_truth_with_err = make_truth_ph(e=e, e_spurious=e_spurious, e_err_scale=10)
    # ph contains pulseheights of both real and spurious with errs
    # ph_truth_with_err contains pulseheights of only real peaks, sorted to match the order of e
    # from all peaks (ph) find the one corresponding to energies e
    result = mass2.core.rough_cal.find_optimal_assignment2(ph, e, list(map(str, e)))
    # test that assigned peaks match known peaks of energy e
    assert np.allclose(result.ph_assigned, ph_truth_with_err, rtol=0.001)
    assert np.allclose([result.ph2energy(result.energy2ph(ee)) for ee in e], e)


def test_find_optimal_assignment_2() -> None:
    e = np.array([1000, 3000])  # energies of "real" peaks
    e_spurious = [
        100,
        500,
        1500,
        1700,
        7900,
        2200,
        2300,
        2400,
        3300,
        3700,
        4500,
    ]  # energies of spurious or fake peaks
    ph, ph_truth_with_err = make_truth_ph(e=e, e_spurious=e_spurious, e_err_scale=10)
    # ph contains pulseheights of both real and spurious with errs
    # ph_truth_with_err contains pulseheights of only real peaks, sorted to match the order of e
    # from all peaks (ph) find the one corresponding to energies e
    result = mass2.core.rough_cal.find_optimal_assignment2(ph, e, list(map(str, e)))
    # test that assigned peaks match known peaks of energy e
    assert np.allclose(result.ph_assigned, ph_truth_with_err, rtol=0.001)
    assert np.allclose([result.ph2energy(result.energy2ph(ee)) for ee in e], e)


def test_find_optimal_assignment_3() -> None:
    e = np.array([1000, 3000, 5000])  # energies of "real" peaks
    e_spurious = [3300, 3700, 4500]  # energies of spurious or fake peaks
    ph, ph_truth_with_err = make_truth_ph(e=e, e_spurious=e_spurious, e_err_scale=10)
    # ph contains pulseheights of both real and spurious with errs
    # ph_truth_with_err contains pulseheights of only real peaks, sorted to match the order of e
    # from all peaks (ph) find the one corresponding to energies e
    result = mass2.core.rough_cal.find_optimal_assignment2(ph, e, list(map(str, e)))
    # test that assigned peaks match known peaks of energy e
    assert np.allclose(result.ph_assigned, ph_truth_with_err, rtol=0.001)
    assert np.allclose([result.ph2energy(result.energy2ph(ee)) for ee in e], e)


def test_rank_3peak_assignments() -> None:
    e = np.array([1000, 3000, 5000])  # energies of "real" peaks
    e_spurious = [2900, 3700, 4500]  # energies of spurious or fake peaks
    ph, ph_truth_with_err = make_truth_ph(e=e, e_spurious=e_spurious, e_err_scale=10)
    df3peak, _dfe = mass2.core.rough_cal.rank_3peak_assignments(ph, e, list(map(str, e)))
    ph_assigned_top_rank = np.array([df3peak["ph0"][0], df3peak["ph1"][0], df3peak["ph2"][0]])
    assert np.allclose(ph_truth_with_err, ph_assigned_top_rank)


def dummy_channel(npulses=100, seed=4, signal=np.zeros(50, dtype=np.int16), ch_num: int = 0) -> mass2.Channel:
    rng = np.random.default_rng(seed)
    n = len(signal)
    noise_traces = np.asarray(rng.standard_normal((npulses, n)) * 20 + 5000, dtype=np.int16)
    pulse_traces = np.outer(rng.uniform(0.8, 1.2, size=npulses), signal).astype(np.int16)
    header_df = pl.DataFrame()
    frametime_s = 1e-5
    df_noise = pl.DataFrame({"pulse": noise_traces})
    noise_ch = mass2.NoiseChannel(df_noise, header_df, frametime_s, PulseDataFromNumpy(noise_traces))
    header = mass2.ChannelHeader(
        "dummy for test",
        data_source=None,
        ch_num=ch_num,
        frametime_s=frametime_s,
        n_presamples=n // 2,
        n_samples=n,
        df=header_df,
    )
    df = pl.DataFrame({"pulse": pulse_traces + noise_traces})
    framer = PulseDataFromNumpy(pulse_traces + noise_traces)
    noise_model = noise_ch.model_noise(n)
    ch = mass2.Channel(df, header, npulses=npulses, noise=noise_model, pulseframer=framer)
    return ch


def test_one_peak_rough_cal_combinatoric() -> None:
    ch = dummy_channel(signal=np.ones(50, dtype=np.int16) * 100)
    ch = ch.summarize_pulses()
    ch = ch.rough_cal_combinatoric(["AlKAlpha"], "peak_value", calibrated_col="energy_peak_value", ph_smoothing_fwhm=5)


def test_one_peak_rough_cal_combinatoric_height_info() -> None:
    ch = dummy_channel(signal=np.ones(50, dtype=np.int16) * 100)
    ch = ch.summarize_pulses()
    ch = ch.rough_cal_combinatoric_height_info(
        ["AlKAlpha"], [[1]], "peak_value", calibrated_col="energy_peak_value", ph_smoothing_fwhm=5
    )


def test_two_peak_rough_cal_combinatoric() -> None:
    """When two peaks happen to have a gain that grows with energy, you will get an energy assignment
    that extrapolates to zero gain for negative-size pulses. This is fine, but it is NOT fine to
    cut pulses that exceed that value (as ALL pulses will exceed it). Tests for issue #95."""
    signal = np.zeros(50, dtype=np.int16)
    signal[25:] = 1000
    chA = dummy_channel(signal=signal).summarize_pulses()
    chB = dummy_channel(signal=signal * 2).summarize_pulses()
    df = pl.concat([chA.df, chB.df])

    ch = mass2.Channel(df, chA.header, npulses=len(df), noise=chA.noise)
    # Try to calibrate with 2 peaks, like with ^153Gd data
    ch = ch.rough_cal_combinatoric([100, 180], "pulse_average", calibrated_col="energy_pulse_average", ph_smoothing_fwhm=5)  # ty: ignore[invalid-argument-type]
    step = ch.steps[-1]
    assert isinstance(step, mass2.core.rough_cal.RoughCalibrationStep)
    assignment = step.assignment_result
    assert assignment is not None
    assert assignment.phzerogain() < 0
    df_good = ch.df.filter(ch.good_expr)
    assert len(df_good) > 0


def test_find_optimal_assignment_height_info_ragged() -> None:
    ph = np.array([1000.0, 1500.0, 2000.0, 1700.0])
    e = np.array([2000.0, 3000.0, 4000.0])
    _, pha = mass2.core.rough_cal.find_optimal_assignment_height_info(ph, e, [[0, 1], [1], [2, 3]])
    assert np.array_equal(pha, [1000.0, 1500.0, 2000.0])


def test_rough_cal_drop_debug_keeps_energy2ph() -> None:
    signal = np.zeros(50, dtype=np.int16)
    signal[25:] = 1000
    chA = dummy_channel(signal=signal).summarize_pulses()
    chB = dummy_channel(signal=signal * 2).summarize_pulses()
    df = pl.concat([chA.df, chB.df])
    ch = mass2.Channel(df, chA.header, npulses=len(df), noise=chA.noise)
    ch = ch.rough_cal_combinatoric([100, 180], "pulse_average", calibrated_col="energy_pulse_average", ph_smoothing_fwhm=5)  # ty: ignore[invalid-argument-type]
    step = ch.steps[-1]
    assert isinstance(step, mass2.core.rough_cal.RoughCalibrationStep)
    assert np.isclose(step.drop_debug().energy2ph(150.0), step.energy2ph(150.0))
    assert np.isclose(step.ph2energy(step.drop_debug().energy2ph(150.0)), 150.0)


def test_find_optimal_assignment_height_info_two_lines() -> None:
    ph = np.array([5000.0, 2000.0, 3000.0])
    e = np.array([2000.0, 3000.0])
    _, pha = mass2.core.rough_cal.find_optimal_assignment_height_info(ph, e, [[0], [1]])
    assert np.array_equal(pha, [2000.0, 3000.0])
    _, pha = mass2.core.rough_cal.find_optimal_assignment_height_info(ph, e, [[0, 1, 2], [0, 1, 2]])
    assert np.array_equal(pha, [2000.0, 5000.0])


def test_find_optimal_assignment2_unsorted_energies() -> None:
    ph = np.array([5964.4, 8920.0, 2991.06, 1234.0])
    e = np.array([6000.0, 3000.0, 9000.0])
    expected = np.array([3000.0, 6000.0, 9000.0])
    result = mass2.core.rough_cal.find_optimal_assignment2(ph, e, ["b", "a", "c"])
    assert np.allclose(result.ph2energy(np.array([2991.06, 5964.4, 8920.0])), expected, atol=1)
    assert list(result.names_target) == ["a", "b", "c"]
    result = mass2.core.rough_cal.find_optimal_assignment2_height_info(ph, e, ["b", "a", "c"], [[2], [1], [3]])
    assert np.allclose(result.ph2energy(np.array([2991.06, 5964.4, 8920.0])), expected, atol=1)
    assert list(result.names_target) == ["a", "b", "c"]


def test_find_best_residual_among_all_possible_assignments2_unsorted_energies() -> None:
    e_true = np.array([3000.0, 4500.0, 6000.0, 8000.0])
    ph_true = 2 * e_true * (1 - e_true / 40000)
    ph = np.hstack([ph_true, [1234.0, 20000.0]])
    result = mass2.core.rough_cal.find_best_residual_among_all_possible_assignments2(ph, e_true[[2, 0, 3, 1]], ["c", "a", "d", "b"])
    assert np.allclose(result.ph2energy(ph_true), e_true, atol=5)
    assert list(result.names_target) == ["a", "b", "c", "d"]
    assert np.allclose(result.ph_assigned, ph_true)
