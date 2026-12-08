"""
Test code for mass2.calibration.algorithms.
"""

import pytest
from pytest import approx
import numpy as np
import mass2
from mass2.calibration.algorithms import find_opt_assignment, find_local_maxima, build_fit_ranges, build_fit_ranges_ph, multifit
from mass2.calibration.energy_calibration import EnergyCalibrationMaker
import itertools

rng = np.random.default_rng(2)


def test_find_opt_assignment():
    known_energies = np.array([3100, 3200, 3300, 3600, 4000, 4500, 5200, 5800, 6500, 8300, 9200, 10200])
    ph = known_energies**0.95
    combos = itertools.combinations(range(len(ph)), 8)
    tries = 0
    passes = 0
    for combo in combos:
        tries += 1
        inds = np.array(combo)
        _name_e, energies_out, opt_assignments = find_opt_assignment(ph, known_energies[inds])
        if np.array_equal(energies_out, known_energies[inds]) and np.array_equal(np.asarray(opt_assignments), ph[inds]):
            passes += 1
    assert passes > tries * 0.9


def test_find_local_maxima():
    rng = np.random.default_rng(100)
    ph = rng.standard_normal(10000) + 7000
    ph = np.hstack((ph, rng.standard_normal(5000) + 4000))
    ph = np.hstack((ph, rng.standard_normal(1000) + 1000))
    local_maxima, _ = find_local_maxima(ph, 10)
    local_maxima, _peak_heights = find_local_maxima(ph, 10)
    rounded = np.round(local_maxima)
    assert all(rounded[:3] == np.array([7000, 4000, 1000]))


def test_build_fit_ranges():
    known_energies = np.array([1000, 2000, 2050, 3000])
    factory = EnergyCalibrationMaker.init(0.1 * known_energies, known_energies)
    cal1 = factory.make_calibration(approximate=False)

    # this call asks for fit ranges at each known energy, and asks to avoid the line at 3050,
    # uses cal1 for the apprixmate calibraiton and asks for 100 eV wide fit ranges
    eout, fit_lo_hi_energy, _slopes_de_dph = build_fit_ranges(known_energies, [3050], cal1, 100)
    assert np.array_equal(eout, known_energies)
    assert len(fit_lo_hi_energy) == len(known_energies)
    lo, hi = fit_lo_hi_energy[0]
    assert lo == approx(950)
    assert hi == approx(1050)
    lo, hi = fit_lo_hi_energy[1]
    assert lo == approx(1950)
    assert hi == approx(2025)
    lo, hi = fit_lo_hi_energy[2]
    assert lo == approx(2025)
    assert hi == approx(2100)
    lo, hi = fit_lo_hi_energy[3]
    assert lo == approx(2950)
    assert hi == approx(3025)


@pytest.mark.parametrize("curve", ["loglog", "gain", "invgain", "loggain", "linear"])
def test_build_fit_ranges_slopes_are_floats(curve):
    known_energies = np.array([1000.0, 2000.0, 3000.0])
    maker = EnergyCalibrationMaker.init(0.1 * known_energies, known_energies)
    cal = getattr(maker, f"make_calibration_{curve}")()
    _, _, slopes_de_dph = build_fit_ranges(known_energies, [], cal, 100)
    for slope in slopes_de_dph:
        assert isinstance(slope, float)
        assert slope == approx(10, rel=1e-6)


def test_build_fit_ranges_ph():
    known_energies = np.array([1000, 2000, 2050, 3000])
    factory = EnergyCalibrationMaker.init(0.1 * known_energies, known_energies)
    cal1 = factory.make_calibration(approximate=False)

    # this call asks for fit ranges at each known energy, and asks to avoid the line at 3050,
    # uses cal1 for the apprixmate calibraiton and asks for 100 eV wide fit ranges
    eout, fit_lo_hi_energy, _slopes_de_dph = build_fit_ranges_ph(known_energies, [3050], cal1, 100)
    assert np.array_equal(eout, known_energies)
    assert len(fit_lo_hi_energy) == len(known_energies)
    lo, hi = fit_lo_hi_energy[0]
    assert lo == approx(950 * 0.1)
    assert hi == approx(1050 * 0.1)
    lo, hi = fit_lo_hi_energy[1]
    assert lo == approx(1950 * 0.1)
    assert hi == approx(2025 * 0.1)
    lo, hi = fit_lo_hi_energy[2]
    assert lo == approx(2025 * 0.1)
    assert hi == approx(2100 * 0.1)
    lo, hi = fit_lo_hi_energy[3]
    assert lo == approx(2950 * 0.1)
    assert hi == approx(3025 * 0.1)


def test_complete():
    # generate pulseheights from known spectrum
    num_samples = {k: 1000 * (k + 1) for k in range(5)}
    line_names = ["MnKAlpha", "MnKBeta", "CuKAlpha", "TiKAlpha", "FeKAlpha"]
    spect = {i: mass2.spectra[n] for (i, n) in enumerate(line_names)}
    e = []
    for k, s in spect.items():
        e.extend(s.rvs(size=num_samples[k], instrument_gaussian_fwhm=k + 3.0, rng=rng))
    e = np.array(e)
    e = e[e > 0]  # The wide-tailed distributions will occasionally produce negative e. Bad!
    ph = 2 * e**0.9

    smoothing_res_ph = 20
    lm, _lm_heights = find_local_maxima(ph, smoothing_res_ph)
    line_names = ["MnKAlpha", "MnKBeta", "CuKAlpha", "TiKAlpha", "FeKAlpha"]

    lines: list[str | float] = list(line_names)
    _names_e, energies_opt, ph_opt = find_opt_assignment(lm, lines)
    ph_opt = np.asarray(ph_opt, dtype=float)
    energies_opt = np.asanyarray(energies_opt)

    z = np.zeros_like(energies_opt)
    factory = EnergyCalibrationMaker(ph_opt, energies_opt, z, z, line_names)
    approxcal = factory.make_calibration(approximate=False)

    _, fit_lo_hi, slopes_de_dph = build_fit_ranges_ph(energies_opt, tuple(), approxcal, 100)
    binsize_ev = 1.0
    results = multifit(ph, line_names, fit_lo_hi, np.ones_like(slopes_de_dph) * binsize_ev, slopes_de_dph, hide_deprecation=True)  # ty: ignore[invalid-argument-type]
    assert results is not None


def test_multifit_gaussian_lines():
    r = np.random.default_rng(1)
    gain, e0 = 0.5, mass2.STANDARD_FEATURES["CaKAlpha"]
    ph = gain * (e0 + r.normal(0, 6.0 / np.sqrt(8 * np.log(2)), 20000))
    ref = np.std(ph / gain) * np.sqrt(8 * np.log(2))
    for line in ("CaKAlpha", e0):
        out = multifit(ph, [line], [(gain * (e0 - 50), gain * (e0 + 50))], [0.5], [1 / gain])  # ty: ignore[invalid-argument-type]
        assert out["eres"][0] == approx(ref, abs=0.1)


def test_singlefit_keeps_given_model():
    line = mass2.spectra["MnKAlpha"]
    ph = 0.5 * line.rvs(20000, 4, rng=np.random.default_rng(2))
    model = line.model(has_tails=True, prefix="mn_")
    result = mass2.calibration.algorithms.singlefit(ph, model, 0.5 * 5700, 0.5 * 5960, 0.25, 0.5)
    assert "mn_tail_frac" in result.params
    assert result.params["mn_dph_de"].value == 0.5 and not result.params["mn_dph_de"].vary
