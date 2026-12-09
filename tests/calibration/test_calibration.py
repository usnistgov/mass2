"""
Test code for mass2.calibration.

18 May 2016
Galen O'Neil
"""

import pytest
import numpy as np
import h5py
import os
import mass2
from mass2.calibration import EnergyCalibrationMaker, EnergyCalibration, Curvetypes


def basic_nonlinearity(e: np.ndarray | float) -> np.ndarray:
    return e**0.8


def basic_factory(npoints=10):
    energy = np.linspace(3000, 6000, npoints)
    ph = basic_nonlinearity(energy)
    return EnergyCalibrationMaker.init(ph, energy)


def compare_curves(curvetype1, use_approximation1, curvetype2, use_approximation2, npoints=10):
    factory = basic_factory(npoints)
    cal1 = factory.make_calibration(curvetype1, use_approximation1)
    cal2 = factory.make_calibration(curvetype2, use_approximation2)

    # Careful here: don't use a point in linspace(3000,6000,npoints),
    # or you'll get exact agreement when you don't expect/want it.
    refenergy = 5100.0
    aref = np.asarray([refenergy])
    ph1 = cal1.energy2ph(refenergy)
    ph2 = cal2.energy2ph(refenergy)
    e1 = cal1.ph2energy(basic_nonlinearity(aref))
    e2 = cal2.ph2energy(basic_nonlinearity(aref))
    doe1 = factory.drop_one_errors(curvetype1, use_approximation1)
    doe2 = factory.drop_one_errors(curvetype2, use_approximation2)
    return ph1, e1, doe1, ph2, e2, doe2, cal1, cal2


class TestLineDatabase:
    @staticmethod
    def test_synonyms():
        """Test that there are multiple equivalent synonyms for the K-alpha1 line."""
        E = mass2.STANDARD_FEATURES
        e = E["MnKAlpha"]
        for name in ("MnKA", "MnKA1", "MnKL3", "MnKAlpha1"):
            assert e == E[name]

    @staticmethod
    def test_check_elements():
        """Check that elements appear in the list that were absent before 2017."""
        E = mass2.STANDARD_FEATURES
        for element in ("U", "Pr", "Ar", "Pt", "Au", "Hg"):
            assert E[f"{element}KAlpha"] > 0.0
        assert E["MnKAlpha1"] > E["MnKAlpha2"]


@pytest.mark.filterwarnings("ignore:divide by zero encountered")
class TestJoeStyleEnergyCalibration:
    @staticmethod
    def test_copy_equality():
        """Test that any deep-copied calibration object is equivalent."""
        factory = basic_factory()
        for curvetype in Curvetypes:
            for use_approximation in [True, False]:
                print(curvetype, use_approximation, "DDDDDD")
                cal1 = factory.make_calibration(curvetype, use_approximation)
                cal2 = cal1.copy()
                ph1, e1 = cal1.energy2ph(5000), cal1.ph2energy(5000)
                ph2, e2 = cal2.energy2ph(5000), cal2.ph2energy(5000)
                # drop1e, drop1err = cal1.drop_one_errors()
                # drop2e, drop2err = cal2.drop_one_errors()
                assert e1 == e2
                assert ph1 == ph2

    @staticmethod
    def test_loglog_exact_diff():
        # loglog=True makes use_zerozero not matter
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LOGLOG,
            use_approximation1=False,
            curvetype2=Curvetypes.LINEAR,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_loglog_approx_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LOGLOG,
            use_approximation1=True,
            curvetype2=Curvetypes.LINEAR,
            use_approximation2=True,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_zerozero_exact_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LINEAR_PLUS_ZERO,
            use_approximation1=False,
            curvetype2=Curvetypes.LINEAR,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_zerozero_approx_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LINEAR_PLUS_ZERO,
            use_approximation1=True,
            curvetype2=Curvetypes.LINEAR,
            use_approximation2=True,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_approx_loglog_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LOGLOG,
            use_approximation1=True,
            curvetype2=Curvetypes.LOGLOG,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_approx_zerozero_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LINEAR_PLUS_ZERO,
            use_approximation1=True,
            curvetype2=Curvetypes.LINEAR_PLUS_ZERO,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_approx_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.LINEAR,
            use_approximation1=True,
            curvetype2=Curvetypes.LINEAR,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_gain_invgain_diff():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.GAIN,
            use_approximation1=True,
            curvetype2=Curvetypes.INVGAIN,
            use_approximation2=False,
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_gain_loglog_2pts():
        ph1, e1, (_drop1e, drop1err), ph2, e2, (_drop2e, drop2err), _cal1, _cal2 = compare_curves(
            curvetype1=Curvetypes.GAIN, use_approximation1=False, curvetype2=Curvetypes.LOGLOG, use_approximation2=False, npoints=3
        )
        assert ph1 != ph2
        assert e1 != e2
        assert not all(drop1err == drop2err)

    @staticmethod
    def test_basic_conversions():
        factory = basic_factory()
        cal1 = factory.make_calibration()
        for energy in np.linspace(3500, 5500, 10):
            ph = basic_nonlinearity(energy)
            assert ph == pytest.approx(cal1.energy2ph(energy), abs=0.1)
            assert energy == pytest.approx(cal1.ph2energy(ph), abs=0.1)

    @staticmethod
    def test_notlog_ph():
        factory = basic_factory()
        cal1 = factory.make_calibration(curvename=Curvetypes.LINEAR_PLUS_ZERO, approximate=True)
        for energy in np.linspace(3500, 5500, 10):
            ph = basic_nonlinearity(energy)
            assert energy == pytest.approx(cal1.ph2energy(ph), abs=10)

    @staticmethod
    def test_unordered_entries():
        energy = np.array([6000, 3000, 4500, 4000, 5000, 5500], dtype=float)
        ph = basic_nonlinearity(energy)
        dph = ph * 1e-3
        de = energy * 1e-3
        names = [str(e) for e in energy]
        energy.flags.writeable = False
        factory = EnergyCalibrationMaker(ph, energy, dph, de, names)
        assert np.all(np.diff(factory.ph) > 0)
        assert factory.names == [str(e) for e in np.sort(energy)]
        assert energy[0] == 6000 and ph[0] == basic_nonlinearity(6000.0) and names[0] == "6000.0"
        cal1 = factory.make_calibration(Curvetypes.GAIN, True)
        cal1(np.array([2200, 4200, 4400], dtype=float))

    @staticmethod
    def test_nonmonotonic_fail():
        "Check that issue 216 is fixed: non-monotone {E,PH} pairs should cause exceptions."
        energy = np.array([6000, 3000, 4500, 4000], dtype=float)
        ph = np.array([3000, 6000, 4500, 5000], dtype=float)
        dph = ph * 1e-3
        de = energy * 1e-3
        names = len(ph) * [""]
        with pytest.raises(Exception):
            factory = EnergyCalibrationMaker(ph, energy, dph, de, names)
            factory.make_calibration(curvename=Curvetypes.GAIN, approximate=True)

    @staticmethod
    def test_save_and_load_to_hdf5(tmp_path):
        factory = basic_factory()
        fname = tmp_path / "cal.hdf5"
        for ctype in (Curvetypes.LOGLOG, Curvetypes.GAIN):
            cal1 = factory.make_calibration(curvename=ctype)
            with h5py.File(fname, "w") as h5:
                grp = h5.require_group("calibration")
                cal1.save_to_hdf5(grp, "cal1")
                cal2 = mass2.calibration.EnergyCalibration.load_from_hdf5(grp, "cal1")
                assert len(grp.keys()) == 1
            assert all(cal1.ph == cal2.ph)
            assert all(cal1.energy == cal2.energy)
            assert cal1.names == cal2.names
            assert all(cal1.dph == cal2.dph)
            assert all(cal1.de == cal2.de)
            assert cal1.curvename == cal2.curvename
            assert cal1.approximating == cal2.approximating
            os.remove(fname)

    @staticmethod
    def test_negative_inputs():
        """Negative or zero pulse-heights shouldn't produce NaN or Inf energies, except in loglog cal."""
        factory = basic_factory()

        ph = np.arange(-10, 10, dtype=float) * 1000.0
        for ct in Curvetypes:
            if ct == Curvetypes.LOGLOG:
                continue
            cal = factory.make_calibration(ct, approximate=True)
            e = cal(ph)
            print(ct, e)
            assert not any(np.isnan(e))
            assert not any(np.isinf(e))

    @staticmethod
    def test_pre_gprcal():
        "Test the pre-2021 calibration still works"
        ph = np.array([
            17157.08056038,
            18532.35241609,
            18667.38206583,
            19942.89858008,
            20181.77187566,
            21382.23254964,
            21727.54556571,
            22848.99053659,
            23300.78419074,
            24340.78447936,
            24899.9448867,
            25239.423792,
            26526.9605488,
            28420.90655636,
            29111.86088393,
        ])
        e = np.array([
            5414.8045,
            5898.801,
            5946.823,
            6404.0062,
            6490.585,
            6930.378,
            7058.175,
            7478.2521,
            7649.445,
            8047.8227,
            8264.775,
            8398.242,
            8905.413,
            9672.575,
            9964.133,
        ])
        dph = np.array([
            0.07974264,
            0.12733291,
            0.1818605,
            0.10211174,
            0.25735167,
            0.05803863,
            0.28282476,
            0.07275278,
            0.17837849,
            0.0820041,
            0.22199391,
            0.54440676,
            0.26877157,
            2.36176241,
            1.74482802,
        ])
        de = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
        factory = mass2.calibration.EnergyCalibrationMaker.init(ph, e, dph, de)
        cal = factory.make_calibration(curvename=Curvetypes.GAIN, approximate=True)
        assert (np.abs(cal(ph) - e) < 0.9 * dph).all()

        # Test for a problem in extrapolated gain that I had: gain was extrapolated with zero slope!
        g1k = 10000 / cal(10000)
        g4k = 40000 / cal(40000)
        assert g1k > 3.2
        assert g4k < 2.9

    @staticmethod
    def test_monotonic():
        "Generate 2 cal curves: cal1 is monotonic; cal2 is not. Verify this."
        names = ["CKAlpha", "NKAlpha", "OKAlpha", "FeLAlpha1", "NiLAlpha1", "CuLAlpha1"]
        e = np.array([mass2.STANDARD_FEATURES[n] for n in names])
        ph1 = e * 10 / (1 + e / 2500)
        ph2 = ph1.copy()
        ph2[5] *= (ph2[5] / ph2[4]) ** (-0.85)
        factory1 = mass2.calibration.EnergyCalibrationMaker(ph1, e, ph1 * 1e-4, np.zeros_like(e), names)
        factory2 = mass2.calibration.EnergyCalibrationMaker(ph2, e, ph2 * 1e-4, np.zeros_like(e), names)
        cal1 = factory1.make_calibration(Curvetypes.GAIN)
        cal2 = factory2.make_calibration(Curvetypes.GAIN)
        assert cal1.ismonotonic
        assert not cal2.ismonotonic


def test_loggain_calibration():
    """Test for regression of issue 168 [https://github.com/usnistgov/mass2/issues/168]

    We were getting unreasonably tiny predicted cal-curve uncertainties when using log-gain curves.
    """
    rng = np.random.default_rng(seed=4122)
    e = np.linspace(3000, 6000, 12)
    ph = e * (1 + 0.001 * rng.standard_normal(size=len(e)))
    dph = e * 0.001
    names = [f"line{i:2d}" for i in range(len(e))]
    maker = mass2.calibration.EnergyCalibrationMaker(ph=ph, energy=e, dph=dph, de=dph * 0.1, names=names)

    # The cal uncertainty's absolute mean should be at least 20% of the actual anchor point uncertainty.
    # First test this on the loggain curve type--the one that kicked off issue 168.
    cal = maker.make_calibration_loggain(approximate=True)
    e2 = np.linspace(3000, 6000, 101)
    cal_uncert = cal.energy2uncertainty(e2)
    assert np.abs(cal_uncert).mean() > dph.mean() * 0.2

    # Now try all curve types
    for ct in mass2.calibration.energy_calibration.Curvetypes:
        cal = maker.make_calibration(curvename=ct, approximate=True)
        cal_uncert = cal.energy2uncertainty(e2)
        assert np.abs(cal_uncert).mean() > dph.mean() * 0.2


def test_trivial_calibrator():
    """Test for EnergyCalibration.trivial_calibrator"""
    cal = EnergyCalibration.trivial_calibrator()
    rng = np.random.default_rng()

    x = rng.uniform(0.0, 10000.0, size=30)
    y = cal(x)
    assert np.all(x == y)


def test_stepwise_cal():
    ph = np.load("tests/calibration/example_uncalibrated_data.npy")
    plan = [("NiLAlpha1", None, None), ("FeLAlpha1", 650, 800), ("OKAlpha", 450, 600), (("NKAlpha", "CKAlpha"), 200, 450)]

    cal = mass2.core.rough_cal.learn_stepwise_cal(ph, plan, fwhm_pulse_height_units=10)
    expectedPH = np.array([2296, 2992.8, 3658.7, 4372.3, 4814.0])
    assert np.allclose(expectedPH, cal.ph, atol=0.06)
    expectedE = np.array([277, 392.4, 524.9, 704.8, 851.47])
    assert np.allclose(expectedE, cal.energy, atol=0.06)


def test_stepwise_cal_numpy_energies():
    ph = np.load("tests/calibration/example_uncalibrated_data.npy")
    plan = [("NiLAlpha1", None, None), ("FeLAlpha1", 650, 800), ("OKAlpha", 450, 600), (("NKAlpha", "CKAlpha"), 200, 450)]
    expected = mass2.core.rough_cal.learn_stepwise_cal(ph, plan, fwhm_pulse_height_units=10)
    for t in (np.int64, np.float32):
        e = t(mass2.STANDARD_FEATURES["NiLAlpha1"])
        cal = mass2.core.rough_cal.learn_stepwise_cal(ph, [(e, None, None)] + plan[1:], fwhm_pulse_height_units=10)  # ty: ignore[invalid-argument-type]
        assert np.allclose(expected.ph, cal.ph, atol=0.5)


def test_explicit_zero_anchor():
    x = np.array([0.0, 1000, 2000, 3000])
    y = np.array([0.0, 1100, 2400, 3900])
    maker = EnergyCalibrationMaker.init(x, y, dph=[1.0] * 4, de=[0.1] * 4, names=["zero", "a", "b", "c"])
    q = np.array([500.0, 1500.0, 2500.0])
    for addzero in (False, True):
        cal = maker.make_calibration_linear(addzero=addzero)
        assert cal(q) == pytest.approx([535.0, 1720.0, 3135.0])
        assert cal.energy2ph(cal(q)) == pytest.approx(q, abs=1e-3)
