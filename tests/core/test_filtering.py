import numpy as np
import scipy as sp
import pytest

from mass2.core import Filter, FilterMaker, ARNoiseWhitener, EmpiricalToeplitzNoiseModel

rng = np.random.default_rng(7384)

_TEST_DT = 4e-6


def make_trivial_model(pulse_length: int, sample_rate: float = 1 / _TEST_DT) -> ARNoiseWhitener:
    return ARNoiseWhitener.white_noise(pulse_length, sample_rate=sample_rate)


def ATSF(pulse, npre, noise, sample_time_sec, peak=0.0, f_3db=None, cut_pre=0, cut_post=0):
    assert pulse.shape[1] == 2
    maker = FilterMaker(pulse[:, 0], npre, noise, dt_model=pulse[:, 1], sample_time_sec=sample_time_sec, peak=peak)
    return maker.compute_ats(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)


def test_ATSF():
    """Test the simple ATSF filter computation does not error, and is insensitive to DC."""
    nSamples = 100
    nPresamples = 50
    nPost = nSamples - nPresamples

    # Some fake data, fake noise, and a fake noise spectrum
    pulse_like = np.append(np.zeros(nPresamples), np.linspace(nPost - 1, 0, nPost))
    deriv_like = np.append(np.zeros(nPresamples), -np.ones(nPost))
    pulse = np.column_stack((pulse_like, deriv_like))

    noise_model = make_trivial_model(nSamples, 1 / _TEST_DT)
    f = ATSF(pulse, nPresamples, noise_model, _TEST_DT)
    assert np.isclose(f.values.sum(), 0)

    maker = FilterMaker(pulse_like, nPresamples, noise_model, dt_model=deriv_like, sample_time_sec=_TEST_DT, peak=np.max(pulse_like))

    for computer in (maker.compute_ats, maker.compute_fourier):
        filter_to_test = computer(f_3db=None)
        assert isinstance(filter_to_test, Filter)
        assert filter_to_test.values.sum() == pytest.approx(0.0, abs=1e-8), f"{filter_to_test} failed DC test w/o lowpass"

        filter_to_test = computer(f_3db=1e4)
        assert isinstance(filter_to_test, Filter)
        assert filter_to_test.values.sum() == pytest.approx(0.0, abs=1e-8), f"{filter_to_test} failed DC test w/ f_3db"


def test_dc_insensitive():
    """When f_3db or fmax applied, filter should not become DC-sensitive.
    Tests for issue #176."""
    nSamples = 100
    nPresamples = 50
    nPost = nSamples - nPresamples

    # Some fake data, fake noise, and a fake noise spectrum
    pulse_like = np.append(np.zeros(nPresamples), np.linspace(nPost - 1, 0, nPost))
    deriv_like = np.append(np.zeros(nPresamples), -np.ones(nPost))

    noise_model = make_trivial_model(nSamples, 1 / _TEST_DT)
    maker = FilterMaker(pulse_like, nPresamples, noise_model, dt_model=deriv_like, sample_time_sec=_TEST_DT, peak=np.max(pulse_like))

    def compute_5lag_noexp(f_3db=None, fmax=None):
        expmodel = np.exp(-np.linspace(0, 1, nSamples - 4))
        return maker.compute_constrained_5lag(expmodel, f_3db=f_3db, fmax=fmax)

    for computer in (maker.compute_ats, maker.compute_fourier, maker.compute_5lag, compute_5lag_noexp, maker.compute_1lag):
        filter_to_test = computer(f_3db=None, fmax=None)
        std = np.median(np.abs(filter_to_test.values))
        mean = filter_to_test.values.mean()
        assert mean == pytest.approx(0, abs=1e-9 * std), f"{filter_to_test} failed DC test w/o lowpass"

        filter_to_test = computer(f_3db=1e4, fmax=None)
        mean = filter_to_test.values.mean()
        assert mean == pytest.approx(0, abs=1e-9 * std), f"{filter_to_test} failed DC test w/ f_3db"

        filter_to_test = computer(f_3db=None, fmax=1e4)
        mean = filter_to_test.values.mean()
        assert mean == pytest.approx(0, abs=1e-9 * std), f"{filter_to_test} failed DC test w/ fmax"


def test_constrained_filtering():  # noqa: PLR0914
    """Make sure that filters are insensitive to a given exponential when required (but not in general)
    and also general constraints"""
    nSamples = 100
    nPresamples = 50
    nPost = nSamples - nPresamples

    # Some fake data, fake noise, and a fake noise spectrum
    pulse_like = np.append(np.zeros(nPresamples), np.linspace(nPost - 1, 0, nPost))
    deriv_like = np.append(np.zeros(nPresamples), -np.ones(nPost))

    noise_model = make_trivial_model(nSamples, 1 / _TEST_DT)
    maker = FilterMaker(pulse_like, nPresamples, noise_model, dt_model=deriv_like, sample_time_sec=_TEST_DT, peak=np.max(pulse_like))

    # Make a data vector with decaying exponental exp(-t/tau) and filters orthogonal to that
    tau = 0.001
    expdata = 100 * np.exp(-np.linspace(0, (nSamples - 1) * _TEST_DT / tau, nSamples))
    expmodel = expdata[2:-2]
    f_usual = maker.compute_5lag()
    f_noexp = maker.compute_5lag_noexp(tau)
    f_constrained5 = maker.compute_constrained_5lag(expmodel)
    f_constrained1 = maker.compute_constrained_1lag(expdata)

    assert f_usual.filter_records(expdata)[0] != pytest.approx(0, abs=1e-4), "compute_5lag is insensitive to an exponential"
    assert f_noexp.filter_records(expdata)[0] == pytest.approx(0, abs=1e-7), "compute_5lag_noexp is sensitive to an exponential"
    msg1 = "compute_constrained_5lag is sensitive to an exponential"
    msg2 = "compute_constrained_1lag is sensitive to an exponential"
    assert f_constrained5.filter_records(expdata)[0] == pytest.approx(0, abs=1e-7), msg1
    assert f_constrained1.filter_records(expdata)[0] == pytest.approx(0, abs=1e-7), msg2

    # Now make multiple exponential constraints
    insensitive_models = [expdata, expdata**1.5, (expdata / 10) ** 2]
    constraints = np.column_stack([m[2:-2] for m in insensitive_models])
    f_constrained = maker.compute_constrained_5lag(constraints)
    msg1 = "compute_5lag is unexpectedly insensitive to an arbitrary shape"
    msg2 = "compute_constrained_5lag is sensitive to constraint"
    for i, vec in enumerate(insensitive_models):
        assert f_usual.filter_records(vec)[0] != pytest.approx(0, abs=1e-4), msg1 + f" for constraint #{i}"
        assert f_constrained.filter_records(vec)[0] == pytest.approx(0, abs=1e-7), msg2 + f" for constraint #{i}"

    # And add a non-exponential constraint. This won't be strictly insensitive when we 5-lag filter it.
    # But it _will_ have zero inner product with the shortened-by-4 model. So test only that
    insensitive_models.append(200 * np.cos(np.linspace(0, 7, nSamples)))
    constraints = np.column_stack((constraints, insensitive_models[-1][2:-2]))
    f_constrained = maker.compute_constrained_5lag(constraints)
    for i, vec in enumerate(constraints.T):
        msg2 = f"compute_constrained_5lag filter values are not orthogonal to constraint # {i}"
        assert f_constrained.values @ vec == pytest.approx(0, abs=1e-7), msg2


def test_no_concrete_baseFilter():
    "Make sure that mass2.core.Filter is an abstract base class, can't be instantiated directly."
    with pytest.raises(TypeError):
        _ = Filter(np.zeros(100), 100.0, 100.0, 100.0, 100.0, 0, None, None)  # type: ignore


def test_VoverdV():  # noqa: PLR0914
    rng = np.random.default_rng(7385)
    Nsamp = 300
    Npulses = 2000

    train_len = 4 * Nsamp
    t_train = np.arange(train_len)
    acorr_train = 10 * np.exp(-t_train / 50) + 5 * np.exp(-t_train / 300)
    acorr_train[0] *= 3
    L_train = sp.linalg.cholesky(sp.linalg.toeplitz(acorr_train), lower=True)
    train_noise = (L_train @ rng.standard_normal((train_len, 250))).T

    t = np.arange(Nsamp // 2)
    pulse = np.exp(-t / 100) - np.exp(-t / 15)
    pulse /= pulse.max()
    pulse = np.hstack((np.zeros(Nsamp - len(pulse)), pulse))
    peak = 1000

    # Independent out-of-sample fake pulses using the top-left Cholesky block
    eval_noise = (L_train[:Nsamp, :Nsamp] @ rng.standard_normal((Nsamp, Npulses))).T
    fake_pulses = eval_noise + peak * pulse

    # Filter using mass2 FilterMaker and an EmpiricalToeplitzNoiseModel AND an ARNoiseWhitener
    acorr = acorr_train[:Nsamp]
    noise_model1 = EmpiricalToeplitzNoiseModel(acorr, Nsamp, sample_rate=1e5)
    noise_model2 = ARNoiseWhitener(train_noise, Nsamp, max_order=64, sample_rate=1e5)

    for noise_model in (noise_model1, noise_model2):
        print(f"{noise_model.model_autocorrelation(3, normalize=False)}")
        fm = FilterMaker(pulse, Nsamp // 2, noise_model, None, peak=peak)
        filter5lag = fm.compute_5lag()
        assert filter5lag.values.sum() == pytest.approx(0.0, abs=1e-12)
        assert filter5lag.values @ (peak * pulse[2:-2]) == pytest.approx(peak, rel=0.001)
        noise_filt, phase = filter5lag.filter_records(fake_pulses)
        assert noise_filt.mean() == pytest.approx(peak, rel=0.01)
        predictedvar = filter5lag.variance
        dV = np.sqrt(8 * np.log(2) * predictedvar)
        actualdV = (8 * np.log(2) * np.var(noise_filt, ddof=1)) ** 0.5
        print(f"{dV=} {actualdV=} {predictedvar} {np.var(noise_filt, ddof=1)}")
        assert filter5lag.predicted_v_over_dv == pytest.approx(peak / dV, rel=0.02)
        assert np.var(noise_filt, ddof=1) == pytest.approx(predictedvar, rel=0.1)
        assert noise_filt.mean() / actualdV == pytest.approx(filter5lag.predicted_v_over_dv, rel=0.05)


def test_VoverdV_marcel():
    """Verify that we get roughly the same answer found in Marcel VandenBerg's memo
    "Optimal filtering in IGOR, version 3.0" dated 11 January 2005. He found V/dV = 4422 in IGOR.
    We require at least 4000 and no more than 4500, to be sure we aren't off by factors of
    2 or sqrt(8ln2) or some other large factor.
    """
    _TEST_DT = 500e-9
    peak = 10
    Nsamp = 4096
    Npre = 255
    whitenoise = 0.01
    t = np.arange(-Npre, Nsamp - Npre) * _TEST_DT
    pulse = peak * (np.exp(-t / 1e-4) - np.exp(-t / 1e-6))
    pulse[t < 0] = 0
    # pulse *= peak / pulse.max()
    autocorr = np.zeros_like(pulse)
    autocorr[0] = whitenoise**2
    noise_model = EmpiricalToeplitzNoiseModel(autocorr, Nsamp)
    fm = FilterMaker(pulse, Npre, noise_model, peak=peak, sample_time_sec=_TEST_DT)
    filter1 = fm.compute_1lag()
    filter5 = fm.compute_5lag()
    filter5a = fm.compute_5lag(f_3db=10000.0)
    for f in (filter1, filter5, filter5a):
        vdv = f.predicted_v_over_dv
        assert vdv > 4000 and vdv < 4500


def test_negative_pulse_mirrors_positive():
    """A negative-going pulse must give the negated filtered value and the same V/dV as its mirror image."""
    N, npre = 200, 50
    t = np.arange(N) - npre
    sig = np.where(t > 0, np.exp(-t / 40.0) - np.exp(-t / 5.0), 0.0)
    sig = 1000 * sig / sig.max()
    noise = make_trivial_model(N)
    for method in ("compute_1lag", "compute_5lag"):
        fp = getattr(FilterMaker(500 + sig, npre, noise), method)()
        fn = getattr(FilterMaker(500 - sig, npre, noise), method)()
        assert fn.filter_records(-sig)[0][0] == pytest.approx(-fp.filter_records(sig)[0][0])
        assert fn.predicted_v_over_dv == pytest.approx(fp.predicted_v_over_dv)


@pytest.mark.parametrize("npre, cut_pre", [(20, 19), (20, 22), (1, 0)])
def test_filter_finite_without_pretrigger_baseline(npre, cut_pre):
    N = 64
    t = np.arange(N) - npre
    sig = np.where(t > 0, np.exp(-t / 12.0) - np.exp(-t / 2.0), 0) * 1000 + 100
    noise = make_trivial_model(N - 4)
    f = FilterMaker(sig, npre, noise, sample_time_sec=1e-5).compute_5lag(cut_pre=cut_pre)
    assert np.all(np.isfinite(f.values))
    assert np.isfinite(f.predicted_v_over_dv)


def test_integer_signal_model():
    N, npre = 60, 15
    t = np.arange(N) - npre
    sig = np.rint(np.where(t > 0, np.exp(-t / 8) - np.exp(-t / 2), 0) * 1000 + 100)
    noise_model = make_trivial_model(N - 4, 1 / _TEST_DT)
    ref = FilterMaker(sig, npre, noise_model).compute_5lag()
    filt = FilterMaker(sig.astype(np.uint16), npre, noise_model).compute_5lag()
    assert np.allclose(filt.values, ref.values)
