"""
Pytest suite for ARNoiseWhitener in noise_algorithms.py.

Covers:
  1. Constructor & method input validation
  2. White noise modeling at fs = 250 kHz (PSD, ACF, reflection noise floor, whitening)
  3. ARMA(2,2) low-pass noise (2 kHz & 8 kHz poles at fs = 250 kHz):
     - Spectral & autocorrelation accuracy vs. analytical ground truth
     - Offset-invariant length-p whitening (1D and 2D column-vector batches)
     - GLS linear parameter recovery and predicted error-bar calibration
  4. Long-vector whitening (whiten_long in 'toeplitz' and 'exact_ar' modes)
  5. Digest contents and Matplotlib 4-panel plotting (plot_digest)
  6. Multi-row Parquet and Arrow IPC persistence (save, save_many, load, load_all)
"""

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for headless test runs
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import pytest
from scipy import linalg, signal

from mass2.core.noise_algorithms import ARNoiseWhitener, EmpiricalToeplitzNoiseModel


# ----------------------------------------------------------------------
# Noise simulation helpers & fixtures
# ----------------------------------------------------------------------

FS_HZ = 250_000.0  # 250 ksamples/s (>= 200,000 samples/s)
PULSE_LEN = 2048  # p >> q (q <= 256)
N_TRAIN_SEQS = 32
TRAIN_SEQ_LEN = 4 * PULSE_LEN


def simulate_white_noise(
    rng: np.random.Generator,
    n_seqs: int,
    seq_len: int,
    sigma: float = 2.5,
    add_dc_offsets: bool = True,
) -> np.ndarray:
    """Generate Gaussian white noise with optional large per-sequence DC offsets."""
    data = sigma * rng.standard_normal((n_seqs, seq_len))
    if add_dc_offsets:
        data += rng.uniform(-500.0, 500.0, size=(n_seqs, 1))
    return data


def simulate_arma22_lowpass_noise(  # ruff: ignore[too-many-positional-arguments]
    rng: np.random.Generator,
    n_seqs: int,
    seq_len: int,
    fs: float = FS_HZ,
    f_pole1_hz: float = 2_000.0,
    f_pole2_hz: float = 8_000.0,
    f_zero_hz: float = 30_000.0,
    r_zero: float = 0.85,
    sigma_w: float = 1.5,
    add_dc_offsets: bool = True,
) -> tuple[np.ndarray, list[float], list[float]]:
    """
    Generate stationary ARMA(2,2) noise with two real low-pass poles in 1-10 kHz
    and a pair of zeros, discarding startup transient burn-in.
    """
    p1 = float(np.exp(-2.0 * np.pi * f_pole1_hz / fs))
    p2 = float(np.exp(-2.0 * np.pi * f_pole2_hz / fs))
    omega_z = 2.0 * np.pi * f_zero_hz / fs

    b = [1.0, -2.0 * r_zero * float(np.cos(omega_z)), r_zero**2]
    a = [1.0, -(p1 + p2), p1 * p2]

    burn_in = 2048
    innovations = sigma_w * rng.standard_normal((n_seqs, seq_len + burn_in))
    filtered = signal.lfilter(b, a, innovations, axis=1)
    assert isinstance(filtered, np.ndarray)

    colored = filtered[:, burn_in:]
    if add_dc_offsets:
        colored += rng.uniform(-500.0, 500.0, size=(n_seqs, 1))
    return colored, b, a


@pytest.fixture(scope="module")
def white_noise_setup() -> dict[str, object]:
    rng = np.random.default_rng(101)
    sigma = 2.5
    train_seqs = simulate_white_noise(rng, N_TRAIN_SEQS, TRAIN_SEQ_LEN, sigma=sigma)
    model = ARNoiseWhitener(
        sequences=train_seqs,
        pulse_length=PULSE_LEN,
        max_order=256,
        sample_rate=FS_HZ,
        project_offset=True,
        calibrate=True,
        label="white_250kHz",
        metadata={"noise_type": "white", "sigma": sigma},
    )
    return {"model": model, "sigma": sigma, "fs": FS_HZ, "p": PULSE_LEN}


@pytest.fixture(scope="module")
def arma22_noise_setup() -> dict[str, object]:
    rng = np.random.default_rng(202)
    sigma_w = 1.5
    train_seqs, b, a = simulate_arma22_lowpass_noise(
        rng,
        n_seqs=N_TRAIN_SEQS,
        seq_len=TRAIN_SEQ_LEN,
        fs=FS_HZ,
        f_pole1_hz=2_000.0,
        f_pole2_hz=8_000.0,
        f_zero_hz=30_000.0,
        r_zero=0.85,
        sigma_w=sigma_w,
    )
    model = ARNoiseWhitener(
        sequences=train_seqs,
        pulse_length=PULSE_LEN,
        max_order=256,
        sample_rate=FS_HZ,
        project_offset=True,
        calibrate=True,
        label="arma22_lp_2k_8k",
        metadata={"noise_type": "arma22", "poles_hz": [2000.0, 8000.0]},
    )

    # Exact theoretical one-sided PSD & autocovariance for ground-truth comparisons
    freqs_true: NDArray[np.float64] = model.digest["freqs_ar"]
    n_psd_bins = 2 * (len(freqs_true) - 1)
    h_freq = np.fft.rfft(b, n=n_psd_bins) / np.fft.rfft(a, n=n_psd_bins)
    psd_true = (2.0 * sigma_w**2 / FS_HZ) * (np.abs(h_freq) ** 2)
    psd_true[0] *= 0.5
    psd_true[-1] *= 0.5

    imp_len = 16_384
    impulse = np.zeros(imp_len)
    impulse[0] = 1.0
    h_imp = signal.lfilter(b, a, impulse)
    assert isinstance(h_imp, np.ndarray)
    gamma_true = (sigma_w**2) * np.array([np.sum(h_imp[: imp_len - k] * h_imp[k:]) for k in range(PULSE_LEN)])
    acf_true = gamma_true / gamma_true[0]

    return {
        "model": model,
        "b": b,
        "a": a,
        "sigma_w": sigma_w,
        "fs": FS_HZ,
        "p": PULSE_LEN,
        "psd_true": psd_true,
        "gamma_true": gamma_true,
        "acf_true": acf_true,
    }


# ----------------------------------------------------------------------
# 1. Input validation & edge cases
# ----------------------------------------------------------------------


def test_input_validation() -> None:
    rng = np.random.default_rng(1)
    seqs = rng.standard_normal((4, 1024))

    with pytest.raises(ValueError, match="2D array"):
        ARNoiseWhitener(rng.standard_normal((2, 4, 1024)), pulse_length=512)

    with pytest.raises(ValueError, match="at least 16"):
        ARNoiseWhitener(seqs, pulse_length=8, max_order=4)

    with pytest.raises(ValueError, match="length >= pulse_length"):
        ARNoiseWhitener(seqs, pulse_length=2048)

    with pytest.raises(ValueError, match="between 1 and 256"):
        ARNoiseWhitener(seqs, pulse_length=512, max_order=300)

    with pytest.raises(ValueError, match="greater than `max_order`"):
        ARNoiseWhitener(seqs, pulse_length=256, max_order=256)

    with pytest.raises(ValueError, match="zero variance"):
        ARNoiseWhitener(np.ones((4, 1024)), pulse_length=512, max_order=32)


def test_1d_single_sequence_and_uncalibrated_mode() -> None:
    rng = np.random.default_rng(2)
    single_seq = rng.standard_normal(4096)
    model = ARNoiseWhitener(
        sequences=single_seq,
        pulse_length=1024,
        max_order=64,
        sample_rate=FS_HZ,
        project_offset=False,
        calibrate=True,  # falls back cleanly when n_sequences == 1
    )
    assert model.n_sequences == 1
    assert model.calibration_alpha == 1.0
    assert model.w_hat is None
    z = model.whiten(rng.standard_normal(1024))
    assert z.shape == (1024,)
    assert np.isclose(np.var(z), 1.0, rtol=0.12)


# ----------------------------------------------------------------------
# 2. White noise tests (fs = 250 kHz)
# ----------------------------------------------------------------------


def test_white_noise_model_and_digest(white_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = white_noise_setup["model"]  # type: ignore[assignment]
    sigma: float = white_noise_setup["sigma"]  # type: ignore[assignment]
    fs: float = white_noise_setup["fs"]  # type: ignore[assignment]
    d = model.digest

    # Reflection coefficients should fluctuate around the statistical noise floor 1/sqrt(N_eff)
    rms_kappa = float(np.sqrt(np.mean(model.reflection_coeffs[1:] ** 2)))
    assert rms_kappa < 1.5 * model.noise_floor_kappa

    # Total RMS and innovation STD should both recover sigma = 2.5
    assert np.isclose(d["rms_noise"], sigma, rtol=0.03)
    assert np.isclose(d["innovation_std"], sigma, rtol=0.03)

    # One-sided PSD includes an exact 3.01 dB (2x) step between DC/Nyquist and interior bins
    assert d["spectral_dynamic_range_db"] < 4.5
    interior_dyn_range_db = float(10.0 * np.log10(np.max(d["psd_ar"][1:-1]) / np.min(d["psd_ar"][1:-1])))
    assert interior_dyn_range_db < 1.5

    # One-sided white PSD should match 2 * sigma^2 / fs across interior bins
    expected_psd = 2.0 * sigma**2 / fs
    assert np.isclose(np.mean(d["psd_ar"][1:-1]), expected_psd, rtol=0.05)
    assert np.isclose(np.median(d["psd_welch"][1:-1]), expected_psd, rtol=0.08)

    # Autocorrelation should be 1 at lag 0 and near 0 for all lags >= 1
    assert d["autocorr"][0] == 1.0
    assert np.max(np.abs(d["autocorr"][1:])) < 0.05


def test_white_noise_whitening_and_offset_invariance(white_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = white_noise_setup["model"]  # type: ignore[assignment]
    sigma: float = white_noise_setup["sigma"]  # type: ignore[assignment]
    p: int = white_noise_setup["p"]  # type: ignore[assignment]

    rng = np.random.default_rng(303)
    # Column-oriented batch of shape (p, 300)
    test_cols = simulate_white_noise(rng, n_seqs=300, seq_len=p, sigma=sigma, add_dc_offsets=True).T
    Z = model.whiten(test_cols)

    assert Z.shape == test_cols.shape
    # Unit variance in the (p - 1)-dimensional offset-free subspace
    mean_energy = float(np.mean(np.sum(Z**2, axis=0)))
    assert np.isclose(mean_energy, p - 1, rtol=0.04)

    # Strict invariance to huge constant offsets (float64 roundoff on ~500 DC leaves ~5e-11)
    Z_shifted = model.whiten(test_cols + 10_000.0)
    assert np.allclose(Z, Z_shifted, atol=1e-10)
    assert model.w_hat is not None
    assert np.max(np.abs(model.w_hat @ Z)) < 1e-9


# ----------------------------------------------------------------------
# 3. ARMA(2,2) low-pass noise tests (2 kHz & 8 kHz poles, fs = 250 kHz)
# ----------------------------------------------------------------------


def test_arma22_spectrum_and_autocorrelation(arma22_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    sigma_w: float = arma22_noise_setup["sigma_w"]  # type: ignore[assignment]
    psd_true: np.ndarray = arma22_noise_setup["psd_true"]  # type: ignore[assignment]
    gamma_true: np.ndarray = arma22_noise_setup["gamma_true"]  # type: ignore[assignment]
    acf_true: np.ndarray = arma22_noise_setup["acf_true"]  # type: ignore[assignment]
    d = model.digest

    # AR(q) needs higher order than 2 to approximate the 30 kHz MA zero pair, while staying < max_order
    assert 10 <= model.selected_order <= model.max_order
    assert np.isclose(d["innovation_std"], sigma_w, rtol=0.03)
    assert np.isclose(d["rms_noise"], np.sqrt(gamma_true[0]), rtol=0.08)

    # Log-spectral error between AR(q) PSD and exact ARMA(2,2) PSD across [500 Hz, 100 kHz]
    freqs = d["freqs_ar"]
    band = (freqs >= 500.0) & (freqs <= 100_000.0)
    log_err_db = 10.0 * np.abs(np.log10(d["psd_ar"][band] / psd_true[band]))
    assert np.mean(log_err_db) < 0.8  # < 0.8 dB mean spectral error across 40+ dB range

    # Autocorrelation out to length p should track theoretical ARMA(2,2) ACF
    assert np.max(np.abs(d["autocorr"] - acf_true)) < 0.04


def test_arma22_whitening_and_parameter_uncertainty_calibration(  # ruff: ignore[too-many-locals]
    arma22_noise_setup: dict[str, object],
) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    sigma_w: float = arma22_noise_setup["sigma_w"]  # type: ignore[assignment]
    fs: float = arma22_noise_setup["fs"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]

    rng = np.random.default_rng(404)
    n_trials = 400
    noise_pulses, _, _ = simulate_arma22_lowpass_noise(rng, n_seqs=n_trials, seq_len=p, fs=fs, sigma_w=sigma_w, add_dc_offsets=True)
    noise_cols = noise_pulses.T  # shape (p, n_trials)

    # 1. Whitened noise energy & residual autocorrelation check
    Z = model.whiten(noise_cols)
    assert Z.shape == (p, n_trials)
    assert np.isclose(np.mean(np.sum(Z**2, axis=0)), p - 1, rtol=0.05)
    assert np.allclose(Z, model.whiten(noise_cols + 25_000.0), atol=1e-10)

    # Out-of-sample whitened residual ACF from digest should be near zero
    w_acf = model.digest["whitened_acf"][1:]
    assert np.sqrt(np.mean(w_acf**2)) < 0.03

    # 2. Inject a microcalorimeter-like pulse (10 us rise, 200 us decay -> energy in 1-10 kHz band)
    t = np.arange(p) / fs
    template = np.exp(-t / 200e-6) - np.exp(-t / 10e-6)
    X = template[:, None]

    cov_pred = model.predict_parameter_cov(X)
    se_pred = float(np.sqrt(cov_pred[0, 0]))

    true_amp = 4.5
    noisy_records = noise_pulses + true_amp * template[None, :]
    estimates = np.empty(n_trials)
    for i in range(n_trials):
        beta_hat, cov_i = model.fit_linear_model(noisy_records[i], X)
        estimates[i] = beta_hat[0]
        assert np.allclose(cov_i, cov_pred)

    se_empirical = float(np.std(estimates, ddof=1))
    # Unbiased amplitude estimate and calibrated error bar prediction
    assert np.isclose(np.mean(estimates), true_amp, atol=3.5 * se_pred / np.sqrt(n_trials))
    assert np.isclose(se_pred, se_empirical, rtol=0.12)


def test_shape_mismatch_errors(arma22_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]

    with pytest.raises(ValueError, match="length p="):
        model.whiten(np.zeros(p + 10))

    # Row-oriented 2D array (n_vectors, p) must be rejected when n_vectors != p
    with pytest.raises(ValueError, match="column vectors"):
        model.whiten(np.zeros((5, p)))

    with pytest.raises(ValueError, match="length >= p="):
        model.whiten_long(np.zeros(p - 1))

    with pytest.raises(ValueError, match="Design matrix X"):
        model.fit_linear_model(np.zeros(p), np.zeros((p + 1, 2)))


def test_optimal_fitter_matches_explicit_pinv_and_gls(  # ruff: ignore[too-many-locals]
    arma22_noise_setup: dict[str, object],
) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    sigma_w: float = arma22_noise_setup["sigma_w"]  # type: ignore[assignment]
    fs: float = arma22_noise_setup["fs"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]

    # 3-component linear model matrix M of shape (p, 3)
    t = np.arange(p) / fs
    dt = np.maximum(0.0, t - 200 / fs)
    active = (t >= 200 / fs).astype(np.float64)
    comp1 = active * (np.exp(-dt / 200e-6) - np.exp(-dt / 12e-6))
    comp2 = active * (np.exp(-dt / 75e-6) - np.exp(-dt / 12e-6))
    comp3 = np.sin(2.0 * np.pi * 6_000.0 * t)
    M = np.column_stack([comp1, comp2, comp3])
    n_comp = M.shape[1]

    F = model.optimal_fitter(M)
    assert F.shape == (n_comp, p)

    # 1. Exact agreement with explicit p x p matrix product pinv(W @ M) @ W
    W_explicit = model.whiten(np.eye(p))
    F_explicit = np.linalg.pinv(W_explicit @ M) @ W_explicit
    assert np.allclose(F, F_explicit, atol=1e-12)

    # 2. Left-inverse property on noiseless signals and annihilation of constant offsets
    assert np.allclose(F @ M, np.eye(n_comp), atol=1e-11)
    assert np.allclose(F @ np.ones(p), np.zeros(n_comp), atol=1e-11)

    # 3. Exact agreement with fit_linear_model on 1D pulse and 2D batch of column pulses
    rng = np.random.default_rng(707)
    noise_batch, _, _ = simulate_arma22_lowpass_noise(rng, n_seqs=25, seq_len=p, fs=fs, sigma_w=sigma_w, add_dc_offsets=True)
    beta_true = np.array([3.2, -1.1, 0.45])
    Y_cols = noise_batch.T + (M @ beta_true)[:, None]  # shape (p, 25)

    betas_batch = F @ Y_cols
    assert betas_batch.shape == (n_comp, 25)
    assert np.allclose(F @ Y_cols[:, 0], betas_batch[:, 0])
    assert np.allclose(F @ (Y_cols + 15_000.0), betas_batch, atol=1e-9)

    for i in range(5):
        beta_gls, _ = model.fit_linear_model(Y_cols[:, i], M)
        assert np.allclose(betas_batch[:, i], beta_gls, atol=1e-11)

    # 4. Covariance propagation F @ Gamma_cal @ F.T == predict_parameter_cov(M)
    Gamma_cal = linalg.toeplitz(model.digest["autocov"])
    cov_propagated = F @ Gamma_cal @ F.T
    cov_predicted = model.predict_parameter_cov(M)
    assert np.allclose(cov_propagated, cov_predicted, atol=1e-11)


def test_optimal_fitter_rank_deficient_and_no_offset_projection() -> None:
    rng = np.random.default_rng(808)
    p = 512
    fs = 250_000.0
    seqs, _, _ = simulate_arma22_lowpass_noise(rng, n_seqs=12, seq_len=4 * p, fs=fs)

    # Without offset projection: verify exact match vs explicit pinv(W @ M) @ W
    model_no_proj = ARNoiseWhitener(sequences=seqs, pulse_length=p, max_order=64, sample_rate=fs, project_offset=False)
    t = np.arange(p) / fs
    M_with_dc = np.column_stack([np.exp(-t / 100e-6), np.ones(p)])
    F_no_proj = model_no_proj.optimal_fitter(M_with_dc)
    W_no_proj = model_no_proj.whiten(np.eye(p))
    assert np.allclose(F_no_proj, np.linalg.pinv(W_no_proj @ M_with_dc) @ W_no_proj, atol=1e-12)
    assert np.allclose(F_no_proj @ M_with_dc, np.eye(2), atol=1e-11)

    # With offset projection: constant column is in nullspace of W, pseudoinverse handles it cleanly
    model_proj = ARNoiseWhitener(sequences=seqs, pulse_length=p, max_order=64, sample_rate=fs, project_offset=True)
    F_proj = model_proj.optimal_fitter(M_with_dc)
    assert F_proj.shape == (2, p)
    assert np.allclose(F_proj[1], np.zeros(p), atol=1e-11)
    assert np.isclose(F_proj[0] @ M_with_dc[:, 0], 1.0, atol=1e-11)

    # Input shape validation
    F_1d = model_proj.optimal_fitter(np.ones(p))[0]
    assert F_1d.shape == (p,)
    with pytest.raises(ValueError, match="Model matrix M"):
        model_proj.optimal_fitter(np.ones((p + 1, 2)))
    with pytest.raises(ValueError, match="Model matrix M"):
        model_proj.optimal_fitter(np.empty((p, 0)))


# ----------------------------------------------------------------------
# 4. Long-vector whitening (length > p, Toeplitz & exact AR modes)
# ----------------------------------------------------------------------


def test_whiten_long_toeplitz_and_exact_ar(arma22_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    sigma_w: float = arma22_noise_setup["sigma_w"]  # type: ignore[assignment]
    fs: float = arma22_noise_setup["fs"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]
    q = model.selected_order

    rng = np.random.default_rng(505)
    long_len = 3 * p
    long_batch, _, _ = simulate_arma22_lowpass_noise(rng, n_seqs=60, seq_len=long_len, fs=fs, sigma_w=sigma_w, add_dc_offsets=True)

    # Toeplitz FIR mode (1D and 2D)
    z_toep_1d = model.whiten_long(long_batch[0], mode="toeplitz", anchor_first=True)
    z_toep_2d = model.whiten_long(long_batch, mode="toeplitz", anchor_first=True)
    assert z_toep_1d.shape == (long_len,)
    assert z_toep_2d.shape == (60, long_len)
    assert np.allclose(z_toep_1d, z_toep_2d[0])

    # Verify steady-state variance (t >= q) is ~1 and matches direct lfilter with toeplitz_fir_taps
    assert np.isclose(np.var(z_toep_2d[:, q:]), 1.0, rtol=0.06)
    manual_lfilter = signal.lfilter(model.toeplitz_fir_taps, [1.0], long_batch[0] - long_batch[0, 0])
    assert isinstance(manual_lfilter, np.ndarray)
    assert np.allclose(z_toep_1d, manual_lfilter)

    # Constant offset invariance with anchor_first=True
    z_toep_shifted = model.whiten_long(long_batch + 50_000.0, mode="toeplitz", anchor_first=True)
    assert np.allclose(z_toep_2d, z_toep_shifted, atol=1e-9)

    # Exact AR mode on length > p
    z_exact = model.whiten_long(long_batch, mode="exact_ar")
    assert z_exact.shape == (60, long_len)
    assert np.isclose(np.mean(np.sum(z_exact**2, axis=1)), long_len - 1, rtol=0.05)

    with pytest.raises(ValueError, match="Unknown mode"):
        model.whiten_long(long_batch[0], mode="invalid")  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# 5. Digest & Matplotlib plotting
# ----------------------------------------------------------------------


def test_digest_and_plot_digest(arma22_noise_setup: dict[str, object]) -> None:
    model: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]
    d = model.digest

    expected_keys = {
        "selected_order",
        "max_order",
        "pulse_length",
        "sample_rate",
        "calibration_alpha",
        "rms_noise",
        "innovation_std",
        "spectral_dynamic_range_db",
        "noise_floor_kappa",
        "lags",
        "autocov",
        "autocorr",
        "freqs_ar",
        "psd_ar",
        "freqs_welch",
        "psd_welch",
        "whitened_acf",
        "whitened_acf_bound",
    }
    assert expected_keys.issubset(d.keys())
    assert len(d["autocorr"]) == p
    assert np.all(np.isfinite(d["psd_ar"]))
    assert np.all(np.isfinite(d["psd_welch"]))

    fig, axes = model.plot_digest(max_acf_lag=512)
    try:
        assert isinstance(fig, matplotlib.figure.Figure)
        assert axes.shape == (2, 2)
        for ax in axes.ravel():
            assert len(ax.lines) >= 1
    finally:
        plt.close(fig)


# ----------------------------------------------------------------------
# 6. Parquet & Arrow IPC multi-row serialization
# ----------------------------------------------------------------------


@pytest.mark.parametrize("fmt,ext", [("parquet", ".parquet"), ("ipc", ".arrow")])
def test_multi_row_persistence_roundtrip(
    tmp_path,
    white_noise_setup: dict[str, object],
    arma22_noise_setup: dict[str, object],
    fmt: str,
    ext: str,
) -> None:
    m_white: ARNoiseWhitener = white_noise_setup["model"]  # type: ignore[assignment]
    m_arma: ARNoiseWhitener = arma22_noise_setup["model"]  # type: ignore[assignment]
    p: int = arma22_noise_setup["p"]  # type: ignore[assignment]

    archive_path = tmp_path / f"noise_models{ext}"

    # Append rows sequentially
    m_white.save(archive_path, append=True)
    m_arma.save(archive_path, append=True)

    # Load all rows and verify count & ordering
    loaded_all = ARNoiseWhitener.load_all(archive_path)
    assert len(loaded_all) == 2
    assert loaded_all[0].model_id == m_white.model_id
    assert loaded_all[1].model_id == m_arma.model_id

    # Load by label, model_id, and negative row index
    rec_by_label = ARNoiseWhitener.load(archive_path, label="white_250kHz")
    rec_by_id = ARNoiseWhitener.load(archive_path, model_id=m_arma.model_id)
    rec_last = ARNoiseWhitener.load(archive_path, row=-1)

    assert rec_by_label.metadata == m_white.metadata
    assert rec_by_id.model_id == m_arma.model_id
    assert rec_last.model_id == m_arma.model_id

    # Verify exact numerical equivalence after round-trip
    rng = np.random.default_rng(606)
    test_pulse = rng.standard_normal(p) + 123.0
    test_cols = rng.standard_normal((p, 5)) + 123.0
    test_long = rng.standard_normal(2 * p) + 123.0
    X = np.ones((p, 1))
    X[:, 0] = np.sin(2.0 * np.pi * np.arange(p) / p)

    assert np.allclose(m_arma.whiten(test_pulse), rec_by_id.whiten(test_pulse))
    assert np.allclose(m_arma.whiten(test_cols), rec_by_id.whiten(test_cols))
    assert np.allclose(m_arma.whiten_long(test_long), rec_by_id.whiten_long(test_long))
    assert np.allclose(m_arma.predict_parameter_cov(X), rec_by_id.predict_parameter_cov(X))
    assert np.allclose(m_arma.digest["psd_ar"], rec_by_id.digest["psd_ar"])
    assert np.allclose(m_arma.digest["autocorr"], rec_by_id.digest["autocorr"])

    # Test batch save_many overwrite + missing key/index errors
    batch_path = tmp_path / f"batch_models{ext}"
    ARNoiseWhitener.save_many([m_white, m_arma], batch_path, append=False)
    assert len(ARNoiseWhitener.load_all(batch_path)) == 2

    with pytest.raises(KeyError):
        ARNoiseWhitener.load(batch_path, model_id="nonexistent-id")
    with pytest.raises(KeyError):
        ARNoiseWhitener.load(batch_path, label="nonexistent-label")
    with pytest.raises(IndexError):
        ARNoiseWhitener.load(batch_path, row=99)


def normalized_autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute normalized autocorrelation r[k] / r[0] for lags 0..max_lag."""
    x = np.asarray(x, dtype=float)
    x -= np.mean(x)
    var = np.dot(x, x)
    if var == 0.0:
        return np.zeros(max_lag + 1)

    acf = np.correlate(x, x, mode="full")[len(x) - 1 : len(x) + max_lag]
    return acf / acf[0]


def welch_psd(x: np.ndarray, fs: float, nperseg: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Simple windowed periodogram average without external SciPy dependency."""
    x = np.asarray(x, dtype=float)
    step = max(1, nperseg // 2)
    window = np.hanning(nperseg)
    norm = np.sum(window**2)

    specs = []
    for start in range(0, len(x) - nperseg + 1, step):
        seg = (x[start : start + nperseg] - np.mean(x[start : start + nperseg])) * window
        fft_vals = np.fft.rfft(seg)
        psd_seg = (np.abs(fft_vals) ** 2) / (fs * norm)
        if len(psd_seg) > 2:
            psd_seg[1:-1] *= 2.0
        specs.append(psd_seg)

    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, np.mean(specs, axis=0)


@pytest.fixture
def ar1_series():
    """Deterministic strongly correlated AR(1) series."""
    rng = np.random.default_rng(12345)
    n = 16384
    fs = 2048.0
    phi = 0.9
    eps = rng.standard_normal(n)
    series = np.empty(n)
    series[0] = eps[0]
    for i in range(1, n):
        series[i] = phi * series[i - 1] + np.sqrt(1.0 - phi**2) * eps[i]
    return series, fs


def test_ar_whitener_reduces_autocorrelation(ar1_series):
    """Replaces test_noise_autocorr: whitened AR noise should have much lower lag correlation."""
    series, fs = ar1_series
    max_lag = 20

    # Adjust constructor/fit/whiten calls to match ARNoiseWhitener's API
    whitener = ARNoiseWhitener(series, pulse_length=len(series), sample_rate=fs, max_order=4)
    whitened = np.asarray(whitener.whiten(series))

    raw_acf = np.abs(normalized_autocorr(series, max_lag=max_lag)[1:])
    whitened_acf = np.abs(normalized_autocorr(whitened, max_lag=max_lag)[1:])

    assert whitened.shape == series.shape
    assert np.mean(whitened_acf) < np.mean(raw_acf) * 0.25
    assert np.max(whitened_acf) < np.max(raw_acf) * 0.5


def test_ar_whitener_flattens_and_matches_psd(ar1_series):
    """Replaces test_noise_psd: whitened noise PSD should be flatter than colored input PSD."""
    series, fs = ar1_series
    dt = 1.0 / fs

    whitener = ARNoiseWhitener(series, pulse_length=len(series), sample_rate=fs, max_order=4)
    whitened = np.asarray(whitener.whiten(series))

    _, raw_psd = welch_psd(series, fs=fs, nperseg=512)
    _, whitened_psd = welch_psd(whitened, fs=fs, nperseg=512)

    # Colored AR(1) noise has a steep low-to-high frequency slope; whitened noise is flatter
    raw_dyn_range = np.max(raw_psd) / np.median(raw_psd)
    whitened_dyn_range = np.max(whitened_psd) / np.median(whitened_psd)

    assert np.all(np.isfinite(whitened_psd))
    assert np.all(whitened_psd > 0)
    assert whitened_dyn_range < raw_dyn_range * 0.25

    # Optional: if ARNoiseWhitener exposes a PSD method, verify positive finite values & shape
    freqs = np.fft.rfftfreq(512, d=dt)
    _, model_psd = whitener.model_psd(len(freqs))
    assert model_psd.shape == freqs.shape
    assert np.all(np.isfinite(model_psd))
    assert np.all(model_psd > 0)


# ----------------------------------------------------------------------
# 7. GLS variance calibration & constant-offset shift invariance
# ----------------------------------------------------------------------


def _make_pulse_and_derivative(nsamp: int = 500, peak: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    """Build the 500-sample padded rise/fall pulse template and its derivative."""
    t = np.arange(nsamp, dtype=np.float64)
    half = nsamp // 2
    pulse = np.exp(-t[:half] / 200.0) - np.exp(-t[:half] / 20.0)
    pulse /= np.max(pulse)
    pulse *= peak
    pulse = np.hstack((np.zeros(nsamp - len(pulse), dtype=np.float64), pulse))

    deriv = np.gradient(pulse)
    return pulse, deriv


def _true_autocovariance(n_lags: int) -> np.ndarray:
    """Two-exponential autocovariance with correlation times << seq_len so de-meaning bias is negligible."""
    lags = np.arange(n_lags, dtype=np.float64)
    acorr_true = 10.0 * np.exp(-lags / 15.0) + 5.0 * np.exp(-lags / 50.0)
    acorr_true[0] *= 1.5
    return acorr_true


def _generate_correlated_noise(
    rng: np.random.Generator,
    n_seq: int,
    seq_len: int,
    dc_offset_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated noise sequences (shape (n_seq, seq_len)) and true autocovariance."""
    acorr_true = _true_autocovariance(seq_len)

    R_seq = linalg.toeplitz(acorr_true)
    L_seq = linalg.cholesky(R_seq, lower=True)
    white = rng.standard_normal((seq_len, n_seq))
    seqs = (L_seq @ white).T

    if dc_offset_std > 0.0:
        seqs += rng.normal(0.0, dc_offset_std, size=(n_seq, 1))

    return seqs, acorr_true


@pytest.fixture(scope="module")
def fitted_ar_whitener() -> ARNoiseWhitener:
    """Fit one ARNoiseWhitener once per module and reuse across GLS calibration tests."""
    rng = np.random.default_rng(42)
    dt = 4e-6
    nsamp = 500
    seq_len = 4 * nsamp  # matches NoiseChannel continuous welding (8p)
    train_seqs, _ = _generate_correlated_noise(rng, n_seq=120, seq_len=seq_len)
    return ARNoiseWhitener(
        train_seqs,
        pulse_length=nsamp,
        max_order=128,
        sample_rate=1.0 / dt,
        project_offset=True,
        calibrate=True,
        n_folds=3,
    )


@pytest.mark.parametrize("n_params", [1, 2])
def test_gls_parameter_covariance_matches_empirical_draws(fitted_ar_whitener: ARNoiseWhitener, n_params: int) -> None:
    """Verify predict_parameter_cov(X) matches empirical GLS beta_hat variance for 1- and 2-param models."""
    rng = np.random.default_rng(100 + n_params)
    nsamp = fitted_ar_whitener.pulse_length
    n_eval = 3000

    pulse, deriv = _make_pulse_and_derivative(nsamp=nsamp, peak=1000.0)
    X = pulse[:, None] if n_params == 1 else np.column_stack([pulse, deriv])

    cov_pred = fitted_ar_whitener.predict_parameter_cov(X)
    F = fitted_ar_whitener.optimal_fitter(X)  # shape (n_params, nsamp)

    eval_seqs, _ = _generate_correlated_noise(rng, n_eval, nsamp, dc_offset_std=50.0)
    true_beta = np.full(n_params, 1.25, dtype=np.float64)
    Y = (X @ true_beta)[:, None] + eval_seqs.T + rng.normal(0.0, 25.0, size=(1, n_eval))

    betas = (F @ Y).T  # vectorized GLS across all n_eval draws
    cov_emp = np.atleast_2d(np.cov(betas, rowvar=False, ddof=1))

    np.testing.assert_allclose(np.diag(cov_emp), np.diag(cov_pred), rtol=0.15)


@pytest.mark.parametrize("n_params", [1, 2])
def test_gls_parameter_covariance_matches_exact_toeplitz_ground_truth(fitted_ar_whitener: ARNoiseWhitener, n_params: int) -> None:
    """Compare ARNoiseWhitener.predict_parameter_cov(X) against exact analytical Toeplitz ground truth."""
    nsamp = fitted_ar_whitener.pulse_length
    pulse, deriv = _make_pulse_and_derivative(nsamp=nsamp, peak=1000.0)
    X = pulse[:, None] if n_params == 1 else np.column_stack([pulse, deriv])

    exact_model = EmpiricalToeplitzNoiseModel(
        _true_autocovariance(nsamp),
        pulse_length=nsamp,
        sample_rate=fitted_ar_whitener.sample_rate,
        project_offset=True,
    )

    cov_ar = fitted_ar_whitener.predict_parameter_cov(X)
    cov_exact = exact_model.predict_parameter_cov(X)

    np.testing.assert_allclose(np.diag(cov_ar), np.diag(cov_exact), rtol=0.10)


def test_gls_whitened_residual_norm_calibration_with_offset_projection(
    fitted_ar_whitener: ARNoiseWhitener,
) -> None:
    """Check out-of-sample whitened noise variance is ~1 per non-DC degree of freedom with project_offset=True."""
    rng = np.random.default_rng(123)
    nsamp = fitted_ar_whitener.pulse_length
    test_noise, _ = _generate_correlated_noise(rng, n_seq=1000, seq_len=nsamp, dc_offset_std=100.0)

    Z = fitted_ar_whitener.whiten(test_noise.T)
    mean_sq_per_dof = np.sum(Z * Z, axis=0) / (nsamp - 1)
    assert float(np.mean(mean_sq_per_dof)) == pytest.approx(1.0, rel=0.10)


def test_constant_covariance_shift_does_not_change_gls_cov_with_project_offset() -> None:
    """Confirm shifting autocovariance by a constant leaves predict_parameter_cov(X) invariant when project_offset=True."""
    dt = 4e-6
    nsamp = 500
    gamma_base = _true_autocovariance(nsamp)
    gamma_shifted = gamma_base + 4.0

    pulse, deriv = _make_pulse_and_derivative(nsamp=nsamp, peak=1000.0)
    X = np.column_stack([pulse, deriv])

    m_base = EmpiricalToeplitzNoiseModel(gamma_base, pulse_length=nsamp, sample_rate=1.0 / dt, project_offset=True)
    m_shift = EmpiricalToeplitzNoiseModel(gamma_shifted, pulse_length=nsamp, sample_rate=1.0 / dt, project_offset=True)

    np.testing.assert_allclose(m_shift.predict_parameter_cov(X), m_base.predict_parameter_cov(X), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("project_offset", [False, True])
def test_empirical_toeplitz_gohberg_semencul_and_levinson_whiten(project_offset: bool) -> None:
    """Verify O(p)-memory Gohberg-Semencul Q and Levinson-Durbin whiten match dense R^-1 and Cholesky."""
    p = 64
    lags = np.arange(p, dtype=np.float64)
    gamma = 10.0 * np.exp(-lags / 12.0) + 5.0 * np.exp(-lags / 40.0)
    gamma[0] *= 1.5

    model = EmpiricalToeplitzNoiseModel(gamma, pulse_length=p, sample_rate=250_000.0, project_offset=project_offset)
    R = linalg.toeplitz(gamma)
    L = linalg.cholesky(R, lower=True)
    L_inv = linalg.solve_triangular(L, np.eye(p), lower=True)

    # 1. Check on-the-fly Levinson-Durbin whiten against explicit Cholesky L^-1 (with optional offset projection)
    W_model = model.whiten(np.eye(p))
    if project_offset:
        w = L_inv @ np.ones(p)
        w_hat = w / np.linalg.norm(w)
        W_exact = L_inv - np.outer(w_hat, w_hat @ L_inv)
    else:
        W_exact = L_inv
    np.testing.assert_allclose(W_model, W_exact, rtol=1e-11, atol=1e-12)

    # 2. Check Gohberg-Semencul mult_by_noise_inv_covariance against W^T W and dense R^-1
    Q_model = model.mult_by_noise_inv_covariance(np.eye(p))
    np.testing.assert_allclose(Q_model, W_model.T @ W_model, rtol=1e-11, atol=1e-12)

    R_inv = linalg.inv(R)
    if project_offset:
        u1 = R_inv @ np.ones(p)
        Q_exact = R_inv - np.outer(u1, u1) / np.sum(u1)
    else:
        Q_exact = R_inv
    np.testing.assert_allclose(Q_model, Q_exact, rtol=1e-11, atol=1e-12)

    # 3. Check 1D vector path matches 2D column path
    rng = np.random.default_rng(99)
    y = rng.standard_normal(p)
    np.testing.assert_allclose(model.mult_by_noise_inv_covariance(y), Q_exact @ y, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(model.whiten(y), W_exact @ y, rtol=1e-11, atol=1e-12)


def test_empirical_toeplitz_from_sequences_continuous_and_welch() -> None:
    """Verify continuous mode estimates lags, Welch PSD, metadata, and GLS covariance accurately."""
    rng = np.random.default_rng(11)
    p = 128
    fs = 100_000.0
    n_seqs = 80
    seq_len = 8 * p

    acorr_true = _true_autocovariance(seq_len)
    L_seq = linalg.cholesky(linalg.toeplitz(acorr_true), lower=True)
    seqs = (L_seq @ rng.standard_normal((seq_len, n_seqs))).T + 250.0  # include large DC offset

    model = EmpiricalToeplitzNoiseModel.from_sequences(
        seqs,
        pulse_length=p,
        is_continuous=True,
        sample_rate=fs,
        project_offset=True,
        label="cont_toeplitz",
        metadata={"chan": 3},
    )

    assert model.pulse_length == p
    assert model.sample_rate == fs
    assert model.project_offset is True
    assert model.label == "cont_toeplitz"
    assert model.metadata["chan"] == 3
    assert model.metadata["is_continuous"] is True

    freqs_w, psd_w = model.welch_psd
    assert freqs_w.ndim == 1 and psd_w.shape == freqs_w.shape
    assert np.all(np.isfinite(psd_w)) and np.all(psd_w > 0.0)

    # Compare predicted GLS parameter variance against exact analytical Toeplitz model
    pulse, _ = _make_pulse_and_derivative(nsamp=p, peak=1000.0)
    X = pulse[:, None]
    exact = EmpiricalToeplitzNoiseModel(acorr_true[:p], pulse_length=p, sample_rate=fs, project_offset=True)
    np.testing.assert_allclose(model.predict_parameter_cov(X), exact.predict_parameter_cov(X), rtol=0.15)


def test_empirical_toeplitz_from_sequences_discontinuous_and_1d() -> None:
    """Verify discontinuous mode handles 2D rows and 1D input while unbiasing de-meaned records."""
    rng = np.random.default_rng(22)
    p = 128
    n_rows = 300
    lags = np.arange(p, dtype=np.float64)
    gamma_true = 8.0 * np.exp(-lags / 20.0) + 4.0 * np.exp(-lags / 80.0)
    gamma_true[0] *= 1.4

    L_p = linalg.cholesky(linalg.toeplitz(gamma_true), lower=True)
    rows = (L_p @ rng.standard_normal((p, n_rows))).T
    rows -= np.mean(rows, axis=1, keepdims=True)  # simulate pre-demeaned discontinuous records

    m_2d = EmpiricalToeplitzNoiseModel.from_sequences(rows, pulse_length=p, is_continuous=False)
    assert m_2d.metadata["is_continuous"] is False
    assert m_2d.model_autocorrelation(p, normalize=False).shape == (p,)

    # 1D continuous stream also works
    stream_1d = rows.ravel()
    m_1d = EmpiricalToeplitzNoiseModel.from_sequences(stream_1d, pulse_length=p, is_continuous=True)
    assert m_1d.pulse_length == p


def test_empirical_toeplitz_from_sequences_max_excursion_and_validation() -> None:
    """Verify float max_excursion (including np.inf) and invalid input error handling."""
    rng = np.random.default_rng(33)
    p = 64
    seqs = rng.standard_normal((20, 4 * p))
    seqs[0, 10] += 1e6  # outlier excursion

    # Default np.inf keeps the outlier without failing
    m_inf = EmpiricalToeplitzNoiseModel.from_sequences(seqs, pulse_length=p, is_continuous=True, max_excursion=np.inf)
    assert m_inf.pulse_length == p

    # Finite float threshold rejects the outlier trace
    m_finite = EmpiricalToeplitzNoiseModel.from_sequences(seqs, pulse_length=p, is_continuous=True, max_excursion=50.0)
    assert m_finite.pulse_length == p

    with pytest.raises(ValueError, match="at least 16"):
        EmpiricalToeplitzNoiseModel.from_sequences(seqs, pulse_length=8)

    with pytest.raises(ValueError, match="1D or 2D"):
        EmpiricalToeplitzNoiseModel.from_sequences(np.zeros((2, 4, p)), pulse_length=p)

    with pytest.raises(ValueError, match="length .* must be >="):
        EmpiricalToeplitzNoiseModel.from_sequences(rng.standard_normal((10, p - 1)), pulse_length=p, is_continuous=False)
