import numpy as np
import os
import pylab as plt
import pytest
import polars as pl
from polars.testing import assert_frame_equal
import dataclasses
import pyarrow as pa
from pyarrow import ipc
from dataclasses import dataclass


import mass2
import pulsedata
import tempfile
import pathlib
from mass2.core.misc import PulseDataFromNumpy


def test_ljh_to_polars():
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    ljh_noise = mass2.LJHFile.open(p.noise_folder / "20230626_run0000_chan4102.ljh")
    _df_noise, _header_df_noise = ljh_noise.to_polars()
    ljh = mass2.LJHFile.open(p.pulse_folder / "20230626_run0001_chan4102.ljh")
    _df, _header_df = ljh.to_polars()


def test_transform_raw_applies_to_noise():
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    pulse_path = p.pulse_folder / "20230626_run0001_chan4102.ljh"
    noise_path = p.noise_folder / "20230626_run0000_chan4102.ljh"
    v_over_dv = []
    for transform in (None, lambda raw: 2.0 * np.asarray(raw, dtype=float)):
        ch = mass2.Channel.from_ljh(pulse_path, max_pulses=2000, transform_raw=transform)
        nch = mass2.NoiseChannel.from_ljh(noise_path, transform_raw=transform)
        noise_model = nch.model_noise(pulse_length=ch.n_samples, n_limit=2000)
        ch = dataclasses.replace(ch, noise=noise_model)
        ch = ch.summarize_pulses().with_good_expr_pretrig_rms_and_postpeak_deriv().filter5lag(f_3db=10e3)
        v_over_dv.append(ch.last_v_over_dv)
    assert v_over_dv[1] == pytest.approx(v_over_dv[0], rel=1e-6)


def dummy_dataframe(npulses: int) -> pl.DataFrame:
    """Generate a dataframe with `npulses` rows. The Python API requires keeping a column in it, or it will
    have zero rows."""
    idx = np.arange(npulses)
    return pl.DataFrame({"_dummy": idx, "subframecount": idx * 100000})


def dummy_channel(npulses=100, seed=4, signal=np.zeros(50, dtype=np.int16), ch_num: int = 0):
    rng = np.random.default_rng(seed)
    n = len(signal)
    noise_traces = np.asarray(rng.standard_normal((npulses, n)) * 20 + 5000, dtype=np.int16)
    pulse_traces = np.outer(rng.uniform(0.8, 1.2, size=npulses), signal).astype(np.int16)
    frametime_s = 1e-5

    meta = mass2.ChannelMetadata(
        "dummy for test",
        data_source=None,
        ch_num=ch_num,
        frametime_s=frametime_s,
        n_presamples=n // 2,
        n_samples=n,
    )
    df_noise = dummy_dataframe(len(noise_traces))
    noise_ch = mass2.NoiseChannel(df_noise, meta, pulseframer=PulseDataFromNumpy(noise_traces))
    noise_model = noise_ch.model_noise(pulse_length=n, max_order=n - 5)

    pulseframer = PulseDataFromNumpy(pulse_traces + noise_traces)
    df = dummy_dataframe(pulseframer.npulses)
    ch = mass2.Channel(df, meta, npulses=npulses, noise=noise_model, pulseframer=pulseframer)
    return ch


def _write_arrow_config(
    folder: pathlib.Path,
    ch_nums: list[int],
    n_samples: int = 50,
    n_presamples: int = 25,
    timebase: float = 1e-5,
    subframediv: int = 10,
    prefix: str = "run0001",
) -> pathlib.Path:
    """Write a *_configuration.toml file matching the ljh2arrow configuration format."""
    cfg_path = folder / f"{prefix}_configuration.toml"
    channels_str = ", ".join(str(c) for c in ch_nums)
    content = (
        f"Datecode = 'unknown'\n"
        f"Timebase = {timebase}\n"
        f"Nsamples = {n_samples}\n"
        f"Npresamples = {n_presamples}\n"
        f"Channels = [{channels_str}]\n"
        f"SubFrameDivisions = {subframediv}\n"
    )
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path


def _write_arrow_feather(path: pathlib.Path, data: dict[str, object]) -> pathlib.Path:
    pl.DataFrame(data).write_ipc(path)
    return path


def _write_arrow_stream(path: pathlib.Path, batches: list[dict[str, object]]) -> pathlib.Path:
    arrow_batches: list[pa.RecordBatch] = []
    schema: pa.Schema | None = None
    for b in batches:
        rb = pl.DataFrame(b).to_arrow().to_batches()[0]
        if schema is None:
            schema = rb.schema
        arrow_batches.append(rb)
    assert schema is not None
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_stream(sink, schema) as writer:
            for rb in arrow_batches:
                writer.write_batch(rb)
    return path


def test_channel_from_arrow_single_channel_and_metadata(tmp_path: pathlib.Path) -> None:
    ch = dummy_channel(npulses=12, ch_num=7)
    assert ch.pulseframer is not None
    pulses = ch.pulseframer.load_raw_chunk(0, ch.npulses)["pulse"].to_list()
    _write_arrow_config(tmp_path, [7], n_samples=ch.n_samples, n_presamples=ch.n_presamples)
    arrow_path = _write_arrow_feather(
        tmp_path / "run_chan7.arrow",
        {
            "pulse": pulses,
            "subframecount": ch.df["subframecount"].to_list(),
        },
    )

    loaded = mass2.Channel.from_arrow(arrow_path, ch_num=None)
    assert loaded.ch_num == 7
    assert loaded.npulses == 12
    assert loaded.n_samples == ch.n_samples
    assert loaded.n_presamples == ch.n_presamples
    assert loaded.frametime_s == pytest.approx(ch.frametime_s)
    assert "pulse" not in loaded.df.columns
    assert loaded.pulseframer is not None
    assert loaded.pulseframer.load_raw_chunk(0, 12)["pulse"].to_list() == pulses


def test_channels_from_arrow_paths_and_folder(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / "arrow_run"
    folder.mkdir()
    ch0 = dummy_channel(npulses=6, seed=1, ch_num=0)
    ch1 = dummy_channel(npulses=6, seed=2, ch_num=1)
    assert ch0.pulseframer is not None and ch1.pulseframer is not None
    p0 = ch0.pulseframer.load_raw_chunk(0, 6)["pulse"].to_list()
    p1 = ch1.pulseframer.load_raw_chunk(0, 6)["pulse"].to_list()
    _write_arrow_config(folder, [0, 1], n_samples=ch0.n_samples, n_presamples=ch0.n_presamples)

    s0 = _write_arrow_stream(
        folder / "run_0000.arrows_timeorder",
        [
            {
                "pulse": [p0[0], p1[0], p0[1]],
                "subframecount": [10, 20, 30],
                "channel_number": [0, 1, 0],
            }
        ],
    )
    s1 = _write_arrow_stream(
        folder / "run_0001.arrows_timeorder",
        [
            {
                "pulse": [p1[1], p0[2]],
                "subframecount": [40, 50],
                "channel_number": [1, 0],
            }
        ],
    )

    chs_paths = mass2.Channels.from_arrow_paths([s0, s1], description="stream-paths", ch_nums=[0, 1])
    assert set(chs_paths.channels.keys()) == {0, 1}
    assert chs_paths.channels[0].npulses == 3
    assert chs_paths.channels[1].npulses == 2
    assert chs_paths.channels[0].df["subframecount"].to_list() == [10, 30, 50]

    chs_folder = mass2.Channels.from_arrow_folder(folder, exclude_ch_nums=[1])
    assert set(chs_folder.channels.keys()) == {0}
    assert chs_folder.channels[0].npulses == 3


def test_with_columns():
    """Verify 3 different syntax choices for adding columns in `mass2.Channel.with_columns()`.
    See issue #139 for more context. Use
    1. Named arguments, either pl.Expr or numpy array-like
    2. Arguments as a sequence of pl.Series
    3. A full pl.DataFrame
    """
    ch = dummy_channel().summarize_pulses()
    rt = ch.df["pulse_rms"].to_numpy() ** 0.5
    df = pl.DataFrame({"F": pl.Series(rt), "G": pl.Series(rt)})
    ch = (
        ch
        .with_columns(A=pl.col("pulse_rms").sqrt(), B=pl.col("pulse_rms") ** 0.5, C=rt)
        .with_columns(pl.col("pulse_rms").sqrt().alias("D"), pl.col("pulse_rms").sqrt().alias("E"))
        .with_columns(df)
    )
    for columnname in "ABCDEFG":
        assert np.allclose(ch.df[columnname].to_numpy(), rt)


def test_combine_channels():
    # Check Channel.combine_channels()
    N1, N2 = 70, 30
    ch1 = dummy_channel(npulses=N1)
    ch2 = dummy_channel(npulses=N2)
    d1 = {
        "set1": ch1,
        "set2": ch2,
    }
    ch = mass2.Channel.combine_channels("sourcenumber", d1)
    assert len(ch1.df) == N1
    assert len(ch2.df) == N2
    assert len(ch.df) == N1 + N2
    assert "sourcenumber" not in ch2.df.columns
    assert "sourcenumber" in ch.df.columns
    assert len(ch.df.filter(pl.col("sourcenumber") == "set1")) == N1
    assert len(ch.df.filter(pl.col("sourcenumber") == "set2")) == N2

    # Check Channels.combine_channels()
    data1 = mass2.Channels.from_oneChannel(ch1)
    data2 = mass2.Channels.from_oneChannel(ch2)
    d2 = {
        "sampleA": data1,
        "sampleB": data2,
    }
    data = mass2.Channels.combine_channels("samplecode", d2)
    assert data1.ch0.npulses == N1
    assert data2.ch0.npulses == N2
    assert data.ch0.npulses == N1 + N2
    assert "samplecode" not in data1.ch0.df.columns
    assert "samplecode" in data.ch0.df.columns
    assert len(data.ch0.df.filter(pl.col("samplecode") == "sampleA")) == N1
    assert len(data.ch0.df.filter(pl.col("samplecode") == "sampleB")) == N2

    bad = {99: mass2.core.channel.BadChannel(ch1, None, "bad for test", None)}
    data1_bad = dataclasses.replace(data1, bad_channels=bad)
    assert list(mass2.Channels.combine_channels("samplecode", {"a": data1_bad, "b": data2}).bad_channels) == [99]
    assert list(data1_bad.concat_data(data2).bad_channels) == [99]
    data2_bad = dataclasses.replace(data2, channels={}, bad_channels={ch2.ch_num: mass2.core.channel.BadChannel(ch2, None, "", None)})
    combined = mass2.Channels.combine_channels("samplecode", {"a": data1, "b": data2_bad})
    assert list(combined.channels) == [] and list(combined.bad_channels) == [ch2.ch_num]


def test_ljh_fractional_record(tmp_path):
    "Verify that it's allowed to open an LJH file with an non-integer # of binary records"
    npulses = 10
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    ljh = mass2.LJHFile.open(p.pulse_folder / "20230626_run0001_chan4102.ljh")
    assert ljh.npulses >= 2 * npulses
    binary_size1 = int((npulses + 0.5) * ljh.pulse_size_bytes)
    binary_size2 = (2 * npulses) * ljh.pulse_size_bytes
    total_size1 = binary_size1 + ljh.header_size

    input_file_path = ljh.filename
    ragged_ljh_file_path = tmp_path / "test_file.ljh"

    with open(input_file_path, "rb") as source_file:
        data_to_copy_initially = source_file.read(total_size1)
        data_to_append_later = source_file.read(binary_size2 - binary_size1)
    with open(ragged_ljh_file_path, "wb") as destination_file:
        destination_file.write(data_to_copy_initially)

    ljh2 = mass2.LJHFile.open(ragged_ljh_file_path)
    assert ljh2.npulses == npulses
    assert ljh2.header_size == ljh.header_size
    assert ljh2.pulse_size_bytes * ljh2.npulses + ljh2.header_size < os.path.getsize(ragged_ljh_file_path)
    for i in range(npulses):
        assert np.all(ljh2.read_trace(i) == ljh.read_trace(i))

    with open(ragged_ljh_file_path, "ab") as destination_file:
        destination_file.write(data_to_append_later)

    ljh3 = ljh2.reopen_binary()
    assert ljh3.npulses == 2 * npulses
    assert ljh3.header_size == ljh.header_size
    assert ljh3.pulse_size_bytes * ljh3.npulses + ljh3.header_size == os.path.getsize(ragged_ljh_file_path)
    for i in range(npulses):
        assert np.all(ljh3.read_trace(i) == ljh.read_trace(i))


def test_follow_mass_filtering_rst():  # noqa: PLR0914
    rng = np.random.default_rng(3)

    n = 504
    Maxsignal = 1000.0
    sigma_noise = 1.0
    tau = [0.05, 0.25]
    t = np.linspace(-1, 1, n)
    npre = int((t < 0).sum())
    signal = np.exp(-t / tau[1]) - np.exp(-t / tau[0])
    signal[t <= 0] = 0
    signal *= Maxsignal / signal.max()

    noise_covar = np.zeros(n)
    noise_covar[0] = sigma_noise**2
    noise_model1 = mass2.core.noise_algorithms.EmpiricalToeplitzNoiseModel(noise_covar, n)
    maker = mass2.core.FilterMaker(signal, npre, noise_model1, peak=Maxsignal)
    mass_filter = maker.compute_5lag()

    assert mass_filter.nominal_peak == pytest.approx(1000, rel=1e-2)
    assert mass_filter.variance**0.5 == pytest.approx(0.1549, rel=1e-3)
    assert mass_filter.predicted_v_over_dv == pytest.approx(2741.65, rel=1e-3)
    assert mass_filter.filter_records(signal)[0] == pytest.approx(Maxsignal)

    npulses = 250
    noise_traces = rng.standard_normal((npulses, n))
    pulse_traces = np.tile(signal, (npulses, 1)) + noise_traces
    frametime_s = 1e-5

    meta = mass2.ChannelMetadata(
        "dummy for test",
        data_source=None,
        ch_num=0,
        frametime_s=frametime_s,
        n_presamples=n // 2,
        n_samples=n,
        extra_metadata={"continuous": True},
    )

    df_noise = dummy_dataframe(npulses)
    noise_ch = mass2.NoiseChannel(df_noise, meta, PulseDataFromNumpy(noise_traces))
    noise_model2 = noise_ch.model_noise(pulse_length=n)
    df = dummy_dataframe(npulses)
    pulseframer = PulseDataFromNumpy(pulse_traces)
    ch = mass2.Channel(df, meta, npulses=npulses, noise=noise_model2, pulseframer=pulseframer)
    ch = ch.filter5lag()
    step: mass2.core.OptimalFilterStep = ch.steps[-1]  # type: ignore
    assert isinstance(step, mass2.core.OptimalFilterStep)
    filter: mass2.core.Filter = step.filter
    assert filter.predicted_v_over_dv == pytest.approx(mass_filter.predicted_v_over_dv, rel=0.1)
    assert np.mean(ch.df["5lagy"].to_numpy()) == pytest.approx(Maxsignal, rel=1e-2)
    assert Maxsignal / (2.355 * np.std(ch.df["5lagy"].to_numpy())) == pytest.approx(mass_filter.predicted_v_over_dv, rel=5e-2)
    assert filter._filter_type == "5lag"

    assert isinstance(ch.last_avg_pulse, np.ndarray)
    assert isinstance(ch.last_noise_autocorrelation, np.ndarray)
    psd = ch.last_noise_psd()
    assert psd is not None
    assert isinstance(psd[1], np.ndarray)
    assert isinstance(ch.last_v_over_dv, float)


def test_get_pulses_2d():
    rng = np.random.default_rng(1)
    npulses = 10
    frametime_s = 0.5
    meta = mass2.ChannelMetadata(
        "dummy for test",
        data_source=None,
        ch_num=0,
        frametime_s=frametime_s,
        n_presamples=npulses // 2,
        n_samples=npulses,
        extra_metadata={"continuous": True},
    )
    noise_traces = rng.standard_normal((npulses, 5))
    df_noise = dummy_dataframe(npulses)
    noise_ch = mass2.NoiseChannel(df=df_noise, meta=meta, pulseframer=PulseDataFromNumpy(noise_traces))
    pulses = noise_ch.get_records_2d()
    assert pulses.shape[0] == 10
    assert pulses.shape[1] == 5


def test_ravel_behavior():
    a = np.arange(50).reshape(10, 5)
    assert np.allclose(a[0, :], np.arange(5))
    assert np.allclose(a.ravel(), np.arange(50))


def test_concat_dfs_with_concat_state():
    df1 = pl.DataFrame({"a": [1, 2, 3]})
    df2 = pl.DataFrame({"a": [7, 8]})
    df_concat = mass2.core.misc.concat_dfs_with_concat_state(df1, df2)
    assert df_concat.shape == (5, 2)
    assert df_concat["concat_state"].to_list() == [0] * 3 + [1] * 2
    df_concat2 = mass2.core.misc.concat_dfs_with_concat_state(df_concat, df2)
    assert df_concat2.shape == (7, 2)
    df_concat3 = mass2.core.misc.concat_dfs_with_concat_state(df_concat.reverse(), df2)
    assert df_concat3["concat_state"].to_list()[-2:] == [2, 2]
    df_nested = mass2.core.misc.concat_dfs_with_concat_state(df2, df_concat)
    assert df_nested["concat_state"].to_list() == [0] * 2 + [1] * 3 + [2] * 2
    df_empty_first = mass2.core.misc.concat_dfs_with_concat_state(df1.clear(), df2)
    assert df_empty_first["concat_state"].to_list() == [1] * 2


def test_col_map_step():
    ch = dummy_channel()
    assert ch.pulseframer is not None
    raw_df = ch.pulseframer.load_raw_chunk(0, ch.npulses)
    ch = dataclasses.replace(ch, df=ch.df.with_columns(raw_df))

    def std_of_pulses_chunk(pulse):
        return np.std(pulse)

    ch2 = ch.with_column_map_step("pulse", "std_of_pulses", std_of_pulses_chunk)
    assert ch2.df["std_of_pulses"][0] == np.std(ch2.df["pulse"].to_numpy()[0, :])
    step = ch2.steps[-1]
    assert step.inputs == ["pulse"]
    assert step.output == ["std_of_pulses"]


def test_pretrig_mean_jump_fix_step():
    ch = dummy_channel()
    pretrig_mean = np.arange(len(ch.df)) % 50 + 725
    ch = ch.with_columns(pretrig_mean=pretrig_mean)
    ch2 = ch.correct_pretrig_mean_jumps(period=50)
    assert all(np.diff(ch2.df["ptm_jf"].to_numpy()) == 1)
    step = ch2.steps[-1]
    assert step.inputs == ["pretrig_mean", "subframecount"]
    assert step.output == ["ptm_jf"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfilename = os.path.join(tmpdir, "steps.pkl")
        ch2.save_recipes(tmpfilename)
        steps2 = mass2.safe_dill.load_signed(tmpfilename)
        assert len(steps2) == 1
        assert isinstance(steps2[0][0], mass2.core.recipe.PretrigMeanJumpFixStep)


def test_extract_column_names_from_polars_expr():
    extract = mass2.core.misc.extract_column_names_from_polars_expr
    assert set(extract(pl.col("a"))) == set(["a"])
    assert set(extract(pl.col("a") + pl.col("b"))) == set(["a", "b"])
    assert set(extract(pl.col("a") * pl.col("b"))) == set(["a", "b"])


def test_select_step():
    ch = dummy_channel()
    n = len(ch.df)
    ch = ch.with_columns(a=np.arange(n), b=(2 * np.arange(n)))
    ch2 = ch.with_select_step({"a*5": pl.col("a") * 5, "a+b": pl.col("a") + pl.col("b")})
    assert all(ch2.df["a*5"].to_numpy() == ch.df["a"].to_numpy() * 5)
    assert all(ch2.df["a+b"].to_numpy() == ch.df["a"].to_numpy() + ch.df["b"].to_numpy())
    step = ch2.steps[-1]
    assert set(step.inputs) == set(["a", "b"])
    assert set(step.output) == set(["a*5", "a+b"])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfilename = os.path.join(tmpdir, "steps.pkl")
        ch2.save_recipes(tmpfilename)
        steps2 = mass2.safe_dill.load_signed(tmpfilename)
        assert len(steps2) == 1
        assert isinstance(steps2[0][0], mass2.core.recipe.SelectStep)


def test_filtering_steps():
    "Make sure we can compute and apply both 5-lag and ATS-type optimal filters."
    t = np.arange(-25, 25)
    signal = 10000 * (np.exp(-t / 12.0) - np.exp(-t / 3.0))
    signal[t < 0] = 0
    ch = dummy_channel(npulses=100, signal=signal)
    ch = ch.filter5lag(f_3db=20000)
    ch = ch.filter1lag(f_3db=20000)
    ch = ch.summarize_pulses()
    ch = ch.filterATS(f_3db=20000)
    for field in ("5lagy", "5lagx", "1lagy", "ats_x", "ats_y"):
        assert not (np.allclose(ch.df[field].to_numpy().mean(), 0))
    assert np.allclose(ch.df["1lagx"].to_numpy().mean(), 0)


def test_filter_output_not_replaced_by_peak_columns():
    t = np.arange(-25, 25)
    signal = 10000 * (np.exp(-t / 12.0) - np.exp(-t / 3.0))
    signal[t < 0] = 0
    ch = dummy_channel(npulses=100, signal=signal)
    ref = ch.filter1lag(f_3db=20000)
    ch = ch.filter5lag(f_3db=20000, peak_x_col="peak_x", peak_y_col="peak_y").filter1lag(f_3db=20000)
    assert np.array_equal(ch.df["1lagy"].to_numpy(), ref.df["1lagy"].to_numpy())
    assert "peak_y" in ch.df.columns


def test_categorize_step():
    ch = dummy_channel(npulses=10)
    n = len(ch.df)
    ch = ch.with_columns(a=np.arange(n), b=(2 * np.arange(n)))
    category_condition_dict = {
        "alessthan5": pl.col("a") < 5,
        "b10": pl.col("b") == 10,
    }
    ch2 = ch.with_categorize_step(category_condition_dict=category_condition_dict)
    step = ch2.steps[-1]
    assert set(step.inputs) == set(["a", "b"])
    assert step.output == ["category"]
    df = ch2.df.with_columns(pl.Series("expected", ["alessthan5"] * 5 + ["b10"] + ["fallback"] * 4))
    assert (df["expected"] == df["category"].cast(str)).all()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfilename = os.path.join(tmpdir, "steps.pkl")
        ch2.save_recipes(tmpfilename)
        steps2 = mass2.safe_dill.load_signed(tmpfilename)
        assert len(steps2) == 1
        assert isinstance(steps2[0][0], mass2.core.recipe.CategorizeStep)


def test_with_good_expr_true_keeps_cuts():
    ch = dummy_channel(npulses=10).with_columns(a=np.arange(10))
    ch = ch.with_good_expr(pl.col("a") < 4)
    for extra in (pl.lit(True), True):
        assert len(ch.with_good_expr(extra).good_df(["a"])) == 4
    assert len(ch.with_good_expr(pl.lit(True), replace=True).good_df(["a"])) == 10


def test_include_exclude():
    "Check that both the include and exclude lists work as intended"
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    data9 = mass2.Channels.from_ljh_folder(p.pulse_folder, exclude_ch_nums=[4102])
    assert set(data9.channels.keys()) == {4109}
    data2 = mass2.Channels.from_ljh_folder(p.pulse_folder, include_ch_nums=[4102])
    assert set(data2.channels.keys()) == {4102}


def test_steps():
    "Apply some steps, and be sure that `Recipe.trim_dead_ends(...) works"

    def squareme(d):
        return d**2

    def _do_steps(ch: mass2.Channel) -> mass2.Channel:
        return (
            ch
            .summarize_pulses()
            .with_good_expr_pretrig_rms_and_postpeak_deriv(8, 8)
            .filter5lag(f_3db=10000)
            .with_column_map_step("pretrig_rms", "pointless_pretrig_meansq", squareme)
            .driftcorrect(indicator_col="pretrig_mean", uncorrected_col="5lagy", use_expr=pl.lit(True))
            .with_column_map_step("postpeak_deriv", "pointless_otherthing", squareme)
        )

    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    data = mass2.Channels.from_ljh_folder(p.pulse_folder, exclude_ch_nums=[4102])
    data = data.add_noise_analysis(p.noise_folder)
    data = data.map(_do_steps)
    ch = data.channels[4109]

    steps = ch.steps
    assert len(steps) == 5

    def is_in_calsteps(x: mass2.core.RecipeStep, steps: mass2.core.Recipe) -> bool:
        for s in steps:
            if x.name == s.name and set(x.inputs) == set(s.inputs) and set(x.output) == set(s.output):
                return True
        return False

    trim_steps = steps.trim_dead_ends(["5lagy_dc"])
    assert len(trim_steps) == 3
    for i, expect in enumerate((True, True, False, True, False)):
        assert is_in_calsteps(steps[i], trim_steps) == expect

    trim_steps = steps.trim_dead_ends(["5lagy_dc", "pretrig_rms", "5lagx"])
    assert len(trim_steps) == 3
    for i, expect in enumerate((True, True, False, True, False)):
        assert is_in_calsteps(steps[i], trim_steps) == expect

    trim_steps = steps.trim_dead_ends(["pointless_pretrig_meansq"])
    assert len(trim_steps) == 2
    assert trim_steps[1] is steps[2]
    for i, expect in enumerate((True, False, True, False, False)):
        assert is_in_calsteps(steps[i], trim_steps) == expect

    with pytest.raises(ValueError):
        steps.trim_dead_ends("this field doesn't exist")


def test_trim_dead_ends_keeps_good_expr_columns():
    ch0 = dummy_channel(npulses=20).with_columns(a=np.arange(20))
    ch = ch0.with_select_step({"b": pl.col("a") * 2}).with_good_expr(pl.col("b") < 10)
    ch = ch.with_select_step({"c": pl.col("a") + 1})
    trim_steps = ch.steps.trim_dead_ends(["c"])
    assert len(trim_steps) == 2
    assert len(ch0.with_steps(trim_steps).good_df(["c"])) == 5


def test_trim_dead_ends_keeps_change_time_zone():
    start, end = pl.datetime(2025, 1, 1, 10, time_zone="UTC"), pl.datetime(2025, 1, 1, 10, 0, 9, time_zone="UTC")
    t = pl.datetime_range(start, end, "1s", eager=True)
    ch0 = dummy_channel(npulses=10).with_columns(timestamp=t)
    ch = ch0.with_step(mass2.core.ChangeTimeZoneStep.new("Asia/Tokyo"))
    ch = ch.with_select_step({"hour": pl.col("timestamp").dt.hour()})
    trimmed = ch0.with_steps(ch.steps.trim_dead_ends("hour"))
    assert trimmed.df["hour"].to_list() == ch.df["hour"].to_list() == [19] * 10


def test_with_more_channels_new_overrule_good_and_bad():
    a = mass2.Channels({n: dummy_channel(npulses=5, ch_num=n) for n in (1, 2)}, "A").set_bad(1, "dead")
    b = mass2.Channels({1: dummy_channel(npulses=5, ch_num=1)}, "B")
    c = a.with_more_channels(b)
    assert sorted(c.channels) == [1, 2] and not c.bad_channels
    d = b.with_more_channels(mass2.Channels({1: dummy_channel(npulses=5, ch_num=1)}, "D").set_bad(1, "dead"))
    assert not d.channels and sorted(d.bad_channels) == [1]


def test_save_analysis(tmpdir):
    ch_num = 94
    bad_num = 95
    ch = dummy_channel(ch_num=ch_num)
    ch = ch.summarize_pulses().with_good_expr_pretrig_rms_and_postpeak_deriv()
    ch2 = dummy_channel(ch_num=bad_num)
    ch2 = ch2.summarize_pulses().with_good_expr_pretrig_rms_and_postpeak_deriv()
    bch = ch2.as_bad(None, "testing that bad channels also get saved/restored", backtrace=None)
    data = mass2.Channels({ch_num: ch}, description="dummy dataset", bad_channels={bad_num: bch})

    dir = pathlib.Path(tmpdir)
    savefile = dir / "test_save"
    actual_savefile = savefile.with_suffix(".zip")
    data.save_analysis(savefile)
    data2 = mass2.Channels.load_analysis(actual_savefile)

    restored_ch = data2.channels[ch_num]
    assert len(restored_ch.df) == len(ch.df)
    assert restored_ch.meta.ch_num == ch_num
    assert_frame_equal(restored_ch.df, ch.df, check_column_order=False)

    restored_ch2 = data2.bad_channels[bad_num]
    assert len(restored_ch2.ch.df) == len(ch2.df)
    assert restored_ch2.ch.meta.ch_num == bad_num
    assert_frame_equal(restored_ch2.ch.df, ch2.df)


def test_save_analysis_with_ljh(tmpdir):
    def _do_steps(ch: mass2.Channel) -> mass2.Channel:
        return ch.summarize_pulses().with_good_expr_pretrig_rms_and_postpeak_deriv(8, 8)

    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    data = mass2.Channels.from_ljh_folder(p.pulse_folder, limit=5000, exclude_ch_nums=[4102])
    data = data.add_noise_analysis(p.noise_folder)
    data = data.map(_do_steps)
    ch = data.channels[4109]

    dir = pathlib.Path(tmpdir)
    savefile = dir / "test_save"
    actual_savefile = savefile.with_suffix(".zip")
    data.save_analysis(savefile)
    data2 = mass2.Channels.load_analysis(actual_savefile)

    restored_ch = data2.channels[4109]
    assert restored_ch.meta.ch_num == 4109
    assert len(restored_ch.df) == len(ch.df)
    assert_frame_equal(restored_ch.df, ch.df, check_column_order=False)


def test_load_analysis_keeps_saved_timestamp(tmpdir):
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    ch = mass2.Channel.from_ljh(str(p.pulse_folder / "20230626_run0001_chan4109.ljh"), max_pulses=200)
    ch = ch.with_step(mass2.core.ChangeTimeZoneStep.new("Pacific/Fiji"))
    savefile = pathlib.Path(tmpdir) / "test_save.zip"
    mass2.Channels({ch.ch_num: ch}, description="tz").save_analysis(savefile)
    restored_ch = mass2.Channels.load_analysis(savefile).channels[ch.ch_num]
    assert_frame_equal(restored_ch.df, ch.df, check_column_order=False)


def test_change_time_zone():
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    filename = p.pulse_folder / "20230626_run0001_chan4109.ljh"
    ch = mass2.Channel.from_ljh(str(filename))

    new_tz = "Pacific/Fiji"
    if mass2.core.channel._local_timezone_name == new_tz:
        new_tz = "Pacific/Tokyo"

    df1 = ch.df.with_columns(pl.col(pl.Datetime).dt.convert_time_zone(new_tz))
    step = mass2.core.ChangeTimeZoneStep.new(new_tz)
    ch2 = ch.with_step(step)
    df2 = ch2.df
    assert (df1["timestamp"] == df2["timestamp"]).all()
    assert ch.df["timestamp"].dtype != df2["timestamp"].dtype


def test_change_time_zone_keeps_good_expr():
    p = pulsedata.pulse_noise_ljh_pairs["20230626"]
    ch = mass2.Channel.from_ljh(str(p.pulse_folder / "20230626_run0001_chan4109.ljh"), max_pulses=200).summarize_pulses()
    ch = ch.with_good_expr(pl.col("pretrig_rms") < pl.col("pretrig_rms").median())
    n_good = len(ch.good_df(["pretrig_rms"]))
    assert n_good < len(ch.df)
    ch2 = ch.with_step(mass2.core.ChangeTimeZoneStep.new("Pacific/Fiji"))
    assert len(ch2.good_df(["pretrig_rms"])) == n_good


def test_replay_after_good_expr_replaced_by_true():
    ch = dummy_channel(npulses=10).with_columns(x=np.arange(10.0)).with_good_expr(pl.col("x") > 5)
    ch = ch.with_column_map_step("x", "a", lambda v: 2 * v).with_good_expr(pl.lit(True), replace=True)
    ch = ch.with_column_map_step("x", "b", lambda v: 3 * v)
    replayed = dummy_channel(npulses=10).with_columns(x=np.arange(10.0)).with_steps(ch.steps)
    assert len(replayed.good_df()) == len(ch.good_df()) == 10


def test_experiment_state_naive_channel_timestamps():
    t = pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 1, 1, 0, 0, 9), "1s", eager=True)
    ch = dummy_channel(npulses=10).with_columns(timestamp=t)
    t_es = pl.Series([t[0], t[5]]).dt.replace_time_zone("UTC").dt.convert_time_zone("Pacific/Fiji")
    df_es = pl.DataFrame({"timestamp": t_es, "state_label": ["A", "B"]})
    labels = ch.with_experiment_state_df(df_es).df["state_label"].to_list()
    assert labels == ["A"] * 5 + ["B"] * 5


def test_experiment_state_ns_time_unit():
    t = pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 1, 1, 0, 0, 9), "1s", eager=True)
    ch = dummy_channel(npulses=10).with_columns(timestamp=t)
    df_es = pl.DataFrame({"timestamp": pl.Series([t[0], t[5]]).dt.cast_time_unit("ns"), "state_label": ["A", "B"]})
    labels = ch.with_experiment_state_df(df_es).df["state_label"].to_list()
    assert labels == ["A"] * 5 + ["B"] * 5


def test_experiment_state_twice_raises():
    t = pl.datetime_range(pl.datetime(2025, 1, 1), pl.datetime(2025, 1, 1, 0, 0, 9), "1s", eager=True)
    ch = dummy_channel(npulses=10).with_columns(timestamp=t)
    df_es = pl.DataFrame({"timestamp": [t[0], t[5]], "state_label": ["A", "B"]})
    ch = ch.with_experiment_state_df(df_es)
    with pytest.raises(ValueError, match="state_label"):
        ch.with_experiment_state_df(df_es)


def test_good_df_and_bad_df_partition_null_rows():
    ch = dummy_channel(npulses=10).with_columns(label=pl.Series(["A"] * 4 + ["B"] * 3 + [None] * 3))
    ch = ch.with_good_expr(pl.col("label") == "A")
    assert len(ch.good_df()) == 4
    assert len(ch.bad_df()) == 6


def test_channel_mismatched_n_samples():
    ch = dummy_channel()
    assert ch.pulseframer is not None
    raw_df = ch.pulseframer.load_raw_chunk(0, ch.npulses)
    ch = dataclasses.replace(ch, df=ch.df.with_columns(raw_df))
    bad_header = dataclasses.replace(ch.meta, n_samples=ch.meta.n_samples + 1)
    with pytest.raises(ValueError, match="n_samples"):
        mass2.Channel(ch.df, bad_header, npulses=ch.npulses, noise=ch.noise)


def test_ch_from_numpy():
    nsamp, npulses = 100, 60
    raw = np.random.default_rng().normal(10000, 1000, size=(nsamp, npulses)).astype(np.int16)
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = os.path.join(tmpdir, "data.npy")
        np.save(fname, raw)

        ch = mass2.Channel.from_numpy(10000, nsamp // 2, fname, fname, "description", ch_num=5)
        data = mass2.Channels.from_oneChannel(ch)
        assert data.ch0.noise is not None
        assert data.ch0.pulseframer is not None
        raw_df1 = data.ch0.pulseframer.load_raw_chunk(0, npulses)
        for i in range(npulses):
            assert np.all(raw_df1["pulse"][i].to_numpy() == raw[:, i])


def test_ch_from_numpy_invert_unsigned():
    raw = np.arange(1000, 1600, dtype=np.uint16).reshape(20, 30)
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = os.path.join(tmpdir, "data.npy")
        np.save(fname, raw)
        ch = mass2.Channel.from_numpy(10000, 10, fname, invert_data=True, timestamps=False)
        assert ch.pulseframer is not None
        pulse = ch.pulseframer.load_raw_chunk(0, 1)["pulse"][0].to_numpy()
        assert np.array_equal(pulse, -raw[:, 0].astype(float))


def test_ch_from_numpy2():
    pulse_noise_pair = pulsedata.numpy["noise_limited_optical_tes"]
    noisepath = pulse_noise_pair.noise
    pulsepath = pulse_noise_pair.pulse
    rate = 16000.0
    npre = 300
    ch = mass2.Channel.from_numpy(rate, npre, pulsepath, noisepath, "description", ch_num=5)
    data = mass2.Channels.from_oneChannel(ch)
    assert data.ch0.noise is not None
    assert data.ch0.pulseframer is not None
    raw_df = data.ch0.pulseframer.load_raw_chunk(0, ch.npulses)
    for i in range(ch.npulses):
        pulse = raw_df["pulse"][i].to_numpy()
        assert np.all(pulse < 5000) and np.all(pulse > -5000)


def test_flux_jump_correction_non_time_ordered_data():
    PERIOD = 4096
    Npulses = 40
    steps = 400
    ptm_jumpy = np.arange(Npulses, dtype=np.float32) * steps + 2000
    assert ptm_jumpy[-1] - ptm_jumpy[0] > PERIOD
    ptm_correct = ptm_jumpy.copy()
    ptm_jumpy[10:20] += 2 * PERIOD
    info = {"pretrig_mean": ptm_jumpy, "subframecount": np.arange(Npulses) * 10000000}
    df = pl.DataFrame(info)
    meta = mass2.ChannelMetadata("", None, 100, 1e-5, 100, 200)
    ch = mass2.Channel(df, meta, Npulses)

    assert np.all(df["pretrig_mean"].to_numpy() == ptm_jumpy)
    ch1 = ch.correct_pretrig_mean_jumps(period=PERIOD)
    assert np.all(ch1.df["pretrig_mean"].to_numpy() == ptm_jumpy)
    assert np.all(ch1.df["ptm_jf"].to_numpy() == ptm_correct)

    shuffled_df = ch.df.sample(fraction=1.0, shuffle=True, seed=91)
    ch2 = dataclasses.replace(ch, df=shuffled_df)

    ch3 = ch2.correct_pretrig_mean_jumps(period=PERIOD)
    sort_idx = ch3.df["subframecount"].to_numpy().argsort()
    assert np.all(ch3.df["ptm_jf"].to_numpy()[sort_idx] == ptm_correct)


def test_plot_hists_without_groups():
    ch = dummy_channel(npulses=10).with_columns(x=np.arange(10.0), state_label=pl.lit(None, dtype=pl.String))
    edges = np.arange(11.0)
    centers, counts = ch.plot_hists("x", edges, "state_label")
    assert np.allclose(centers, edges[:-1] + 0.5) and counts == {}


def test_pretrig_mean_jump_fix_without_subframecount():
    ptm = np.arange(20.0) * 30 % 256 + 1000
    for col in ("framecount", "timestamp"):
        df = pl.DataFrame({"pretrig_mean": ptm, col: np.arange(20)})
        ch = mass2.Channel(df, mass2.ChannelMetadata("", None, 100, 1e-5, 100, 200), 20)
        out = ch.correct_pretrig_mean_jumps(period=256).df["ptm_jf"].to_numpy()
        assert np.allclose(out, np.unwrap(ptm % 256, period=256))


@dataclass
class _DummyEnergyCalibration:
    """Minimal stand-in for EnergyCalibration in unit tests."""

    scale: float
    offset: float = 0.0

    def ph2energy(self, ph: np.ndarray) -> np.ndarray:
        return np.asarray(ph, dtype=float) * self.scale + self.offset

    def energy2ph(self, energy: np.ndarray) -> np.ndarray:
        return (np.asarray(energy, dtype=float) - self.offset) / self.scale

    def plotgain(self, axis: plt.Axes | None = None) -> plt.Axes:  # ruff: ignore[no-self-use]
        if axis is None:
            _, axis = plt.subplots()
        return axis


def test_with_user_calibration_default_and_custom_output() -> None:
    """Verify with_user_calibration adds a UserCalibrationStep, computes output, and preserves good_expr."""
    cal = _DummyEnergyCalibration(scale=2.5, offset=10.0)
    ch = dummy_channel(npulses=8).with_columns(ph=np.arange(8, dtype=float) * 100.0)
    ch = ch.with_good_expr(pl.col("ph") >= 200.0)

    ch_default = ch.with_user_calibration(cal=cal, uncal="ph")  # type: ignore[arg-type]
    assert "energy" in ch_default.df.columns
    assert np.allclose(ch_default.df["energy"].to_numpy(), np.arange(8) * 250.0 + 10.0)
    assert len(ch_default.steps) == 1
    assert isinstance(ch_default.steps[-1], mass2.core.rough_cal.UserCalibrationStep)
    assert ch_default.steps[-1].inputs == ["ph"]
    assert ch_default.steps[-1].output == ["energy"]
    assert len(ch_default.good_df(["energy"])) == 6

    ch_custom = ch_default.with_user_calibration(cal=cal, uncal="ph", output="energy_keV")  # type: ignore[arg-type]
    assert "energy_keV" in ch_custom.df.columns
    assert np.allclose(ch_custom.df["energy_keV"].to_numpy(), np.arange(8) * 250.0 + 10.0)
    assert len(ch_custom.steps) == 2
    assert ch_custom.steps[-1].output == ["energy_keV"]


def test_with_user_calibration_duplicate_output_raises() -> None:
    """Verify applying with_user_calibration when the output column already exists raises ValueError."""
    cal = _DummyEnergyCalibration(scale=1.5)
    ch = dummy_channel(npulses=5).with_columns(ph=np.arange(5, dtype=float), energy=np.zeros(5))

    with pytest.raises(ValueError, match="already exist"):
        ch.with_user_calibration(cal=cal, uncal="ph")  # type: ignore[arg-type]
