"""Unit tests for the LJH-to-Arrow/Parquet conversion and utility functions."""

from __future__ import annotations

import argparse
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import tomllib

from dataclasses import dataclass
from pathlib import Path
from pyarrow import ipc
from unittest.mock import patch


from mass2.core import apache_files as af
from mass2.core.apache_files import ArrowFile, ArrowFeatherFile, ArrowStreamFile


@dataclass
class FakeLJHFile:
    """Lightweight stand-in for LJHFile for unit testing."""

    channum: int
    filename: str
    timebase: float
    nsamples: int
    npresamples: int
    npulses: int
    subframediv: int | None
    _mmap: np.ndarray
    ljh_version: str = "2.2"

    @classmethod
    def open(cls, path: str | Path) -> FakeLJHFile:
        p = Path(path)
        ch = 0
        for part in reversed(p.stem.split("_")):
            if part.startswith("chan") and part[4:].isdigit():
                ch = int(part[4:])
                break
        dtype = np.dtype([
            ("pulse", np.uint16, (4,)),
            ("subframecount", np.int64),
            ("posix_usec", np.int64),
        ])
        npulses = 3
        arr = np.zeros(npulses, dtype=dtype)
        for i in range(npulses):
            arr[i]["pulse"] = np.arange(4, dtype=np.uint16) + np.uint16(i * 10 + ch)
            arr[i]["subframecount"] = 100 + i * 50 + ch
            arr[i]["posix_usec"] = 1_700_000_000_000_000 + i * 1_000_000
        return cls(
            channum=ch,
            filename=str(p),
            timebase=1e-5,
            nsamples=4,
            npresamples=1,
            npulses=npulses,
            subframediv=10,
            _mmap=arr,
        )

    def to_polars(self, keep_raw_pulses: bool = True) -> tuple[pl.DataFrame, object]:
        data: dict[str, object] = {
            "subframecount": self._mmap["subframecount"],
            "timestamp": self._mmap["posix_usec"],
            "channel_number": np.full(len(self._mmap), self.channum, dtype=np.int64),
        }
        if keep_raw_pulses:
            data["pulse"] = self._mmap["pulse"]
        return pl.DataFrame(data), object()


def _make_args(tmp_path: Path, **overrides: object) -> argparse.Namespace:
    base_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    base_dir.mkdir(exist_ok=True)
    defaults: dict[str, object] = {
        "base_dir": str(base_dir),
        "output": str(out_dir),
        "force": False,
        "dry_run": False,
        "verbose": False,
        "mix": False,
        "max_mb": 500.0,
        "period": 300.0,
        "batch": 5.0,
        "sleep": 0.0,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_translate_external_trigger_no_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = _make_args(tmp_path, verbose=True)
    af.translate_external_trigger(args)
    captured = capsys.readouterr()
    assert "No external trigger file found" in captured.out
    assert not (Path(args.output) / "run001_external_trigger.parquet").exists()


def test_translate_external_trigger_converts_and_respects_force(tmp_path: Path) -> None:
    args = _make_args(tmp_path)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    bin_path = Path(args.base_dir) / "run001_external_trigger.bin"
    subframes = np.array([10, 250, 999], dtype=np.int64)
    with open(bin_path, "wb") as f:
        f.write(b"# header line\n")
        f.write(subframes.tobytes())

    af.translate_external_trigger(args)
    out_parquet = Path(args.output) / "run001_external_trigger.parquet"
    assert out_parquet.exists()
    df = pl.read_parquet(out_parquet)
    assert df.schema == {"ext_trig_subframecount": pl.Int64}
    assert df["ext_trig_subframecount"].to_list() == [10, 250, 999]

    with pytest.raises(OSError):
        af.translate_external_trigger(args)

    args_force = _make_args(tmp_path, force=True)
    af.translate_external_trigger(args_force)
    assert out_parquet.exists()


def test_translate_external_trigger_multiple_files_raises(tmp_path: Path) -> None:
    args = _make_args(tmp_path)
    (Path(args.base_dir) / "a_external_trigger.bin").write_bytes(b"hdr\n")
    (Path(args.base_dir) / "b_external_trigger.bin").write_bytes(b"hdr\n")
    with pytest.raises(AssertionError):
        af.translate_external_trigger(args)


def test_copy_experiment_state(tmp_path: Path) -> None:
    args = _make_args(tmp_path)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    state_file = Path(args.base_dir) / "run001_experiment_state.txt"
    state_file.write_text("state=1", encoding="utf-8")

    af.copy_experiment_state(args.base_dir, args.output)
    copied = Path(args.output) / "run001_experiment_state.txt"
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "state=1"


def test_configuration_toml_metadata(tmp_path: Path) -> None:
    """Verify translate_ljh_files writes *_configuration.toml with expected keys and values."""
    args = _make_args(tmp_path, mix=False)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for ch in (0, 2):
        (Path(args.base_dir) / f"run001_chan{ch}.ljh").write_text("dummy", encoding="utf-8")

    with patch.object(af, "LJHFile", FakeLJHFile):
        af.translate_ljh_files(args)

    toml_path = Path(args.output) / "run001_configuration.toml"
    assert toml_path.exists()

    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    assert cfg["Datecode"] == "unknown"
    assert cfg["Timebase"] == pytest.approx(1e-5)
    assert cfg["Nsamples"] == 4
    assert cfg["Npresamples"] == 1
    assert cfg["Channels"] == [0, 2]
    assert cfg["SubFrameDivisions"] == 10


def test_convert_ljh_arrow_and_translate_ljh_files(tmp_path: Path) -> None:
    args = _make_args(tmp_path, mix=False)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    p0 = Path(args.base_dir) / "run001_chan0.ljh"
    p1 = Path(args.base_dir) / "run001_chan1.ljh"
    p0.write_text("dummy", encoding="utf-8")
    p1.write_text("dummy", encoding="utf-8")

    with patch.object(af, "LJHFile", FakeLJHFile):
        af.translate_ljh_files(args)

    assert (Path(args.output) / "run001_configuration.toml").exists()
    assert (Path(args.output) / "COMPLETE").exists()
    out0 = Path(args.output) / "run001_chan0.arrow"
    out1 = Path(args.output) / "run001_chan1.arrow"
    assert out0.exists() and out1.exists()
    df0 = pl.read_ipc(out0)
    assert "pulse" in df0.columns
    assert df0.height == 3


def test_mix_ljh_arrow_writes_timeorder_stream(tmp_path: Path) -> None:
    args = _make_args(tmp_path, mix=True, period=0.05, batch=0.02, max_mb=10.0)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    ljhfiles = {
        0: FakeLJHFile.open(Path(args.base_dir) / "run001_chan0.ljh"),
        1: FakeLJHFile.open(Path(args.base_dir) / "run001_chan1.ljh"),
    }

    af.mix_ljh_arrow(ljhfiles, args)  # ty: ignore[invalid-argument-type]

    timeorder_files = list(Path(args.output).glob("*.arrows_timeorder"))
    wal_files = list(Path(args.output).glob("*.arrows_WAL"))
    assert len(timeorder_files) >= 1
    assert len(wal_files) == 0

    with pa.memory_map(str(timeorder_files[0]), "r") as mmap:
        reader = ipc.open_stream(mmap)
        table = reader.read_all()
    assert table.num_rows > 0
    assert {"pulse", "subframecount", "timestamp", "channel_number"}.issubset(set(table.schema.names))


def test_mix_ljh_arrow_skips_periods_without_pulses(tmp_path: Path) -> None:
    """A gap in the data longer than ``--period`` produces no file, and the conversion goes on after it."""
    args = _make_args(tmp_path, mix=True, period=0.05, batch=0.02)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    ljh = FakeLJHFile.open(Path(args.base_dir) / "run001_chan0.ljh")
    ljh._mmap["subframecount"][-1] += 500_000  # 0.5 s later, ten periods

    af.mix_ljh_arrow({0: ljh}, args)  # ty: ignore[invalid-argument-type]

    files = sorted(Path(args.output).glob("*.arrows_timeorder"))
    assert [f.name for f in files] == ["run001_0000.arrows_timeorder", "run001_0001.arrows_timeorder"]
    counts = [n for f in files for n in pl.read_ipc_stream(f)["subframecount"]]
    assert counts == ljh._mmap["subframecount"].tolist()


def test_main_ljh2arrow_cli(tmp_path: Path) -> None:
    base_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    base_dir.mkdir()
    (base_dir / "run001_chan0.ljh").write_text("dummy", encoding="utf-8")
    (base_dir / "run001_experiment_state.txt").write_text("ok", encoding="utf-8")

    with (
        patch.object(af, "LJHFile", FakeLJHFile),
        patch("sys.argv", ["ljh2arrow", str(base_dir), "-o", str(out_dir)]),
    ):
        af.main_ljh2arrow()

    assert (out_dir / "run001_chan0.arrow").exists()
    assert (out_dir / "run001_configuration.toml").exists()
    assert (out_dir / "COMPLETE").exists()


def test_get_parser_and_arrow_parquet_roundtrip(tmp_path: Path) -> None:
    parser = af._get_parser("desc", "help text")
    parsed = parser.parse_args(["in_dir", "out_dir", "-f", "-n"])
    assert parsed.base_dir == Path("in_dir")
    assert parsed.output_dir == Path("out_dir")
    assert parsed.force is True
    assert parsed.dry_run is True

    arrow_in = tmp_path / "arrow_in"
    parquet_out = tmp_path / "parquet_out"
    arrow_back = tmp_path / "arrow_back"
    arrow_in.mkdir()

    (arrow_in / "run001_experiment_state.txt").write_text("s", encoding="utf-8")
    (arrow_in / "run001_external_trigger.bin").write_bytes(b"t")
    pl.DataFrame({"pulse": [[1, 2], [3, 4]], "subframecount": [1, 2]}).write_ipc(arrow_in / "run001_chan0.arrow")

    af.arrow_parquet(arrow_in, parquet_out, arrow2parquet=True, force=False)
    assert (parquet_out / "run001_chan0.parquet").exists()
    assert (parquet_out / "run001_experiment_state.txt").exists()
    assert (parquet_out / "run001_external_trigger.bin").exists()

    # Without --force, existing file is skipped
    (parquet_out / "run001_chan0.parquet").write_bytes(b"sentinel")
    af.arrow_parquet(arrow_in, parquet_out, arrow2parquet=True, force=False)
    assert (parquet_out / "run001_chan0.parquet").read_bytes() == b"sentinel"

    # Restore valid Parquet data before reverse conversion
    af.arrow_parquet(arrow_in, parquet_out, arrow2parquet=True, force=True)

    # Reverse conversion: parquet -> arrow
    af.arrow_parquet(parquet_out, arrow_back, arrow2parquet=False, force=True)
    assert (arrow_back / "run001_chan0.arrow").exists()


def test_main_arrow2parquet_and_main_parquet2arrow_cli(tmp_path: Path) -> None:
    arrow_in = tmp_path / "a_in"
    pq_out = tmp_path / "p_out"
    arrow_out = tmp_path / "a_out"
    arrow_in.mkdir()
    pl.DataFrame({"x": [1, 2, 3]}).write_ipc(arrow_in / "run001_chan0.arrow")

    with patch("sys.argv", ["arrow2parquet", str(arrow_in), str(pq_out)]):
        af.main_arrow2parquet()
    assert (pq_out / "run001_chan0.parquet").exists()

    with patch("sys.argv", ["parquet2arrow", str(pq_out), str(arrow_out)]):
        af.main_parquet2arrow()
    assert (arrow_out / "run001_chan0.arrow").exists()


def test_analyze_compression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pq_path = tmp_path / "sample.parquet"
    pl.DataFrame({"pulse": np.arange(100, dtype=np.int16).reshape(20, 5).tolist()}).write_parquet(pq_path)

    af.analyze_compression(str(pq_path))
    out = capsys.readouterr().out
    assert "Compression Report for:" in out
    assert "Total Rows: 20" in out
    assert "Overall File Totals" in out


def _write_feather_file(
    path: Path,
    *,
    pulses: list[list[int]],
    subframecount: list[int],
    channel_number: list[int] | None = None,
    pulse_col: str = "pulse",
    chan_col: str = "channel_number",
) -> Path:
    data: dict[str, object] = {
        pulse_col: pulses,
        "subframecount": subframecount,
    }
    if channel_number is not None:
        data[chan_col] = channel_number
    pl.DataFrame(data).write_ipc(path)
    return path


def _write_stream_file(
    path: Path,
    *,
    batches: list[dict[str, object]],
) -> Path:
    arrow_batches: list[pa.RecordBatch] = []
    schema: pa.Schema | None = None
    for batch_dict in batches:
        df = pl.DataFrame(batch_dict)
        rb = df.to_arrow().to_batches()[0]
        if schema is None:
            schema = rb.schema
        arrow_batches.append(rb)
    assert schema is not None
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_stream(sink, schema) as writer:
            for rb in arrow_batches:
                writer.write_batch(rb)
    return path


def test_open_detects_feather_and_stream(tmp_path: Path) -> None:
    feather_path = _write_feather_file(
        tmp_path / "single.arrow",
        pulses=[[1, 2, 3], [4, 5, 6]],
        subframecount=[10, 20],
    )
    stream_path = _write_stream_file(
        tmp_path / "stream.arrows_timeorder",
        batches=[
            {"pulse": [[10, 11], [12, 13]], "subframecount": [100, 101], "channel_number": [0, 1]},
            {"pulse": [[14, 15], [16, 17]], "subframecount": [102, 103], "channel_number": [0, 2]},
        ],
    )

    f_reader = ArrowFile.open(feather_path)
    s_reader = ArrowFile.open(stream_path, chan_num=0)

    assert isinstance(f_reader, ArrowFeatherFile)
    assert isinstance(s_reader, ArrowStreamFile)
    assert f_reader.npulses == 2
    assert s_reader.npulses == 2


@pytest.mark.parametrize("reader_kind", ["feather", "stream"])
def test_single_and_multichannel_exact_integer_filtering(tmp_path: Path, reader_kind: str) -> None:
    pulses = [[100, 101], [200, 201], [300, 301], [400, 401]]
    subframes = [1, 2, 3, 4]
    chans = [1, 2, 1, 10]

    if reader_kind == "feather":
        p = _write_feather_file(
            tmp_path / "data.arrow",
            pulses=pulses,
            subframecount=subframes,
            channel_number=chans,
        )
    else:
        p = _write_stream_file(
            tmp_path / "data.arrows_timeorder",
            batches=[
                {"pulse": pulses[:2], "subframecount": subframes[:2], "channel_number": chans[:2]},
                {"pulse": pulses[2:], "subframecount": subframes[2:], "channel_number": chans[2:]},
            ],
        )

    all_pulses = ArrowFile.open(p)
    assert all_pulses.npulses == 4

    ch1 = ArrowFile.open(p, chan_num=1)
    assert ch1.npulses == 2
    got = ch1.load_raw_chunk(0, 10)
    assert got.columns == ["pulse"]
    assert got["pulse"].to_list() == [[100, 101], [300, 301]]

    ch_missing = ArrowFile.open(p, chan_num=999)
    assert ch_missing.npulses == 0
    assert ch_missing.load_raw_chunk(0, 10).height == 0


@pytest.mark.parametrize("reader_kind", ["feather", "stream"])
def test_custom_pulse_and_channel_column_names(tmp_path: Path, reader_kind: str) -> None:
    if reader_kind == "feather":
        p = _write_feather_file(
            tmp_path / "custom.arrow",
            pulses=[[7, 8], [9, 10], [11, 12]],
            subframecount=[5, 6, 7],
            channel_number=[3, 4, 3],
            pulse_col="waveform",
            chan_col="ch_id",
        )
    else:
        p = _write_stream_file(
            tmp_path / "custom.arrows_timeorder",
            batches=[
                {
                    "waveform": [[7, 8], [9, 10], [11, 12]],
                    "subframecount": [5, 6, 7],
                    "ch_id": [3, 4, 3],
                }
            ],
        )

    reader = ArrowFile.open(p, chan_num=3, chan_col="ch_id", pulse_col="waveform")
    assert reader.npulses == 2
    df = reader.load_raw_chunk(0, 5, extra_fields=["subframecount"])
    assert df.columns == ["waveform", "subframecount"]
    assert df["waveform"].to_list() == [[7, 8], [11, 12]]
    assert df["subframecount"].to_list() == [5, 7]


@pytest.mark.parametrize("reader_kind", ["feather", "stream"])
def test_load_raw_pulse_chunk_pulses_and_iterate(tmp_path: Path, reader_kind: str) -> None:
    rows = [[i, i * 10] for i in range(6)]
    if reader_kind == "feather":
        p = _write_feather_file(tmp_path / "seq.arrow", pulses=rows, subframecount=list(range(6)))
    else:
        p = _write_stream_file(
            tmp_path / "seq.arrows_timeorder",
            batches=[{"pulse": rows, "subframecount": list(range(6))}],
        )

    reader = ArrowFile.open(p)
    assert reader.npulses == 6

    single = reader.load_raw_pulse(2)
    assert single.shape == (1, 1)
    assert single.columns == ["pulse"]
    assert single["pulse"].to_list() == [[2, 20]]

    chunk = reader.load_raw_chunk(1, 5, step=2)
    assert chunk["pulse"].to_list() == [[1, 10], [3, 30]]

    # Out-of-bounds stop is clamped cleanly just like PulseDataFromNumpy
    clamped = reader.load_raw_chunk(4, 100)
    assert clamped["pulse"].to_list() == [[4, 40], [5, 50]]

    # load_raw_pulses preserves arbitrary order and repeated indices
    picked = reader.load_raw_pulses([5, 1, 5, 0])
    assert picked["pulse"].to_list() == [[5, 50], [1, 10], [5, 50], [0, 0]]

    # Inherited iterate_raw_pulses covers all rows in order
    iterated = list(reader.iterate_raw_pulses(chunksize=4))
    assert len(iterated) == 2
    combined = pl.concat(iterated, how="vertical")
    assert combined["pulse"].to_list() == rows


def test_invalid_channel_filter_arguments(tmp_path: Path) -> None:
    p = _write_feather_file(
        tmp_path / "bad_filter.arrow",
        pulses=[[1, 2], [3, 4]],
        subframecount=[10, 20],
        channel_number=[0, 1],
    )

    with pytest.raises(TypeError):
        ArrowFile.open(p, chan_num=True)  # bool is a subclass of int in Python

    with pytest.raises(TypeError):
        ArrowFile.open(p, chan_num=1.0)  # ty: ignore[invalid-argument-type]

    with pytest.raises(KeyError):
        ArrowFile.open(p, chan_num=0, pulse_col="nonexistent_col")

    # It's an error to name a chan_col wrong only when choosing a single chan_num
    with pytest.raises(KeyError):
        ArrowFile.open(p, chan_num=0, chan_col="nonexistent_col")
    ArrowFile.open(p, chan_num=None, chan_col="nonexistent_col")
    ArrowFile.open(p, chan_num=0, chan_col="channel_number")

    float_chan_path = tmp_path / "float_chan.arrow"
    pl.DataFrame({"pulse": [[1, 2]], "channel_number": [1.0]}).write_ipc(float_chan_path)
    with pytest.raises(TypeError):
        ArrowFile.open(float_chan_path, chan_num=1)


def test_out_of_range_pulse_index_raises(tmp_path: Path) -> None:
    p = _write_feather_file(tmp_path / "short.arrow", pulses=[[1, 2]], subframecount=[1])
    reader = ArrowFile.open(p)
    with pytest.raises(IndexError):
        reader.load_raw_pulse(1)
    with pytest.raises(IndexError):
        reader.load_raw_pulse(-1)
