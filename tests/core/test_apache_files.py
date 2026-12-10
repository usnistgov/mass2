"""Unit tests for the LJH-to-Arrow/Parquet conversion and utility functions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pyarrow as pa
from pyarrow import ipc
import pytest

from mass2.core import apache_files as af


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


def test_generate_ljh_metadata_df() -> None:
    f0 = FakeLJHFile.open("run001_chan0.ljh")
    f2 = FakeLJHFile.open("run001_chan2.ljh")
    df = af.generate_ljh_metadata_df({0: f0, 2: f2})  # ty: ignore[invalid-argument-type]
    assert df.height == 2
    assert set(df.columns) >= {
        "channel_number",
        "timebase",
        "nsamples",
        "npresamples",
        "subframediv",
        "filename",
        "ljh_version",
    }
    assert df["channel_number"].to_list() == [0, 2]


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

    pl.DataFrame({"channel_number": [0, 1]}).write_parquet(arrow_in / "channel_metadata.parquet")
    (arrow_in / "run001_experiment_state.txt").write_text("s", encoding="utf-8")
    (arrow_in / "run001_external_trigger.bin").write_bytes(b"t")
    pl.DataFrame({"pulse": [[1, 2], [3, 4]], "subframecount": [1, 2]}).write_ipc(arrow_in / "run001_chan0.arrow")

    af.arrow_parquet(arrow_in, parquet_out, arrow2parquet=True, force=False)
    assert (parquet_out / "run001_chan0.parquet").exists()
    assert (parquet_out / "channel_metadata.parquet").exists()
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
