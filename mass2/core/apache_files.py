import argparse
import glob
import numpy as np
import os
import polars as pl
import pyarrow as pa
from pyarrow import ipc
import pyarrow.parquet as pq
import re
import shutil
import time
from abc import ABC
from collections.abc import Iterable
from pathlib import Path

from .ljhutil import filename_glob_expand
from .ljhfiles import LJHFile
from .misc import PulseDataFramer

import tzlocal

_local_timezone_name = tzlocal.get_localzone_name()

"""
`class ArrowFile`, an implementation of PulseDataFramer for Arrow IPC Feather files or
IPC Stream files. This is a new format for storing raw pulse data, and is intended to replace the older LJH file format.

Also, functions to translate NIST LJH file format into a new format based on:
- Apache Parquet (for compression and long-term archiving)
- Apache Arrow (for hot analysis of new pulse data)

See especially the script `ljh2arrow`
"""


def _validate_channel_filter(lf: pl.LazyFrame, chan_col: str, chan_num: int | None) -> pl.LazyFrame:
    """Filter a LazyFrame to an exact integer match on `chan_col` when `chan_num` is given."""
    if chan_num is None:
        return lf
    if isinstance(chan_num, bool) or not isinstance(chan_num, int):
        raise TypeError(f"chan_num must be an int or None, got {type(chan_num).__name__}")
    schema = lf.collect_schema()
    if chan_col not in schema:
        raise KeyError(f"Channel column {chan_col!r} not found in schema {list(schema.keys())}")
    dtype = schema[chan_col]
    if not dtype.is_integer():
        raise TypeError(f"Expected integer dtype for {chan_col!r}, got {dtype}")
    return lf.filter(pl.col(chan_col) == pl.lit(chan_num, dtype=dtype))


class ArrowFile(PulseDataFramer, ABC):
    """Base PulseDataFramer for reading raw pulses from Arrow IPC Feather or Stream files.

    This abstract base class is the parent of both:
    * ArrowFeatherFile: for reading Arrow IPC Feather files using Polars LazyFrame scanning
    * ArrowStreamFile: for reading Arrow IPC Stream files by loading the entire file into memory and filtering via Polars LazyFrame

    Usual usage will be `file = mass2.core.apache_files.ArrowFile.open(path, chan_num=chan_num)` to
    get an instance of either `ArrowFeatherFile` or `ArrowStreamFile`, depending on the file type.
    The file type is NOT inferred from the file extension, but by opening and looking for the Feather
    file magic string b"ARROW1".
    """

    def __init__(
        self,
        path: str | Path,
        chan_num: int | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
    ) -> None:
        """Initialize an ArrowFile reader configuration.

        Parameters
        ----------
        path : str | Path
            Path to the Arrow IPC file.
        chan_num : int | None, optional
            Exact integer channel number to select, or ``None`` for all rows,
            by default ``None``.
        chan_col : str, optional
            Column name holding channel numbers, by default ``"channel_number"``.
        pulse_col : str, optional
            Column name holding pulse records, by default ``"pulse"``.
        """
        self.path = Path(path)
        self.chan_num = chan_num
        self.chan_col = chan_col
        self.pulse_col = pulse_col

    @classmethod
    def open(
        cls,
        path: str | Path,
        chan_num: int | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
    ) -> "ArrowFile":
        """Open an Arrow IPC file and return an appropriate ``ArrowFile`` instance.

        Inspects the file header to distinguish Arrow IPC Feather (file) format
        from Arrow IPC Stream format and returns the matching subclass.

        Parameters
        ----------
        path : str | Path
            Path to the Arrow IPC Feather or Stream file.
        chan_num : int | None, optional
            Exact integer channel number to select, or ``None`` for all rows,
            by default ``None``.
        chan_col : str, optional
            Column name holding channel numbers, by default ``"channel_number"``.
        pulse_col : str, optional
            Column name holding pulse records, by default ``"pulse"``.

        Returns
        -------
        ArrowFile
            An ``ArrowFeatherFile`` or ``ArrowStreamFile`` instance configured
            for ``path``.
        """
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(6)
        if magic == b"ARROW1":
            return ArrowFeatherFile(p, chan_num=chan_num, chan_col=chan_col, pulse_col=pulse_col)
        return ArrowStreamFile(p, chan_num=chan_num, chan_col=chan_col, pulse_col=pulse_col)

    def _select_columns(self, df: pl.DataFrame, extra_fields: Iterable[str]) -> pl.DataFrame:
        """Select the pulse column and any requested extra fields from a DataFrame.

        Parameters
        ----------
        df : pl.DataFrame
            Source DataFrame containing pulse and metadata columns.
        extra_fields : Iterable[str]
            Additional column names to include alongside ``self.pulse_col``.

        Returns
        -------
        pl.DataFrame
            DataFrame containing ``self.pulse_col`` followed by ``extra_fields``.

        Raises
        ------
        KeyError
            If any requested column is missing from ``df``.
        """
        extras = list(extra_fields)
        cols = [self.pulse_col, *extras]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found in {self.path}: {missing}")
        return df.select(cols)


class ArrowFeatherFile(ArrowFile):
    """PulseDataFramer implementation for Arrow IPC Feather (file) format.

    Uses Polars lazy scanning (``pl.scan_ipc``) to apply exact integer channel
    filtering and column projection over indexed pulse records.
    """

    def __init__(
        self,
        path: str | Path,
        chan_num: int | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
    ) -> None:
        """Initialize a Feather-backed ``ArrowFile`` and evaluate pulse count.

        Parameters
        ----------
        path : str | Path
            Path to the Arrow IPC Feather file.
        chan_num : int | None, optional
            Exact integer channel number to select, or ``None`` for all rows,
            by default ``None``.
        chan_col : str, optional
            Column name holding channel numbers, by default ``"channel_number"``.
        pulse_col : str, optional
            Column name holding pulse records, by default ``"pulse"``.
        """
        super().__init__(path=path, chan_num=chan_num, chan_col=chan_col, pulse_col=pulse_col)
        self._lf: pl.LazyFrame = _validate_channel_filter(pl.scan_ipc(self.path), self.chan_col, self.chan_num)
        self._npulses: int = int(self._lf.select(pl.len()).collect().item())

    @property
    def npulses(self) -> int:
        """Total number of available pulses after any channel filtering."""
        return self._npulses

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load a strided slice of raw pulses as a Polars DataFrame.

        Parameters
        ----------
        start : int
            Starting pulse index (inclusive).
        stop : int
            Ending pulse index (exclusive), clamped to ``self.npulses``.
        step : int, optional
            Step between pulse indices, by default ``1``.
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            DataFrame containing the requested slice of pulses.
        """
        stop = min(stop, self.npulses)
        if start >= stop or (step > 0 and start >= self.npulses):
            return self._select_columns(self._lf.limit(0).collect(), extra_fields)
        df = self._lf.slice(start, max(stop - start, 0)).collect()
        if step != 1:
            df = df[slice(0, len(df), step)]
        return self._select_columns(df, extra_fields)

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load a single raw pulse by index as a one-row Polars DataFrame.

        Parameters
        ----------
        id : int
            Zero-based pulse index within the filtered pulses.
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            One-row DataFrame for pulse ``id``.

        Raises
        ------
        IndexError
            If ``id`` is outside ``0 <= id < self.npulses``.
        """
        if id < 0 or id >= self.npulses:
            raise IndexError(f"Pulse index {id} out of range for {self.npulses} pulses")
        df = self._lf.slice(id, 1).collect()
        return self._select_columns(df, extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load multiple raw pulses in the exact order of ``ids``.

        Parameters
        ----------
        ids : Iterable[int]
            Zero-based pulse indices to retrieve (duplicates and out-of-order
            indices are preserved).
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            DataFrame containing the requested pulses in order.
        """
        id_list = [int(i) for i in ids]
        if not id_list:
            return self._select_columns(self._lf.limit(0).collect(), extra_fields)
        # Collect only needed columns via LazyFrame, then gather in exact requested order (preserving duplicates).
        cols = list(dict.fromkeys([self.pulse_col, *extra_fields]))
        df = self._lf.select(cols).collect()
        idx_arr = np.asarray(id_list, dtype=np.int64)
        return df[idx_arr]


class ArrowStreamFile(ArrowFile):
    """PulseDataFramer implementation for Arrow IPC Stream format.

    Reads record batches from an Arrow IPC stream, applies exact integer channel
    filtering via a Polars ``LazyFrame``, and serves slices or indexed pulses."""

    def __init__(
        self,
        path: str | Path,
        chan_num: int | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
    ) -> None:
        """Initialize a stream-backed ``ArrowFile`` and apply channel filtering.

        Parameters
        ----------
        path : str | Path
            Path to the Arrow IPC Stream file.
        chan_num : int | None, optional
            Exact integer channel number to select, or ``None`` for all rows,
            by default ``None``.
        chan_col : str, optional
            Column name holding channel numbers, by default ``"channel_number"``.
        pulse_col : str, optional
            Column name holding pulse records, by default ``"pulse"``.
        """
        super().__init__(path=path, chan_num=chan_num, chan_col=chan_col, pulse_col=pulse_col)
        with pa.memory_map(str(self.path), "r") as source:
            table = ipc.open_stream(source).read_all()
        df = pl.from_arrow(table)
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"Expected Polars DataFrame from Arrow table, got {type(df).__name__}")
        lf = _validate_channel_filter(df.lazy(), self.chan_col, self.chan_num)
        self._df: pl.DataFrame = lf.collect()

    @property
    def npulses(self) -> int:
        """Total number of available pulses after any channel filtering."""
        return self._df.height

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load a strided slice of raw pulses as a Polars DataFrame.

        Parameters
        ----------
        start : int
            Starting pulse index (inclusive).
        stop : int
            Ending pulse index (exclusive), clamped to ``self.npulses``.
        step : int, optional
            Step between pulse indices, by default ``1``.
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            DataFrame containing the requested slice of pulses.
        """
        stop = min(stop, self.npulses)
        sliced = self._df[slice(start, stop, step)]
        return self._select_columns(sliced, extra_fields)

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load a single raw pulse by index as a one-row Polars DataFrame.

        Parameters
        ----------
        id : int
            Zero-based pulse index within the filtered pulses.
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            One-row DataFrame for pulse ``id``.

        Raises
        ------
        IndexError
            If ``id`` is outside ``0 <= id < self.npulses``.
        """
        if id < 0 or id >= self.npulses:
            raise IndexError(f"Pulse index {id} out of range for {self.npulses} pulses")
        return self._select_columns(self._df.slice(id, 1), extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        """Load multiple raw pulses in the exact order of ``ids``.

        Parameters
        ----------
        ids : Iterable[int]
            Zero-based pulse indices to retrieve (duplicates and out-of-order
            indices are preserved).
        extra_fields : Iterable[str], optional
            Additional column names to include alongside ``self.pulse_col``,
            by default ``[]``.

        Returns
        -------
        pl.DataFrame
            DataFrame containing the requested pulses in order.
        """
        id_list = [int(i) for i in ids]
        if not id_list:
            return self._select_columns(self._df.clear(), extra_fields)
        idx_arr = np.asarray(id_list, dtype=np.int64)
        return self._select_columns(self._df[idx_arr], extra_fields)


def translate_external_trigger(args: argparse.Namespace) -> None:
    """Convert an external trigger binary file into a Parquet file.

    Looks for at most one ``*_external_trigger.bin`` file in ``args.base_dir``,
    skips its single header line, reads ``int64`` subframe counts into a
    Polars DataFrame with column ``ext_trig_subframecount``, and writes
    ``<name>_external_trigger.parquet`` to ``args.output``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI options including ``base_dir``, ``output``, ``force``,
        ``dry_run``, and ``verbose``.

    Raises
    ------
    AssertionError
        If more than one ``*_external_trigger.bin`` file is found.
    OSError
        If the target Parquet file already exists and ``args.force`` is false.
    """
    base = Path(args.base_dir)
    output = Path(args.output)
    pattern = str(base / "*_external_trigger.bin")
    trig_files = glob.glob(pattern)
    nf = len(trig_files)
    assert nf < 2, f"Expect no more than one *_external_trigger.bin file, found {nf}"
    if nf == 0:
        if args.verbose:
            print("No external trigger file found")
        return
    binary_path = trig_files[0]
    input_basename = os.path.basename(binary_path)
    output_basename = input_basename.replace(".bin", ".parquet")
    parquet_path = output / output_basename
    if not args.force and os.path.exists(parquet_path):
        raise OSError(f"Cannot overwrite {parquet_path} without --force argument.")
    print(f"Converting {binary_path}\n-> {parquet_path}")

    with open(binary_path, "rb") as _f:
        _header_line = _f.readline()  # read the one header line before opening the binary data
        external_trigger_subframe_count = np.fromfile(_f, "int64")
        df = pl.DataFrame({"ext_trig_subframecount": external_trigger_subframe_count})
    net = len(df)
    print(f"We found {net} external triggers in {binary_path}")

    if args.dry_run:
        return
    df.write_parquet(parquet_path)


def copy_experiment_state(base_dir: Path | str, output: Path | str) -> None:
    """Copy experiment state text files from the input directory to the output directory.

    Parameters
    ----------
    base_dir : Path
        The input directory containing the experiment state files.
    output : Path
        The output directory where the files will be copied.
    """
    state_files = Path(base_dir).glob("*_experiment_state.txt")
    for sf in state_files:
        shutil.copy(sf, output)


def generate_ljh_metadata_df(ljh: dict[int, LJHFile]) -> pl.DataFrame:
    """Build a Polars DataFrame summarizing header metadata across LJH files.

    Parameters
    ----------
    ljh : dict[int, LJHFile]
        Mapping from channel number to an opened ``LJHFile`` instance.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns ``channel_number``, ``timebase``, ``nsamples``,
        ``npresamples``, ``subframediv``, ``filename``, and ``ljh_version``.
    """
    files = list(ljh.values())
    return pl.DataFrame({
        "channel_number": [f.channum for f in files],
        "timebase": [f.timebase for f in files],
        "nsamples": [f.nsamples for f in files],
        "npresamples": [f.npresamples for f in files],
        "subframediv": [f.subframediv for f in files],
        "filename": [f.filename for f in files],
        "ljh_version": [str(f.ljh_version) for f in files],
    })


def translate_ljh_files(args: argparse.Namespace) -> None:
    """Translate ``*_chan*.ljh`` files into Arrow IPC files plus a TOML configuration file.

    Reads all matching LJH files in ``args.base_dir``, writes a
    ``*_configuration.toml`` summary in ``args.output``, dispatches to
    ``mix_ljh_arrow`` when ``args.mix`` is true or ``convert_ljh_arrow``
    otherwise, and creates a ``COMPLETE`` marker file.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI options controlling input/output paths, dry-run behavior,
        and single-channel vs. mixed-channel output.
    """
    base = Path(args.base_dir)
    output = Path(args.output)
    pattern = base / "*_chan*.ljh"
    ljh_filenames = filename_glob_expand(str(pattern))
    if len(ljh_filenames) == 0:
        print("No LJH files to translate")
        return

    ljhfiles: dict[int, LJHFile] = {}
    metadata_name = ""
    for in_fname in ljh_filenames:
        matches = re.search(r"chan(\d+)\.ljh", in_fname)
        if matches:
            ch = matches.groups()[0]
            ch_num = int(ch)
            ljhfiles[ch_num] = LJHFile.open(in_fname)
            if not metadata_name:
                metadata_name = Path(in_fname).name.replace(f"_chan{ch_num}.ljh", "_configuration.toml")
    print(f"There are {len(ljhfiles)} LJH files to read:")
    print(f"Channels: {ljhfiles.keys()}")
    out_path = str(output / metadata_name)
    print(f"Writing {out_path}")
    if not args.dry_run:
        ljh = list(ljhfiles.values())[0]
        datecode = "unknown"
        with open(out_path, "wt", encoding="ascii") as f:
            for line in [
                "# ===============================================================",
                "# TOML file created by ljh2arrow script",
                f"# created at {time.ctime()}",
                "# ===============================================================",
                "",
                f"Datecode = '{datecode}'",
                f"Timebase = {ljh.timebase}",
                f"Nsamples = {ljh.nsamples}",
                f"Npresamples = {ljh.npresamples}",
                f"Channels = {list(ljhfiles.keys())}",
                f"SubFrameDivisions = {ljh.subframediv}",
            ]:
                f.write(line + "\n")

    if args.mix:
        mix_ljh_arrow(ljhfiles, args)
    else:
        convert_ljh_arrow(ljhfiles, args)
    Path(output / "COMPLETE").touch(mode=0o644)


def mix_ljh_arrow(ljhfiles: dict[int, LJHFile], args: argparse.Namespace) -> None:  # noqa: PLR0914
    """Convert single-channel LJH files into time-sliced, mixed-channel Arrow IPC streams.

    Iterates over subframe windows across all channels, batches pulses with
    columns ``pulse``, ``subframecount``, ``timestamp``, and ``channel_number``,
    writes each file as an Arrow IPC stream (``.arrows_WAL``), and renames
    completed files to ``.arrows_timeorder``.

    Parameters
    ----------
    ljhfiles : dict[int, LJHFile]
        Mapping from channel number to an opened ``LJHFile`` instance.
    args : argparse.Namespace
        CLI options specifying ``output``, ``batch``, ``period``, ``max_mb``,
        ``sleep``, ``dry_run``, and ``verbose``.
    """
    # Extract the timing information (subframe count and posix timestamps) as dictionaries
    # of numpy arrays, indexed by channel number.
    ljh0 = next(iter(ljhfiles.values()))
    stem = Path(ljh0.filename).stem
    matches = re.search(r"^(.*)_chan\d+$", stem)
    assert matches, f"did not find pattern *_chan[digits] in file stem {stem}"
    prefix = matches.group(1)

    frames_per_sec = 1 / ljh0.timebase
    if ljh0.subframediv is None:
        subframes_per_sec = int(64 * frames_per_sec)
    else:
        subframes_per_sec = int(ljh0.subframediv * frames_per_sec)
    subframes_per_batch = int(args.batch * subframes_per_sec)
    subframes_per_file = int(args.period * subframes_per_sec)

    first_subframe = np.min([ljh._mmap[0]["subframecount"] for ljh in ljhfiles.values()])
    final_subframe = np.max([ljh._mmap[-1]["subframecount"] for ljh in ljhfiles.values()])
    next_idx = {k: 0 for k in ljhfiles.keys()}

    # Construct the Arrow files to contain `args.period` seconds of data apiece.
    output = Path(args.output)
    print(f"Writing arrow files to directory {output}/")

    nsamples = ljh0.nsamples
    raw_schema = pl.Schema([
        ("pulse", pl.Array(pl.UInt16, shape=(nsamples,))),
        ("subframecount", pl.Int64),
        ("timestamp", pl.Datetime(time_unit="us", time_zone="America/Denver")),
    ])

    # Loop over files. Every args.period, close file and start a new one.
    output_number = 0
    while first_subframe < final_subframe:
        last_subframe = first_subframe + subframes_per_file
        out_name = f"{prefix}_{output_number:04d}.arrows_WAL"
        out_path = str(output / out_name)

        duration = (last_subframe - first_subframe) / subframes_per_sec
        print(f"Analyzing subframes {first_subframe}-{last_subframe}. Duration: {duration:.4f} s")
        if args.dry_run:
            print(f"Writing {out_name}")
            first_subframe = last_subframe
            output_number += 1
            continue

        all_batches: list[pl.DataFrame] = []
        batch_first_subframe = first_subframe
        size_MB = 0.0
        while batch_first_subframe < last_subframe:
            batch_last_subframe = batch_first_subframe + subframes_per_batch
            all_df: list[pl.DataFrame] = []

            # For each LJH file, find the contiguous group of pulses that match this Arrow file batch
            # range of subframes: [batch_first_subframe, batch_last_subframe].
            for k, v in ljhfiles.items():
                start = next_idx[k]
                last_allowable_idx = v.npulses
                if start >= last_allowable_idx:
                    continue

                # Guess that 64 records is enough; if not, keep doubling the set until we have enough.
                step = 64
                while True:
                    stop = start + step
                    if stop > last_allowable_idx:
                        stop = last_allowable_idx
                        break
                    if v._mmap[stop - 1]["subframecount"] >= batch_last_subframe:
                        break
                    step *= 2
                sfc = v._mmap[start:stop]["subframecount"]
                number_in_range = int((sfc < batch_last_subframe).sum())
                end = start + number_in_range
                next_idx[k] = end
                if end <= start:
                    if args.verbose:
                        print(f"     chan {k:2d} has no records")
                    continue

                mmap = v._mmap[start:end]
                df = (
                    pl
                    .DataFrame(
                        {
                            "pulse": mmap["pulse"],
                            "subframecount": mmap["subframecount"],
                            "timestamp": mmap["posix_usec"],
                        },
                        schema=raw_schema,
                    )
                    .with_columns(
                        channel_number=pl.lit(k),
                    )
                    .with_columns(pl.from_epoch("timestamp", time_unit="us"))
                )
                all_df.append(df)
            batch_first_subframe = batch_last_subframe
            if len(all_df) == 0:
                continue
            complete_df = pl.concat(all_df, rechunk=True)
            df_size_mb = float(complete_df.estimated_size("megabytes"))
            all_batches.append(complete_df)
            size_MB += df_size_mb
            print(f"  Created batch {len(all_batches):4d} of size {df_size_mb:6.3f} MB, {len(complete_df)} rows")
            if size_MB >= args.max_mb:
                break

        # Write the Arrow IPC file, one batch at a time, and prepare for next iteration.
        # Guard against having no batches--if none, move to the next subframe range.
        if len(all_batches) == 0:
            continue

        first_table = all_batches[0].to_arrow()
        ipc_schema = first_table.schema
        print(f"Writing {out_name}", end="\n\r")
        with pa.OSFile(out_path, "wb") as f:
            with ipc.new_stream(f, ipc_schema) as writer:
                for i, df in enumerate(all_batches):
                    table = df.to_arrow()
                    writer.write_table(table)
                    print(f"\bWriting batch number: {i}", end="\r")
                    time.sleep(args.sleep)
                print()

        final_ouput_name = Path(out_path).with_suffix(".arrows_timeorder")
        os.rename(out_path, final_ouput_name)

        # Ready for the next IPC file
        first_subframe = batch_first_subframe
        output_number += 1


def convert_ljh_arrow(ljhfiles: dict[int, LJHFile], args: argparse.Namespace) -> None:
    """Convert each channel's LJH file into a separate single-channel Arrow IPC file.

    Parameters
    ----------
    ljhfiles : dict[int, LJHFile]
        Mapping from channel number to an opened ``LJHFile`` instance.
    args : argparse.Namespace
        CLI options specifying ``output`` and ``dry_run``.
    """
    for chnum, ljh in ljhfiles.items():
        ljhpath = Path(ljh.filename)
        ljhstem = ljhpath.stem
        outpath = Path(args.output) / (ljhstem + ".arrow")
        print(f"Converting chan {chnum:4d}: {ljhpath} -> {outpath}")
        if args.dry_run:
            continue

        df, _dfheader = ljh.to_polars(keep_raw_pulses=True)
        df.write_ipc(outpath)


def main_ljh2arrow() -> None:
    """CLI entry point for converting LJH files into Arrow IPC files.

    Parses command-line arguments (including ``--mix`` to toggle mixed-channel
    streaming output versus single-channel Arrow files), prepares the output
    directory, and runs external trigger conversion, experiment state copying,
    and LJH file translation.
    """
    parser = argparse.ArgumentParser(description="Convert a set of LJH files to single-channel or mixed-channel Arrow IPC files")
    parser.add_argument(
        "base_dir",
        type=str,
        help="directory of files to process, with *_chan*.ljh as the LJH files",
    )
    parser.add_argument("-o", "--output", type=str, help="Write output to this directory (default: same as base_dir)")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite existing data")
    parser.add_argument("-n", "--dry-run", action="store_true", help="Dry run: say what would be done, but don't do it")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose mode; print extra info to terminal")
    parser.add_argument(
        "--mix",
        action="store_true",
        default=False,
        help="Mix all channels into rotating Arrow IPC stream files instead of writing single-channel Arrow files",
    )
    parser.add_argument(
        "-m", "--max-mb", type=float, default=500, help="Maximum arrow file size in MB when --mix is set (default=500)"
    )
    parser.add_argument(
        "-p",
        "--period",
        type=float,
        default=300,
        help="Period for starting new Arrow IPC stream files in seconds when --mix is set (default=300)",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=float,
        default=5,
        help="Period for starting a new record batch within an arrow file in seconds when --mix is set (default=5)",
    )
    parser.add_argument(
        "-s",
        "--sleep",
        type=float,
        default=0,
        help="Sleep this many seconds between writing each batch when --mix is set (default=0)",
    )
    args = parser.parse_args()
    if not args.output:
        args.output = args.base_dir
    if not args.dry_run:
        Path(args.output).mkdir(parents=True, exist_ok=True)

    translate_external_trigger(args)
    copy_experiment_state(Path(args.base_dir), Path(args.output))
    translate_ljh_files(args)


def _get_parser(description: str, base_dir_help: str) -> argparse.ArgumentParser:
    """Create a shared argument parser for Arrow/Parquet directory conversions.

    Parameters
    ----------
    description : str
        Help description shown for the subcommand or CLI tool.
    base_dir_help : str
        Help text describing the positional ``base_dir`` argument.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser with ``base_dir``, ``output_dir``, ``--force``,
        and ``--dry-run``.
    """
    parser = argparse.ArgumentParser(description=description)
    # Using type=Path directly parses the string into a Path object
    parser.add_argument("base_dir", type=Path, help=base_dir_help)
    parser.add_argument("output_dir", type=Path, help="write output to this directory")
    parser.add_argument("-f", "--force", action="store_true", help="overwrite existing data")
    parser.add_argument("-n", "--dry-run", action="store_true", help="dry run: say what would be done, but don't do it")
    return parser


def main_arrow2parquet() -> None:
    """CLI entry point for converting ``*_chan*.arrow`` files to Parquet files."""
    parser = _get_parser(
        description="Convert a set of single-channel arrow IPC files to equivalent parquet files",
        base_dir_help="directory of files to process, with *_chan*.arrow as the arrow files",
    )
    args = parser.parse_args()
    base = Path(args.base_dir)
    out = Path(args.output_dir)
    arrow_parquet(base, out, arrow2parquet=True, dry_run=args.dry_run, force=args.force)


def main_parquet2arrow() -> None:
    """CLI entry point for converting ``*_chan*.parquet`` files to Arrow IPC files."""
    parser = _get_parser(
        description="Convert a set of single-channel parquet files to equivalent arrow IPC files",
        base_dir_help="directory of files to process, with *_chan*.parquet as the parquet files",
    )
    args = parser.parse_args()
    base = Path(args.base_dir)
    out = Path(args.output_dir)
    arrow_parquet(base, out, arrow2parquet=False, dry_run=args.dry_run, force=args.force)


def arrow_parquet(base: Path, out: Path, arrow2parquet: bool, dry_run: bool = False, force: bool = False) -> None:
    """Convert channel Arrow IPC files to Parquet or Parquet files to Arrow IPC.

    Also copies matching auxiliary files (``channel_metadata.parquet``,
    ``*experiment_state.txt``, and ``*external_trigger*.bin``) from ``base``
    to ``out``.

    Parameters
    ----------
    base : Path
        Directory containing input ``*_chan*.<suffix>`` files and auxiliary files.
    out : Path
        Destination directory for converted files and copied auxiliary files.
    arrow2parquet : bool
        If ``True``, convert ``*.arrow`` files to ``*.parquet``; if ``False``,
        convert ``*.parquet`` files to ``*.arrow``.
    dry_run : bool, optional
        If ``True``, print planned actions without creating directories, copying
        files, or converting data, by default ``False``.
    force : bool, optional
        If ``True``, overwrite existing files in ``out``; otherwise skip them,
        by default ``False``.
    """
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)

    # Copy auxiliary files
    files_to_copy = {"channel_metadata.parquet", "*experiment_state.txt", "*external_trigger*.bin"}
    for pattern in files_to_copy:
        for f in base.glob(pattern):
            newpath = out / f.name
            if newpath.exists() and not force:
                print(f"Skipping {f.name} (already exists). Use --force to overwrite.")
                continue
            print(f"Copying {f} -> {newpath}")
            if not dry_run:
                shutil.copy2(f, newpath)

    if arrow2parquet:
        oldsuffix, newsuffix = "arrow", "parquet"
    else:
        oldsuffix, newsuffix = "parquet", "arrow"

    for f in base.glob(f"*_chan*.{oldsuffix}"):
        newpath = out / f.with_suffix(f".{newsuffix}").name
        if newpath.exists() and not force:
            print(f"Skipping {f.name} (already exists). Use --force to overwrite.")
            continue
        print(f"Converting {f} -> {newpath}")
        if not dry_run:
            if arrow2parquet:
                pl.scan_ipc(f).sink_parquet(newpath)
            else:
                pl.scan_parquet(f).sink_ipc(newpath)


def analyze_compression(file_path: str) -> None:
    """Print Parquet row-group, column, and overall compression statistics.

    Reads only the Parquet metadata footer so large datasets are not loaded
    into memory.

    Parameters
    ----------
    file_path : str
        Path to the Parquet file to inspect.
    """
    # Read only the metadata footer (does not load the massive data arrays into RAM)
    # Run it on your archive file
    # analyze_compression("/telemetry_data/archive/experiments/experiment_id=Run_042/data.parquet")
    metadata = pq.read_metadata(file_path)

    total_compressed = 0
    total_uncompressed = 0

    print(f"--- Compression Report for: {file_path} ---")
    print(f"Total Rows: {metadata.num_rows}")
    print(f"Total Row Groups: {metadata.num_row_groups}\n")

    # Iterate through every row group and every column chunk inside it
    for rg_idx in range(metadata.num_row_groups):
        row_group = metadata.row_group(rg_idx)

        for col_idx in range(row_group.num_columns):
            col_chunk = row_group.column(col_idx)

            # Tally the byte sizes
            total_compressed += col_chunk.total_compressed_size
            total_uncompressed += col_chunk.total_uncompressed_size

            # Optional: Print per-column stats for the first row group
            if rg_idx == 0:
                col_name = col_chunk.path_in_schema
                comp_size = col_chunk.total_compressed_size
                uncomp_size = col_chunk.total_uncompressed_size
                ratio = uncomp_size / comp_size if comp_size > 0 else 0
                print(f"Column '{col_name}': {ratio:.2f}x compression ({comp_size} bytes)")

    # Calculate total efficiency
    overall_ratio = total_uncompressed / total_compressed if total_compressed > 0 else 0
    space_saved = (1 - (total_compressed / total_uncompressed)) * 100 if total_uncompressed > 0 else 0

    print("\n--- Overall File Totals ---")
    print(f"Uncompressed Size: {total_uncompressed / (1024**2):.2f} MB")
    print(f"Compressed Size:   {total_compressed / (1024**2):.2f} MB")
    print(f"Compression Ratio: {overall_ratio:.2f}x")
    print(f"Space Saved:       {space_saved:.1f}%")


if __name__ == "__main__":
    main_ljh2arrow()
