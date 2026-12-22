"""
Classes and functions for reading and handling LJH files.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Any
from collections.abc import Iterable
from numpy.typing import NDArray
import os
import numpy as np
import polars as pl
from packaging.version import Version
from abc import abstractmethod

import tzlocal

from mass2.core.channel_metadata import ChannelMetadata

from .misc import PulseDataFramer

_local_timezone_name = tzlocal.get_localzone_name()


@dataclass(frozen=True)
class LJHFile(PulseDataFramer):
    """Represents the header and binary information of a single LJH file.

    Includes the complete ASCII header stored both as a dictionary and a string, and
    key attributes including the number of pulses, number of samples (and presamples)
    in each pulse record, client information stored by the LJH writer, and the filename.

    Also includes a `np.memmap` to the raw binary data. This memmap always starts with
    pulse zero and extends to the last full pulse given the file size at the time of object
    creation. To extend the memmap for files that are growing, use `LJHFile.reopen_binary()`
    to return a new object with a possibly longer memmap.
    """

    filename: str
    channum: int
    dtype: np.dtype
    npulses: int
    timebase: float
    nsamples: int
    npresamples: int
    subframediv: int | None
    client: str
    header: dict
    header_string: str
    header_size: int
    binary_size: int
    _mmap: np.memmap
    ljh_version: Version
    max_pulses: int | None = None

    OVERLONG_HEADER: ClassVar[int] = 100

    def __repr__(self) -> str:
        """A string that can be evaluated to re-open this LJH file."""
        return f"""mass2.core.ljhfiles.LJHFile.open("{self.filename}")"""

    @classmethod
    def open(cls, filename: str | Path, max_pulses: int | None = None) -> LJHFile:
        """Open an LJH file, parsing its header information and returning an LJHFile object."""
        filename = str(filename)
        header_dict, header_string, header_size = cls.read_header(filename)
        channum = header_dict["Channel"]
        timebase = header_dict["Timebase"]
        nsamples = header_dict["Total Samples"]
        npresamples = header_dict["Presamples"]
        client = header_dict.get("Software Version", "UNKNOWN")
        subframediv: int | None = None
        if header_dict["Subframe divisions"] > 0:
            subframediv = header_dict["Subframe divisions"]
        elif header_dict["Number of rows"] > 0:
            subframediv = header_dict["Number of rows"]

        ljh_version = Version(header_dict["Save File Format Version"])
        if ljh_version < Version("2.0.0"):
            raise NotImplementedError("LJH files version 1 are not supported")
        if ljh_version < Version("2.1.0"):
            dtype = np.dtype([
                ("internal_unused", np.uint16),
                ("internal_ms", np.uint32),
                ("pulse", np.uint16, nsamples),
            ])
            concrete_LJHFile_type: type[LJHFile] = LJHFile_2_0
        elif ljh_version < Version("2.2.0"):
            dtype = np.dtype([
                ("internal_us", np.uint8),
                ("internal_unused", np.uint8),
                ("internal_ms", np.uint32),
                ("pulse", np.uint16, nsamples),
            ])
            concrete_LJHFile_type = LJHFile_2_1
        else:
            dtype = np.dtype([
                ("subframecount", np.int64),
                ("posix_usec", np.int64),
                ("pulse", np.uint16, nsamples),
            ])
            concrete_LJHFile_type = LJHFile_2_2
        pulse_size_bytes = dtype.itemsize
        binary_size = os.path.getsize(filename) - header_size

        # Fix long-standing bug in LJH files made by MATTER or XCALDAQ_client:
        # It adds 3 to the "true value" of nPresamples. Assume only DASTARD clients have value correct.
        if "DASTARD" not in client:
            npresamples += 3

        npulses = binary_size // pulse_size_bytes
        if max_pulses is not None:
            npulses = min(max_pulses, npulses)
        mmap = np.memmap(filename, dtype, mode="r", offset=header_size, shape=(npulses,))

        return concrete_LJHFile_type(
            filename,
            channum,
            dtype,
            npulses,
            timebase,
            nsamples,
            npresamples,
            subframediv,
            client,
            header_dict,
            header_string,
            header_size,
            binary_size,
            mmap,
            ljh_version,
            max_pulses,
        )

    @classmethod
    def read_header(cls, filename: str) -> tuple[dict, str, int]:
        """Read in the text header of an LJH file. Return the header parsed into a dictionary,
        the complete header string (in case you want to generate a new LJH file from this one),
        and the size of the header in bytes. The file does not remain open after this method.

        Returns:
            (header_dict, header_string, header_size)

        Args:
            filename: path to the file to be opened.
        """
        # parse header into a dictionary
        header_dict: dict[str, Any] = {}
        with open(filename, "rb") as fp:
            i = 0
            lines = []
            while True:
                line = fp.readline().decode()
                lines.append(line)
                i += 1
                if line.startswith("#End of Header"):
                    break
                elif not line:
                    raise Exception("reached EOF before #End of Header")
                elif i > cls.OVERLONG_HEADER:
                    raise Exception(f"header is too long--seems not to contain '#End of Header'\nin file {filename}")
                # ignore lines without ":"
                elif ":" in line:
                    a, b = line.split(":", maxsplit=1)
                    a = a.strip()
                    b = b.strip()
                    header_dict[a] = b
            header_size = fp.tell()
        header_string = "".join(lines)

        # Convert values from header_dict into numeric types, when appropriate
        header_dict["Filename"] = filename
        for name, datatype in (
            ("Channel", int),
            ("Timebase", float),
            ("Total Samples", int),
            ("Presamples", int),
            ("Number of columns", int),
            ("Number of rows", int),
            ("Subframe divisions", int),
            ("Timestamp offset (s)", float),
        ):
            # Have to convert to float first, as some early LJH have "Channel: 1.0"
            header_dict[name] = datatype(float(header_dict.get(name, -1)))
        return header_dict, header_string, header_size

    @property
    def pulse_size_bytes(self) -> int:
        """The size in bytes of each binary pulse record (including the timestamps)"""
        return self.dtype.itemsize

    def recreate_for_worker(self) -> LJHFile:
        """Return a live instance suitable for use in a spawned worker process."""
        # File-backed PulseDataFramers that use memory-mapped files must re-open the file in the worker process.
        return self.reopen_binary()

    def reopen_binary(self, max_pulses: int | None = None) -> LJHFile:
        """Reopen the underlying binary section of the LJH file, in case its size has changed,
        without re-reading the LJH header section.

        Parameters
        ----------
        max_pulses : Optional[int], optional
            A limit to the number of pulses to memory map or None for no limit, by default None

        Returns
        -------
        Self
            A new `LJHFile` object with the same header but a new memmap and number of pulses.
        """
        current_binary_size = os.path.getsize(self.filename) - self.header_size
        npulses = current_binary_size // self.pulse_size_bytes
        if max_pulses is not None:
            npulses = min(max_pulses, npulses)
        mmap = np.memmap(
            self.filename,
            self.dtype,
            mode="r",
            offset=self.header_size,
            shape=(npulses,),
        )
        return dataclasses.replace(
            self,
            npulses=npulses,
            _mmap=mmap,
            max_pulses=max_pulses,
            binary_size=current_binary_size,
        )

    @property
    def subframecount(self) -> NDArray:
        """Return a copy of the subframecount memory map.

        Old LJH versions don't have this: return zeros, unless overridden by derived class (LJHFile_2_2 will be the only one).

        Returns
        -------
        np.ndarray
            An array of subframecount values for each pulse record.
        """
        return np.zeros(self.npulses, dtype=np.int64)

    @property
    @abstractmethod
    def datatimes_raw(self) -> NDArray:
        """Return a copy of the raw timestamp (posix usec) memory map.

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, copy chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of timestamp values for each pulse record, in microseconds since the epoh (1970).
        """
        raise NotImplementedError("illegal: this is an abstract base class")

    @property
    def datatimes_float(self) -> NDArray:
        """Compute pulse record times in floating-point (seconds since the 1970 epoch).

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, compute on chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of pulse record times in floating-point (seconds since the 1970 epoch).
        """
        return self.datatimes_raw / 1e6

    def read_trace(self, i: int) -> NDArray:
        """Return a single pulse record from an LJH file.

        Parameters
        ----------
        i : int
            Pulse record number (0-indexed)

        Returns
        -------
        ArrayLike
            A view into the pulse record.
        """
        return self._mmap["pulse"][i]

    def read_trace_with_timing(self, i: int) -> tuple[int, int, NDArray]:
        """Return a single data trace as (subframecount, posix_usec, pulse_record)."""
        pulse_record = self.read_trace(i)
        return (self.subframecount[i], self.datatimes_raw[i], pulse_record)

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        stop = min(stop, self.npulses)
        s = slice(start, stop, step)
        return self._load_raw(s, extra_fields)

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return self._load_raw([id], extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return self._load_raw(list(ids), extra_fields)

    def _load_raw(self, selection: slice | int | list[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        data = {"pulse": self._mmap["pulse"][selection]}
        schema = pl.Schema({"pulse": pl.Array(pl.UInt16, self.nsamples)})
        df = pl.DataFrame(data, schema=schema)
        return df.with_columns(pl.Series(field, self._mmap[field][selection]) for field in extra_fields)

    def to_polars(
        self,
        first_pulse: int = 0,
        keep_posix_usec: bool = False,
        force_continuous: bool = False,
        keep_raw_pulses: bool = False,
    ) -> tuple[pl.DataFrame, ChannelMetadata]:
        """Convert this LJH file to a Polars dataframes for the binary data and a ChannelMetadata

        Parameters
        ----------
        first_pulse : int, optional
            The pulse dataframe starts with this pulse record number, by default 0
        keep_posix_usec : bool, optional
            Whether to keep the raw `posix_usec` field in the pulse dataframe, by default False
        force_continuous : bool
            Whether to claim that the data stream is actually continuous (because it cannot be learned from
            data for LJH files before version 2.2.0). Only relevant for noise data files.
        keep_raw_pulses : bool
            Whether to have raw pulse data as column "pulse" in the DataFrame, by default False.
            Keeping them can be convenient for small files,  but for large analysis with many channels,
            you MUST set this to False, or memory consumption by the data frames can exceed your RAM.

        Returns
        -------
        tuple[pl.DataFrame, ChannelMetadata]
            (df, meta)
            df: the dataframe containing raw pulse information, one row per pulse
            meta: a ChannelMetadata containing the information from the LJH file header

            The polars series "timestamp" will be converted to the time zone name
            returned by tzlocal.get_localzone_name()
        """
        data = {
            "pulse": self._mmap["pulse"][first_pulse:],
            "posix_usec": self.datatimes_raw[first_pulse:],
            "subframecount": self.subframecount[first_pulse:],
        }
        schema_map: dict[str, pl.DataType | type[pl.DataType]] = {
            "pulse": pl.Array(pl.UInt16, self.nsamples),
            "posix_usec": pl.UInt64,
            "subframecount": pl.UInt64,
        }
        if not keep_raw_pulses:
            del data["pulse"]
            del schema_map["pulse"]
        schema = pl.Schema(schema_map)
        df = pl.DataFrame(data, schema=schema)
        df = df.select(
            pl.from_epoch("posix_usec", time_unit="us").dt.convert_time_zone(_local_timezone_name).alias("timestamp")
        ).with_columns(df)
        if not keep_posix_usec:
            df = df.drop("posix_usec")
        continuous = self.is_continuous or force_continuous
        # header_df = pl.DataFrame(self.header).with_columns(continuous=continuous)
        descript = f"LJH file {self.header['Filename']}"
        meta = ChannelMetadata(
            descript,
            self.header["Filename"],
            self.header["Channel"],
            self.header["Timebase"],
            self.header["Presamples"],
            self.header["Total Samples"],
            self.header["Subframe divisions"],
            extra_metadata={"continuous": continuous},
        )
        return df, meta

    def write_truncated_ljh(self, filename: str, npulses: int) -> None:
        """Write an LJH copy of this file, with a limited number of pulses.

        Parameters
        ----------
        filename : str
            The path where a new LJH file will be created (or replaced).
        npulses : int
            Number of pulse records to write
        """
        npulses = min(npulses, self.npulses)
        with open(filename, "wb") as f:
            f.write(self.header_string.encode("utf-8"))
            f.write(self._mmap[:npulses].tobytes())

    @property
    def is_continuous(self) -> bool:
        """Is this LJH file made of a perfectly continuous data stream?

        For pre-version 2.2 LJH files, we cannot discern from the data.
        So just claim False. (LJH_2_2 subtype will override by actually computing.)

        Returns
        -------
        bool
            Whether every record is strictly continuous with the ones before and after
        """
        return False

    def __getstate__(self) -> dict[str, Any]:
        """Define what gets pickled (ignore the live mmap in self.pulseframer)."""
        state = self.__dict__.copy()
        state.pop("_mmap", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Define what gets unpickled (you have to re-open the file, or attempt to)."""
        # Because it is frozen, you must use object.__setattr__ to restore the file handlers
        for key, value in state.items():
            object.__setattr__(self, key, value)
        mmap = np.memmap(self.filename, self.dtype, mode="r", offset=self.header_size, shape=(self.npulses,))
        object.__setattr__(self, "_mmap", mmap)


class LJHFile_2_2(LJHFile):
    """LJH files version 2.2 and later, which have subframecount and posix_usec fields."""

    @property
    def subframecount(self) -> NDArray:
        """Return a copy of the subframecount memory map.

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, copy chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of subframecount values for each pulse record.
        """
        subframecount = np.zeros(self.npulses, dtype=np.int64)
        mmap = self._mmap["subframecount"]
        MAXSEGMENT = 4096
        first = 0
        while first < self.npulses:
            last = min(first + MAXSEGMENT, self.npulses)
            subframecount[first:last] = mmap[first:last]
            first = last
        return subframecount

    @property
    def datatimes_raw(self) -> NDArray:
        """Return a copy of the raw timestamp (posix usec) memory map.

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, copy chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of timestamp values for each pulse record, in microseconds since the epoh (1970).
        """
        usec = np.zeros(self.npulses, dtype=np.int64)
        assert self.dtype.names is not None and "posix_usec" in self.dtype.names
        mmap = self._mmap["posix_usec"]

        MAXSEGMENT = 4096
        first = 0
        while first < self.npulses:
            last = min(first + MAXSEGMENT, self.npulses)
            usec[first:last] = mmap[first:last]
            first = last
        return usec

    @property
    def is_continuous(self) -> bool:
        """Is this LJH file made of a perfectly continuous data stream?

        We generally do take noise data in this mode, and it's useful to analyze the noise
        data by gluing many records together. This property says whether such gluing is valid.

        Returns
        -------
        bool
            Whether every record is strictly continuous with the ones before and after
        """
        if self.subframediv is None or self.npulses <= 1:
            return False
        expected_subframe_diff = self.nsamples * self.subframediv
        subframe = self._mmap["subframecount"]
        return bool(np.all(np.diff(subframe.astype(np.int64)) == expected_subframe_diff))


class LJHFile_2_1(LJHFile):
    """LJH files version 2.1, which have internal_us and internal_ms fields, but no subframecount."""

    @property
    def datatimes_raw(self) -> NDArray:
        """Return a copy of the raw timestamp (posix usec) memory map.

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, copy chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of timestamp values for each pulse record, in microseconds since the epoh (1970).
        """
        usec = np.zeros(self.npulses, dtype=np.int64)
        mmap = self._mmap["internal_ms"]
        scale = 1000
        offset = round(self.header["Timestamp offset (s)"] * 1e6)

        MAXSEGMENT = 4096
        first = 0
        while first < self.npulses:
            last = min(first + MAXSEGMENT, self.npulses)
            usec[first:last] = mmap[first:last]
            first = last
        usec = usec * scale + offset

        # Add the 4 µs units found in LJH version 2.1
        assert self.dtype.names is not None and "internal_us" in self.dtype.names
        first = 0
        mmap = self._mmap["internal_us"]
        while first < self.npulses:
            last = min(first + MAXSEGMENT, self.npulses)
            usec[first:last] += mmap[first:last].astype(np.int64) * 4
            first = last

        return usec

    def to_polars(
        self,
        first_pulse: int = 0,
        keep_posix_usec: bool = False,
        force_continuous: bool = False,
        keep_raw_pulses: bool = False,
    ) -> tuple[pl.DataFrame, ChannelMetadata]:
        """Generate two Polars dataframes from this LJH file: one for the binary data, one for the header."""
        df, meta = super().to_polars(first_pulse, keep_posix_usec, force_continuous=force_continuous, keep_raw_pulses=keep_raw_pulses)
        return df.select(pl.exclude("subframecount")), meta


class LJHFile_2_0(LJHFile):
    """LJH files version 2.0, which have internal_ms fields only, but no subframecount and no µs information."""

    @property
    def datatimes_raw(self) -> NDArray:
        """Return a copy of the raw timestamp (posix usec) memory map.

        In mass issue #337, we found that computing on the entire memory map at once was prohibitively
        expensive for large files. To prevent problems, copy chunks of no more than
        `MAXSEGMENT` records at once.

        Returns
        -------
        np.ndarray
            An array of timestamp values for each pulse record, in microseconds since the epoh (1970).
        """
        usec = np.zeros(self.npulses, dtype=np.int64)
        mmap = self._mmap["internal_ms"]
        scale = 1000
        offset = round(self.header["Timestamp offset (s)"] * 1e6)

        MAXSEGMENT = 4096
        first = 0
        while first < self.npulses:
            last = min(first + MAXSEGMENT, self.npulses)
            usec[first:last] = mmap[first:last]
            first = last
        usec = usec * scale + offset

        return usec

    def to_polars(
        self,
        first_pulse: int = 0,
        keep_posix_usec: bool = False,
        force_continuous: bool = False,
        keep_raw_pulses: bool = False,
    ) -> tuple[pl.DataFrame, ChannelMetadata]:
        """Generate two Polars dataframes from this LJH file: one for the binary data, one for the header."""
        df, meta = super().to_polars(first_pulse, keep_posix_usec, force_continuous=force_continuous, keep_raw_pulses=keep_raw_pulses)
        return df.select(pl.exclude("subframecount")), meta
