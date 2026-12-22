"""
Miscellaneous utility functions used in mass2 for plotting, pickling, statistics, and DataFrame manipulation.
"""

from __future__ import annotations

from numpy.typing import ArrayLike, NDArray
from typing import Any, TYPE_CHECKING
import numpy as np
import pylab as plt
import polars as pl
import os
import pathlib
import re
import subprocess
import sys
import marimo as mo
from abc import ABC, abstractmethod
from collections.abc import Iterable, Generator
from dataclasses import dataclass
from pathlib import Path


def plot_zoomable() -> None:
    "Make the current figure start out in zoomable mode"
    fig = plt.gcf()
    toolbar = fig.canvas.toolbar
    if toolbar is not None:
        toolbar.zoom()


def show(fig: plt.Figure | None = None) -> mo.Html:
    """Create a Marimo interactive view of the given Matplotlib figure (or the current figure if None)."""
    if fig is None:
        fig = plt.gcf()
    return mo.mpl.interactive(fig)


def smallest_positive_real(arr: ArrayLike) -> float:
    """Return the smallest positive real number in the given array-like object."""

    def is_positive_real(x: Any) -> bool:
        "Is `x` a positive real number?"
        return x > 0 and np.isreal(x)

    positive_real_numbers = np.array(list(filter(is_positive_real, np.asarray(arr))))
    return np.min(positive_real_numbers)


def good_series(df: pl.DataFrame, col: str, good_expr: pl.Expr, use_expr: bool | pl.Expr) -> pl.Series:
    """Return a Series from the given DataFrame column, filtered by the given good_expr and use_expr."""
    # This uses lazy before filtering. We hope this will allow polars to only access the data needed to filter
    # and the data needed to output what we want.
    good_df = df.lazy().filter(good_expr)
    if use_expr is not True:
        good_df = good_df.filter(use_expr)
    return good_df.select(pl.col(col)).collect().to_series()


def median_absolute_deviation(x: ArrayLike) -> float:
    """Return the median absolute deviation of the input, unnormalized."""
    x = np.asarray(x)
    return float(np.nanmedian(np.abs(x - np.nanmedian(x))))


def sigma_mad(x: ArrayLike) -> float:
    """Return the nomrlized median absolute deviation of the input, rescaled to give the standard deviation
    if distribution is Gaussian. This method is more robust to outliers than calculating the standard deviation directly."""
    return median_absolute_deviation(x) * 1.4826


def outlier_resistant_nsigma_above_mid(x: ArrayLike, nsigma: float = 5) -> float:
    """Return the value that is `nsigma` median absolute deviations (MADs) above the median of the input."""
    x = np.asarray(x)
    mid = float(np.nanmedian(x))
    return mid + nsigma * sigma_mad(x)


def outlier_resistant_nsigma_range_from_mid(x: ArrayLike, nsigma: float = 5) -> tuple[float, float]:
    """Return the values that are `nsigma` median absolute deviations (MADs) below and above the median of the input"""
    x = np.asarray(x)
    mid = float(np.nanmedian(x))
    smad = sigma_mad(x)
    return mid - nsigma * smad, mid + nsigma * smad


def midpoints_and_step_size(x: ArrayLike) -> tuple[NDArray, float]:
    """return midpoints, step_size for bin edges x"""
    x = np.asarray(x)
    d = np.diff(x)
    step_size = float(d[0])
    assert np.allclose(d, step_size, atol=1e-9), f"{d=}"
    return x[:-1] + 0.5 * step_size, step_size


def hist_of_series(series: pl.Series, bin_edges: ArrayLike) -> tuple[NDArray, NDArray]:
    """Return the bin centers and counts of a histogram of the given Series using the given bin edges."""
    bin_edges = np.asarray(bin_edges)
    bin_centers, _ = midpoints_and_step_size(bin_edges)
    counts, _ = np.histogram(series.drop_nulls().to_numpy(), bin_edges)
    return bin_centers, counts


def plot_hist_of_series(series: pl.Series, bin_edges: ArrayLike, axis: plt.Axes | None = None, **plotkwarg: Any) -> plt.Axes:
    """Plot a histogram of the given Series using the given bin edges on the given axis (or a new one if None)."""
    if axis is None:
        plt.figure()
        axis = plt.gca()
    bin_edges = np.asarray(bin_edges)
    bin_centers, step_size = midpoints_and_step_size(bin_edges)
    hist, _ = np.histogram(series.drop_nulls().to_numpy(), bin_edges)
    axis.plot(bin_centers, hist, label=series.name, **plotkwarg)
    axis.set_xlabel(series.name)
    axis.set_ylabel(f"counts per {step_size:.2f} unit bin")
    plot_zoomable()
    return axis


def plot_a_vs_b_series(a: pl.Series, b: pl.Series, axis: plt.Axes | None = None, **plotkwarg: Any) -> None:
    """Plot the two given Series as a scatterplot on the given axis (or a new one if None)."""
    if axis is None:
        plt.figure()
        axis = plt.gca()
    axis.plot(a, b, ".", label=b.name, **plotkwarg)
    axis.set_xlabel(a.name)
    axis.set_ylabel(b.name)


def str2channum(filename: str | Path) -> int | None:
    """Find the channel number in a filename, of form *_chan{channum}.*
    Parameters
    ----------
    filename : str
        Search the stem of this string for ending in *chan{digits}
    Returns
    -------
    int | None
        The channel number, or None if cannot be computed
    """
    stem = Path(filename).stem
    match = re.search(r".*chan(\d+)$", stem)
    if match:
        return int(match.group(1))
    return None


def chanfile_prefix(filename: str | Path, chantext: str = "chan") -> str | None:
    """Find the Dastard prefix for a file of the form {prefix}_{chantext}{digits}.{suffix}
    Parameters
    ----------
    filename : str | Path
        Filename to analyize
    Returns
    -------
    str | None
        The prefix, or None if cannot be computed
    """
    stem = Path(filename).stem
    matches = re.search(rf"^(.*)_{chantext}\d+$", stem)
    if not matches:
        return None
    return matches.group(1)


def launch_examples() -> None:
    """Launch marimo edit in the examples folder."""
    examples_folder = pathlib.Path(__file__).parent.parent.parent / "examples"
    # use relative path to avoid this bug: https://github.com/marimo-team/marimo/issues/1895
    examples_folder_relative = os.path.relpath(examples_folder, pathlib.Path.cwd())
    # Prepare the command
    command = ["marimo", "edit", examples_folder_relative] + sys.argv[1:]

    # Execute the command
    print(f"launching marimo edit in {examples_folder_relative}")
    process: subprocess.Popen[bytes] | None = None
    try:
        # Execute the command and directly forward stdout and stderr
        process = subprocess.Popen(command, stdout=sys.stdout, stderr=sys.stderr)
        process.communicate()

    except KeyboardInterrupt:
        # Handle cleanup on Ctrl-C
        if process is not None:
            try:
                process.terminate()
            except OSError:
                pass
            process.wait()
        sys.exit(1)

    # Check if the command was successful
    if process is not None and process.returncode != 0:
        sys.exit(process.returncode)


def root_mean_squared(x: ArrayLike, axis: int | tuple[int, ...] | None = None) -> NDArray[np.floating[Any]] | np.floating[Any]:
    """Return the root mean square of the input along the given axis or axes.
    Does _not_ subtract the mean first."""
    return np.sqrt(np.mean(np.asarray(x) ** 2, axis))


def merge_dicts_ordered_by_keys(dict1: dict[int, Any], dict2: dict[int, Any]) -> dict[int, Any]:
    """Merge two dictionaries and return a new dictionary with items ordered by key."""
    # Combine both dictionaries' items (key, value) into a list of tuples
    combined_items = list(dict1.items()) + list(dict2.items())

    # Sort the combined list of tuples by key
    combined_items.sort(key=lambda item: item[0])

    # Convert the sorted list of tuples back into a dictionary
    merged_dict: dict[int, Any] = {key: value for key, value in combined_items}

    return merged_dict


def concat_dfs_with_concat_state(df1: pl.DataFrame, df2: pl.DataFrame, concat_state_col: str = "concat_state") -> pl.DataFrame:
    """Concatenate two DataFrames vertically, adding a column `concat_state` (or named according to `concat_state_col`)
    to indicate which DataFrame each row came from."""
    if concat_state_col not in df1.columns:
        df1 = df1.with_columns(pl.lit(0).alias(concat_state_col))
    next_state = df1.select(pl.col(concat_state_col).max().fill_null(0) + 1).item()
    if concat_state_col in df2.columns:
        df2 = df2.with_columns(pl.col(concat_state_col) - pl.col(concat_state_col).min() + next_state)
    else:
        df2 = df2.with_columns(pl.lit(next_state).alias(concat_state_col))

    df_out = pl.concat([df1, df2], how="vertical")
    return df_out


def extract_column_names_from_polars_expr(expr: pl.Expr) -> list[str]:
    """Return all root column names referenced by a Polars expression."""
    # We reimplemented this because expr.meta.root_names() is not available in older versions of polars.
    # This function should be equivalent to that method, but we leave it here to minimize changes.
    return expr.meta.root_names()


def alwaysTrue() -> pl.Expr:
    """alwaysTrue: a factory function to generate a new copy of polars literal True for class construction

    Returns
    -------
    pl.Expr
        Literal True
    """
    return pl.lit(True)


class PulseDataFramer(ABC):
    """Classes that inherit from this can provide specified chunks of raw pulses, or specific pulses, as
    polars DataFrame objects."""

    if TYPE_CHECKING:

        @property
        def npulses(self) -> int: ...

    def recreate_for_worker(self) -> PulseDataFramer:
        """Return a live instance suitable for use in a spawned worker process."""
        # For subclasses that need to do something special to be usable in a worker process, override this method.
        # Specifically, file-backed PulseDataFramers that use memory-mapped files must re-open the file in the worker process.
        return self

    @abstractmethod
    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame: ...

    @abstractmethod
    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame: ...

    @abstractmethod
    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame: ...

    def iterate_raw_pulses(self, chunksize: int, extra_fields: Iterable[str] = []) -> Generator[pl.DataFrame]:
        """Yield successive chunks of `chunksize` raw pulses each, covering the whole source in order."""
        for i in range(0, self.npulses, chunksize):
            yield self.load_raw_chunk(i, i + chunksize, extra_fields=extra_fields)

    def select_rows(self, indices: ArrayLike) -> PulseDataFramer:
        """Return a new PulseDataFramer serving rows `indices[0], indices[1], ...` of this one, in that
        order (repeats allowed). Used to keep a Channel's `pulseframer` in sync with its dataframe after
        row-reordering operations such as `head`, `tail`, or `sample`."""
        return ReindexedPulseDataFramer(self, np.asarray(indices, dtype=np.int64))

    def check_rows(self, nrows: int) -> None:
        """Raise ValueError unless `nrows` equals the number of raw pulse records."""
        if nrows != self.npulses:
            raise ValueError(f"Dataframe has {nrows} rows but the raw pulse source has {self.npulses} records")


@dataclass(frozen=True)
class DataFramerPolars(PulseDataFramer):
    """Use this to yield pulse records from a polars Series. Helps to make it easy to run
    a RecipeStep when the raw pulse data is already stored in polars.
    """

    ds: pl.Series

    @property
    def npulses(self) -> int:
        return len(self.ds)

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return pl.DataFrame(self.ds[start:stop:step])

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return pl.DataFrame(self.ds[id])

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return pl.DataFrame([self.ds[id] for id in ids])


@dataclass(frozen=True)
class ReindexedPulseDataFramer(PulseDataFramer):
    """Wraps another PulseDataFramer, remapping virtual row `i` to `base` row `indices[i]`."""

    base: PulseDataFramer
    indices: NDArray

    @property
    def npulses(self) -> int:
        return len(self.indices)

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        stop = min(stop, self.npulses)
        return self.base.load_raw_pulses(self.indices[start:stop:step], extra_fields=extra_fields)

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return self.base.load_raw_pulse(int(self.indices[id]), extra_fields=extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        ids = np.asarray(list(ids), dtype=np.int64)
        return self.base.load_raw_pulses(self.indices[ids], extra_fields=extra_fields)


@dataclass(frozen=True)
class ConcatPulseDataFramer(PulseDataFramer):
    """Wraps a sequence of PulseDataFramers end-to-end, presenting them as one contiguous source, so that
    concatenated or combined Channels (e.g. via `concat_ch`, `combine_channels`) can still fetch raw
    pulses correctly from each of their constituent source files."""

    parts: tuple[PulseDataFramer, ...]

    def __post_init__(self) -> None:
        assert len(self.parts) > 0, "ConcatPulseDataFramer needs at least one part"

    @property
    def _part_lengths(self) -> NDArray:
        return np.array([p.npulses for p in self.parts], dtype=np.int64)

    @property
    def _offsets(self) -> NDArray:
        """Cumulative pulse count before each part; `_offsets[i]` is the first virtual row index of `parts[i]`."""
        return np.concatenate(([0], np.cumsum(self._part_lengths)))

    @property
    def npulses(self) -> int:
        return int(self._part_lengths.sum())

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        offsets = self._offsets
        part_i = int(np.searchsorted(offsets, id, side="right") - 1)
        local_id = int(id - offsets[part_i])
        return self.parts[part_i].load_raw_pulse(local_id, extra_fields=extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        ids_arr = np.asarray(list(ids), dtype=np.int64)
        if len(ids_arr) == 0:
            return self.parts[0].load_raw_pulses([], extra_fields=extra_fields)
        offsets = self._offsets
        part_idx = np.searchsorted(offsets, ids_arr, side="right") - 1
        dfs = []
        positions = []
        for p in np.unique(part_idx):
            mask = part_idx == p
            local_ids = ids_arr[mask] - offsets[p]
            dfs.append(self.parts[int(p)].load_raw_pulses(local_ids, extra_fields=extra_fields))
            positions.append(np.nonzero(mask)[0])
        combined = pl.concat(dfs, how="vertical")
        order = np.concatenate(positions)
        if np.array_equal(order, np.arange(len(order))):
            return combined
        return combined.with_columns(pl.Series("__concat_order__", order)).sort("__concat_order__").drop("__concat_order__")

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        stop = min(stop, self.npulses)
        if step == 1 and stop > start:
            offsets = self._offsets
            start_part = int(np.searchsorted(offsets, start, side="right") - 1)
            stop_part = int(np.searchsorted(offsets, stop - 1, side="right") - 1)
            if start_part == stop_part:
                local_start = int(start - offsets[start_part])
                local_stop = int(stop - offsets[start_part])
                return self.parts[start_part].load_raw_chunk(local_start, local_stop, extra_fields=extra_fields)
        return self.load_raw_pulses(range(start, stop, step), extra_fields=extra_fields)


@dataclass(frozen=True)
class PulseDataFromNumpy(PulseDataFramer):
    pulses: NDArray

    @property
    def npulses(self) -> int:
        return self.pulses.shape[0]

    def load_raw_chunk(self, start: int, stop: int, step: int = 1, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        stop = min(stop, self.npulses)
        return self.load_raw_pulses(range(start, stop, step), extra_fields)

    def load_raw_pulse(self, id: int, extra_fields: Iterable[str] = []) -> pl.DataFrame:
        return self.load_raw_pulses([id], extra_fields)

    def load_raw_pulses(self, ids: Iterable[int], extra_fields: Iterable[str] = []) -> pl.DataFrame:
        if list(extra_fields):
            raise ValueError(f"PulseDataFromNumpy has no extra_fields: {list(extra_fields)}")
        return pl.DataFrame({"pulse": self.pulses[list(ids)]})


def concat_pulseframers(framers: Iterable[PulseDataFramer | None]) -> PulseDataFramer | None:
    """Combine a sequence of per-source PulseDataFramers into one that serves their raw pulses end-to-end,
    in order. Returns None if any input is None, since raw pulses for that part would then be unavailable."""
    non_none: list[PulseDataFramer] = []
    for p in framers:
        if p is None:
            return None
        non_none.append(p)

    if len(non_none) == 1:
        return non_none[0]

    flattened: list[PulseDataFramer] = [q for p in non_none for q in (p.parts if isinstance(p, ConcatPulseDataFramer) else (p,))]
    return ConcatPulseDataFramer(tuple(flattened))
