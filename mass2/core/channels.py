"""
Data structures and methods for handling a group of microcalorimeter channels.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import dataclasses
from collections.abc import Callable, Iterable, Sequence, Iterator
from numpy.typing import ArrayLike
from typing import Any
import polars as pl
import pylab as plt
import matplotlib.colors as mplcolors
import numpy as np
import joblib
import traceback
import lmfit
import dill
import hashlib
import io
import os
import pathlib
import platform
import tomllib
import warnings
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from rich.progress import Progress, TaskID

import mass2
from .apache_files import ArrowFile
from .channel import Channel, BadChannel, ExtTriggerControl
from .channel_metadata import ChannelMetadata
from ..calibration.fluorescence_lines import SpectralLine
from ..calibration.line_models import GenericLineModel, LineModelResult
from .recipe import Recipe
from .misc import plot_zoomable, PulseDataFramer
from .noise_algorithms import NoiseModel, load_cached_noise_analysis
from .noise_channel import compute_and_cache_noise_analysis
from . import ljhutil


class VersionMismatchError(RuntimeError):
    """Raised when a saved analysis can't be unpickled and was saved with other package versions than those running now."""


def package_versions() -> dict[str, str]:
    """Return the versions of the packages that a pickled analysis depends on."""
    return {
        "mass2": mass2.__version__,
        "polars": pl.__version__,
        "dill": dill.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def _release(version: str) -> str:
    """Return `version` without its development and local parts, e.g. "2.1.4" for "2.1.4.dev3+g9553bedc"."""
    return version.partition("+")[0].partition(".dev")[0]


def _unpickle_analysis(pickled: bytes, saved_versions: dict[str, str], path: Path) -> Channels:
    """Unpickle a saved `Channels`; if that fails and the package versions differ, say so."""
    try:
        return dill.loads(pickled)
    except Exception as error:
        now = package_versions()
        differ = [name for name in now if _release(saved_versions[name]) != _release(now[name])]
        if not differ:
            raise
        saved = ", ".join(f"{name} {saved_versions[name]}" for name in differ)
        current = ", ".join(f"{name} {now[name]}" for name in differ)
        raise VersionMismatchError(
            f"Could not unpickle the analysis in {path}: it was saved with {saved}; this is {current}. "
            "Pickled objects, in particular polars expressions (such as `good_expr`), often load only with the versions "
            "that wrote them: install the saved versions to load it. The data frames are the parquet files in the zip "
            f"file, readable with `polars.read_parquet`. Original error: {type(error).__name__}: {error}"
        ) from error


@dataclass(frozen=True)  # noqa: PLR0904
class Channels:
    """A collection of microcalorimeter channels, with methods to operate in parallel on all channels."""

    channels: dict[int, Channel]
    description: str
    bad_channels: dict[int, BadChannel] = field(default_factory=dict)

    @property
    def ch0(self) -> Channel:
        """Return a representative Channel object for convenient exploration (the one with the lowest channel number)."""
        assert len(self.channels) > 0, "channels must be non-empty"
        return self.channels[min(self.channels)]

    @property
    def file_prefix(self) -> str:
        """A representative data source's file prefix, everything before the _chanXYZ.suffix"""
        return self.ch0.file_prefix

    def with_more_channels(self, more: Channels) -> Channels:
        """Return a Channels object with additional Channels in it.
        New channels with the same number will overrule existing ones.

        Parameters
        ----------
        more : Channels
            Another Channels object, to be added

        Returns
        -------
        Channels
            The replacement
        """
        channels = {k: v for k, v in self.channels.items() if k not in more.bad_channels}
        channels.update(more.channels)
        bad = {k: v for k, v in self.bad_channels.items() if k not in more.channels}
        bad.update(more.bad_channels)
        descr = self.description + more.description + "\nWarning! created by with_more_channels()"
        return dataclasses.replace(self, channels=channels, bad_channels=bad, description=descr)

    def dfg(self, exclude: str = "pulse") -> pl.DataFrame:
        """Return a DataFrame containing good pulses from each channel. Excludes the given columns (default "pulse")."""
        # return a dataframe containing good pulses from each channel,
        # exluding "pulse" by default
        # and including column "ch_num"
        # the more common call should be to wrap this in a convenient plotter
        dfs = []
        for ch_num, channel in self.channels.items():
            df = channel.df.filter(channel.good_expr).select(pl.exclude(exclude))
            # key_series = pl.Series("key", dtype=pl.Int64).extend_constant(key, len(df))
            assert ch_num == channel.meta.ch_num
            ch_series = pl.Series("ch_num", dtype=pl.Int64).extend_constant(channel.meta.ch_num, len(df))
            dfs.append(df.with_columns(ch_series))
        return pl.concat(dfs)

    def linefit(  # noqa: PLR0917
        self,
        line: float | str | SpectralLine | GenericLineModel,
        col: str,
        use_expr: pl.Expr = pl.lit(True),
        has_linear_background: bool = False,
        has_tails: bool = False,
        dlo: float = 50,
        dhi: float = 50,
        binsize: float = 0.5,
        params_update: lmfit.Parameters = lmfit.Parameters(),
    ) -> LineModelResult:
        """Perform a fit to one spectral line in the coadded histogram of the given column."""
        model = mass2.calibration.algorithms.get_model(line, has_linear_background=has_linear_background, has_tails=has_tails)
        pe = model.spect.peak_energy
        _bin_edges = np.arange(pe - dlo, pe + dhi, binsize)
        df_small = self.dfg().lazy().filter(use_expr).select(col).collect()
        bin_centers, counts = mass2.misc.hist_of_series(df_small[col], _bin_edges)
        params = model.guess(counts, bin_centers=bin_centers, dph_de=1)
        params["dph_de"].set(1.0, vary=False)
        params = params.update(params_update)
        result = model.fit(counts, params, bin_centers=bin_centers, minimum_bins_per_fwhm=3)
        result.set_label_hints(
            binsize=bin_centers[1] - bin_centers[0],
            ds_shortname=f"{len(self.channels)} channels, {self.description}",
            unit_str="eV",
            attr_str=col,
            states_hint=f"{use_expr=}",
            cut_hint="",
        )
        return result

    def plot_hist(self, col: str, bin_edges: ArrayLike, use_expr: pl.Expr = pl.lit(True), axis: plt.Axes | None = None) -> None:
        """Plot a histogram for the given column across all channels."""
        df_small = self.dfg().lazy().filter(use_expr).select(col).collect()
        ax = mass2.misc.plot_hist_of_series(df_small[col], bin_edges, axis)
        ax.set_title(f"{len(self.channels)} channels, {self.description}")

    def plot_hists(
        self,
        col: str,
        bin_edges: Sequence[float],
        group_by_col: bool,
        axis: plt.Axes | None = None,
        use_expr: pl.Expr | None = None,
        skip_none: bool = True,
    ) -> None:
        """
        Plots histograms for the given column, grouped by the specified column.

        Parameters:
        - col (str): The column name to plot.
        - bin_edges (array-like): The edges of the bins for the histogram.
        - group_by_col (str): The column name to group by. This is required.
        - axis (matplotlib.Axes, optional): The axis to plot on. If None, a new figure is created.
        """
        if axis is None:
            _, ax = plt.subplots()  # Create a new figure if no axis is provided
        else:
            ax = axis

        if use_expr is None:
            df_small = (self.dfg().lazy().select(col, group_by_col)).collect().sort(group_by_col, descending=False)
        else:
            df_small = (self.dfg().lazy().filter(use_expr).select(col, group_by_col)).collect().sort(group_by_col, descending=False)

        # Plot a histogram for each group
        for (group_name,), group_data in df_small.group_by(group_by_col, maintain_order=True):
            if group_name is None and skip_none:
                continue
            # Get the data for the column to plot
            values = group_data[col]
            # Plot the histogram for the current group
            if group_name == "EBIT":
                ax.hist(values, bins=bin_edges, alpha=0.9, color="k", label=str(group_name))
            else:
                ax.hist(values, bins=bin_edges, alpha=0.5, label=str(group_name))
            # bin_centers, counts = mass2.misc.hist_of_series(values, bin_edges)
            # plt.plot(bin_centers, counts, label=group_name)

        # Customize the plot
        ax.set_xlabel(str(col))
        ax.set_ylabel("Frequency")
        ax.set_title(f"Coadded Histogram of {col} grouped by {group_by_col}")

        # Add a legend to label the groups
        ax.legend(title=group_by_col)
        plot_zoomable()

    def _limited_chan_list(self, limit: int | None = 20, channels: list[int] | None = None) -> list[int]:
        """A helper to get a list of channel numbers, limited to the given number if needed, and including only
        channel numbers from `channels` if not None."""
        limited_chan = list(self.channels.keys())
        if channels is not None:
            limited_chan = list(set(limited_chan).intersection(set(channels)))
            limited_chan.sort()
        if limit and len(limited_chan) > limit:
            limited_chan = limited_chan[:limit]
        return limited_chan

    def plot_filters(
        self,
        limit: int | None = 20,
        channels: list[int] | None = None,
        colormap: mplcolors.Colormap = plt.cm.viridis,
        axis: plt.Axes | None = None,
    ) -> None:
        """Plot the optimal filters for the channels in this Channels object.

        Parameters
        ----------
        limit : int | None, optional
            Plot at most this many filters if not None, by default 20
        channels : list[int] | None, optional
            Plot only channels with numbers in this list if not None, by default None
        colormap : mplcolors.Colormap, optional
            The color scale to use, by default plt.cm.viridis
        axis : plt.Axes | None, optional
            A `plt.Axes` to plot on, or if None a new one, by default None
        """
        if axis is None:
            fig = plt.figure()
            axis = fig.subplots()

        plot_these_chan = self._limited_chan_list(limit, channels)
        n_expected = len(plot_these_chan)
        for i, ch_num in enumerate(plot_these_chan):
            ch = self.channels[ch_num]
            y = ch.last_filter
            if y is not None:
                x = np.arange(len(y)) - ch.meta.n_presamples + (ch.meta.n_samples - len(y)) // 2
                axis.plot(x, y, color=colormap(i / n_expected), label=f"Chan {ch_num}")
        axis.legend()
        axis.set_xlabel("Samples after trigger")
        axis.set_title("Optimal filters")
        plot_zoomable()

    def plot_avg_pulses(
        self,
        limit: int | None = 20,
        channels: list[int] | None = None,
        colormap: mplcolors.Colormap = plt.cm.viridis,
        axis: plt.Axes | None = None,
    ) -> None:
        """Plot the average pulses (the signal model) for the channels in this Channels object.

        Parameters
        ----------
        limit : int | None, optional
            Plot at most this many filters if not None, by default 20
        channels : list[int] | None, optional
            Plot only channels with numbers in this list if not None, by default None
        colormap : mplcolors.Colormap, optional
            The color scale to use, by default plt.cm.viridis
        axis : plt.Axes | None, optional
            A `plt.Axes` to plot on, or if None a new one, by default None
        """
        if axis is None:
            fig = plt.figure()
            axis = fig.subplots()

        plot_these_chan = self._limited_chan_list(limit, channels)
        frametime_ms = self.channels[plot_these_chan[0]].meta.frametime_s * 1e3

        def samples2ms(s: ArrayLike) -> ArrayLike:
            return np.asarray(s) * frametime_ms

        def ms2samples(ms: ArrayLike) -> ArrayLike:
            return np.asarray(ms) / frametime_ms

        upper_axis = axis.secondary_xaxis("top", functions=(samples2ms, ms2samples))
        upper_axis.set_xlabel("Time after trigger (ms)")

        n_expected = len(plot_these_chan)
        for i, ch_num in enumerate(plot_these_chan):
            ch = self.channels[ch_num]
            x = np.arange(ch.meta.n_samples) - ch.meta.n_presamples
            y = ch.last_avg_pulse
            if y is not None:
                axis.plot(x, y, color=colormap(i / n_expected), label=f"Chan {ch_num}")
        axis.legend()
        axis.set_xlabel("Samples after trigger")
        axis.set_title("Average pulses")
        plot_zoomable()

    def plot_noise_spectrum(
        self,
        limit: int | None = 20,
        channels: list[int] | None = None,
        colormap: mplcolors.Colormap = plt.cm.viridis,
        axis: plt.Axes | None = None,
    ) -> None:
        """Plot the noise power spectrum for the channels in this Channels object.

        Parameters
        ----------
        limit : int | None, optional
            Plot at most this many filters if not None, by default 20
        channels : list[int] | None, optional
            Plot only channels with numbers in this list if not None, by default None
        colormap : mplcolors.Colormap, optional
            The color scale to use, by default plt.cm.viridis
        axis : plt.Axes | None, optional
            A `plt.Axes` to plot on, or if None a new one, by default None
        """
        if axis is None:
            fig = plt.figure()
            axis = fig.subplots()

        plot_these_chan = self._limited_chan_list(limit, channels)
        n_expected = len(plot_these_chan)
        for i, ch_num in enumerate(plot_these_chan):
            ch = self.channels[ch_num]
            freqpsd = ch.last_noise_psd(model=False)
            if freqpsd is not None:
                freq, psd = freqpsd
                axis.plot(freq, psd, color=colormap(i / n_expected), label=f"Chan {ch_num}")
        axis.legend()
        axis.loglog()
        axis.set_xlabel("Frequency (Hz)")
        axis.set_title("Noise power spectral density")
        plot_zoomable()

    def plot_noise_autocorr(
        self,
        limit: int | None = 20,
        channels: list[int] | None = None,
        colormap: mplcolors.Colormap = plt.cm.viridis,
        axis: plt.Axes | None = None,
    ) -> None:
        """Plot the noise power autocorrelation for the channels in this Channels object.

        Parameters
        ----------
        limit : int | None, optional
            Plot at most this many filters if not None, by default 20
        channels : list[int] | None, optional
            Plot only channels with numbers in this list if not None, by default None
        colormap : mplcolors.Colormap, optional
            The color scale to use, by default plt.cm.viridis
        axis : plt.Axes | None, optional
            A `plt.Axes` to plot on, or if None a new one, by default None
        """
        if axis is None:
            fig = plt.figure()
            axis = fig.subplots()

        plot_these_chan = self._limited_chan_list(limit, channels)
        n_expected = len(plot_these_chan)
        for i, ch_num in enumerate(plot_these_chan):
            ch = self.channels[ch_num]
            ac = ch.last_noise_autocorrelation
            if ac is not None:
                color = colormap(i / n_expected)
                axis.plot(ac, color=color, label=f"Chan {ch_num}")
                axis.plot(0, ac[0], "o", color=color)
        axis.legend()
        axis.set_xlabel("Lags")
        axis.set_title("Noise autocorrelation")
        plot_zoomable()

    def map(
        self,
        f: Callable[[Channel], Channel],
        allow_throw: bool = False,
        *,
        use_multiprocessing: bool = False,
        max_workers: int | None = None,
        description: str = "Analyzing channels",
    ) -> Channels:
        """Map function `f` over all channels, returning a new Channels object."""
        return map_channels(
            self,
            f,
            allow_throw=allow_throw,
            use_multiprocessing=use_multiprocessing,
            max_workers=max_workers,
            description=description,
        )

    def set_bad(self, ch_num: int, msg: str, require_ch_num_exists: bool = True) -> Channels:
        """Return a copy of this Channels object with the given channel number marked as bad."""
        new_channels = {}
        new_bad_channels = {}
        if require_ch_num_exists:
            assert ch_num in self.channels.keys(), f"{ch_num} can't be set bad because it does not exist"
        for key, channel in self.channels.items():
            if key == ch_num:
                new_bad_channels[key] = channel.as_bad(None, msg, None)
            else:
                new_channels[key] = channel
        new_bad_channels = mass2.misc.merge_dicts_ordered_by_keys(self.bad_channels, new_bad_channels)
        return Channels(new_channels, self.description, bad_channels=new_bad_channels)

    def linefit_joblib(self, line: str, col: str, prefer: str = "threads", n_jobs: int = 4) -> LineModelResult:
        """No one but Galen understands this function."""

        def work(key: int) -> LineModelResult:
            """A unit of parallel work: fit line to one channel."""
            channel = self.channels[key]
            return channel.linefit(line, col)

        parallel = joblib.Parallel(n_jobs=n_jobs, prefer=prefer)  # its not clear if threads are better.... what blocks the gil?
        results = parallel(joblib.delayed(work)(key) for key in self.channels.keys())
        return results

    def __hash__(self) -> int:
        """Hash based on the object's id (identity)."""
        return hash(id(self))

    def __eq__(self, other: Any) -> bool:
        """Equality test based on object identity."""
        return id(self) == id(other)

    @classmethod
    def from_off_paths(cls, off_paths: Iterable[str | Path], description: str) -> Channels:
        """Create an instance from a sequence of OFF-file paths"""
        channels: dict[int, Channel] = {}
        for path in off_paths:
            ch = Channel.from_off(mass2.core.OffFile(str(path)))
            if ch.meta.ch_num in channels:
                raise ValueError(f"more than one OFF file has channel number {ch.meta.ch_num} (latest: {path})")
            channels[ch.meta.ch_num] = ch
        return cls(channels, description)

    @classmethod
    def from_ljh_paths(cls, ljh_paths: Iterable[str | Path], description: str) -> Channels:
        """Create an instance from a sequence of LJH-file paths."""
        channels: dict[int, Channel] = {}
        for path in ljh_paths:
            ch = Channel.from_ljh(path)
            if ch.meta.ch_num in channels:
                raise ValueError(f"more than one LJH file has channel number {ch.meta.ch_num} (latest: {path})")
            channels[ch.meta.ch_num] = ch
        return cls(channels, description)

    @classmethod
    def from_ljh_folder(
        cls,
        pulse_folder: str | Path,
        limit: int | None = None,
        exclude_ch_nums: list[int] | None = None,
        include_ch_nums: list[int] | None = None,
    ) -> Channels:
        """Create a `Channels` instance from a directory of pulse LJH files.
        (Noise is added later, optionally, using method `add_noise_analysis`)

        Discovers pulse LJH files in `pulse_folder` (optionally filtered by channel number or
        truncated to at most `limit`).

        Parameters
        ----------
        pulse_folder : str | Path
            Path to an existing directory containing pulse LJH files.
        limit : int | None, optional
            Maximum number of pulse/noise pairs to include, or `None` for no limit, by default None
        exclude_ch_nums : list[int] | None, optional
            Channel numbers to exclude when discovering files; defaults to an empty list when
            `None`, by default None
        include_ch_nums : list[int] | None, optional
            If provided, restrict discovery to these channel numbers, by default None

        Returns
        -------
        Channels
            Constructed `Channels` collection built from the matched file pairs.

        Raises
        ------
        AssertionError
            If `pulse_folder` does not exist as a directory.
        """
        assert os.path.isdir(pulse_folder), f"{pulse_folder=}"
        pulse_folder = str(pulse_folder)
        if exclude_ch_nums is None:
            exclude_ch_nums = []

        paths = ljhutil.find_ljh_files(pulse_folder, exclude_ch_nums=exclude_ch_nums, include_ch_nums=include_ch_nums)
        if limit is not None:
            paths = paths[:limit]
        description = f"from_ljh_folder {pulse_folder=}"
        print(f"{description}")
        print(f"   from_ljh_folder has {len(paths)} LJH paths")
        return cls.from_ljh_paths(paths, description)

    @classmethod
    def from_arrow_paths(
        cls,
        arrow_paths: Iterable[str | Path],
        description: str,
        ch_nums: Iterable[int] | None = None,
        config_path: str | Path | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
        max_pulses: int | None = None,
    ) -> Channels:
        """Create a ``Channels`` instance from a sequence of Arrow IPC file paths.

        Handles both single-channel Arrow files and mixed-channel Arrow stream files.
        When a file contains a ``chan_col`` column and ``ch_nums`` (or channel numbers
        from ``*_configuration.toml``) is specified, extracts each requested channel
        and concatenates across multiple files when the same channel appears in more
        than one file.

        Parameters
        ----------
        arrow_paths : Iterable[str | Path]
            Sequence of paths to Arrow IPC Feather or Stream files.
        description : str
            Description stored on the resulting ``Channels`` object.
        ch_nums : Iterable[int] | None, optional
            Specific channel numbers to extract from multi-channel files. If ``None``,
            attempts to discover channel numbers from ``*_configuration.toml`` or
            the file's ``chan_col`` column; if the file has no ``chan_col``, loads it
            as a single-channel file, by default ``None``.
        config_path : str | Path | None, optional
            Optional path to ``*_configuration.toml``, by default ``None``.
        chan_col : str, optional
            Name of the integer channel column in multi-channel files,
            by default ``"channel_number"``.
        pulse_col : str, optional
            Name of the pulse waveform column in the Arrow files,
            by default ``"pulse"``.
        max_pulses : int | None, optional
            Optional per-channel pulse cap passed to ``Channel.from_arrow``,
            by default ``None``.

        Returns
        -------
        Channels
            Constructed ``Channels`` mapping channel number to ``Channel``.
        """
        paths = [Path(p) for p in arrow_paths]
        requested_chans: list[int] | None = list(ch_nums) if ch_nums is not None else None
        channels: dict[int, Channel] = {}

        for path in paths:
            cfg = _load_arrow_config(path.parent, config_path=config_path)
            framer = ArrowFile.open(path, chan_num=None, chan_col=chan_col, pulse_col=pulse_col)
            schema_names = framer.lf.collect_schema().names()

            if chan_col in schema_names:
                file_chans = requested_chans
                if file_chans is None:
                    if cfg.get("Channels"):
                        file_chans = [int(c) for c in cfg["Channels"]]
                    else:
                        ch_series = framer.lf.select(pl.col(chan_col)).unique().collect()[chan_col]
                        file_chans = [int(v) for v in ch_series.to_list() if v is not None]

                for ch_num in file_chans:
                    ch = Channel.from_arrow(
                        path,
                        ch_num=ch_num,
                        config_path=config_path,
                        chan_col=chan_col,
                        pulse_col=pulse_col,
                        max_pulses=max_pulses,
                    )
                    if ch.npulses == 0:
                        continue
                    if ch_num in channels:
                        channels[ch_num] = channels[ch_num].concat_ch(ch)
                    else:
                        channels[ch_num] = ch
            else:
                ch = Channel.from_arrow(
                    path,
                    ch_num=None,
                    config_path=config_path,
                    chan_col=chan_col,
                    pulse_col=pulse_col,
                    max_pulses=max_pulses,
                )
                if requested_chans is not None and ch.meta.ch_num not in requested_chans:
                    continue
                if ch.meta.ch_num in channels:
                    raise ValueError(f"more than one Arrow file has channel number {ch.meta.ch_num} (latest: {path})")
                channels[ch.meta.ch_num] = ch

        return cls(channels, description)

    @classmethod
    def from_arrow_folder(
        cls,
        pulse_folder: str | Path,
        limit: int | None = None,
        exclude_ch_nums: list[int] | None = None,
        include_ch_nums: list[int] | None = None,
        config_path: str | Path | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
        max_pulses: int | None = None,
    ) -> Channels:
        """Create a ``Channels`` instance from a directory of Arrow IPC files.

        Discovers Arrow files in ``pulse_folder`` (matching single-channel ``*_chan*.arrow``
        files and/or rotating stream files ``*.arrows_timeorder``), filters channel numbers
        using ``include_ch_nums`` and ``exclude_ch_nums``, and optionally limits the number
        of channels returned.

        Parameters
        ----------
        pulse_folder : str | Path
            Path to an existing directory containing Arrow IPC files.
        limit : int | None, optional
            Maximum number of channels to include after filtering, or ``None`` for no limit,
            by default ``None``.
        exclude_ch_nums : list[int] | None, optional
            Channel numbers to exclude; defaults to empty when ``None``, by default ``None``.
        include_ch_nums : list[int] | None, optional
            If provided, include only these channel numbers, by default ``None``.
        config_path : str | Path | None, optional
            Optional path to ``*_configuration.toml``; defaults to
            ``<pulse_folder>/*_configuration.toml`` if present, by default ``None``.
        chan_col : str, optional
            Name of the integer channel column in mixed-channel files,
            by default ``"channel_number"``.
        pulse_col : str, optional
            Name of the pulse waveform column in the Arrow files,
            by default ``"pulse"``.
        max_pulses : int | None, optional
            Optional per-channel pulse cap passed to ``Channel.from_arrow``,
            by default ``None``.

        Returns
        -------
        Channels
            Constructed ``Channels`` collection built from matching Arrow files.

        Raises
        ------
        AssertionError
            If ``pulse_folder`` does not exist as a directory.
        """
        assert os.path.isdir(pulse_folder), f"{pulse_folder=}"
        folder = Path(pulse_folder)
        excluded = set(exclude_ch_nums or [])

        arrow_paths = sorted({
            *folder.glob("*_chan*.arrow"),
            *folder.glob("*.arrows_timeorder"),
        })

        target_chans: list[int] | None = None
        if include_ch_nums is not None:
            target_chans = [c for c in include_ch_nums if c not in excluded]
        elif excluded:
            cfg = _load_arrow_config(folder, config_path=config_path)
            if cfg.get("Channels"):
                target_chans = [int(c) for c in cfg["Channels"] if int(c) not in excluded]

        description = f"from_arrow_folder {pulse_folder=}"
        print(f"{description}")
        print(f"   from_arrow_folder found {len(arrow_paths)} Arrow paths")
        channels_obj = cls.from_arrow_paths(
            arrow_paths,
            description=description,
            ch_nums=target_chans,
            config_path=config_path,
            chan_col=chan_col,
            pulse_col=pulse_col,
            max_pulses=max_pulses,
        )

        if excluded or limit is not None:
            filtered: dict[int, Channel] = {}
            for ch_num, ch in sorted(channels_obj.channels.items()):
                if ch_num in excluded:
                    continue
                filtered[ch_num] = ch
                if limit is not None and len(filtered) >= limit:
                    break
            return cls(filtered, description)

        return channels_obj

    def get_an_ljh_path(self) -> Path:
        """Return the path to a representative one of the files used to create this Channels object."""
        if self.ch0.meta.data_source is None:
            raise ValueError("no on-disk file exists for this Channels object")
        return pathlib.Path(self.ch0.meta.data_source)

    def get_path_in_output_folder(self, filename: str | Path) -> Path:
        """Return a path in an output folder named like the run number, sibling to the LJH folder."""
        ljh_path = self.get_an_ljh_path()
        base_name, _ = ljh_path.name.split("_chan")
        _date, run_num = base_name.split("_run")  # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = ljh_path.parent.parent / f"{run_num}mass2_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / filename

    def add_noise_analysis(
        self,
        noise_folder: str | Path | None = None,
        cache_path: str | Path | None = None,
        pulse_length: int | None = None,
        project_offset: bool = True,
        model_type: str = "ar",
        max_order: int = 256,
        noise_raw_prefix: str = "",
        noise_raw_suffix: str | None = None,
    ) -> Channels:
        """Return a copy of `self` with a `NoiseModel` attached to each channel.

        Looks up cached `NoiseModel` models in `noise_analysis.parquet` first using
        lightweight column reads and Polars metadata filtering so cached channels need no
        raw noise file on disk. Any cache misses are collected first, fitted from
        `noise_folder`, and appended to the Parquet cache in a single batch write.

        Parameters
        ----------
        noise_folder : str | Path | None, optional
            Directory containing channel-paired noise LJH files used to fit cache misses.
            Not required if all channels already hit the cache, by default None
        cache_path : str | Path | None, optional
            Path to `noise_analysis.parquet`; defaults to `<noise_folder>/noise_analysis.parquet`
            when `noise_folder` is given, by default None
        pulse_length : int | None, optional
            Target pulse length `p` for models; defaults to each channel's `n_samples` when
            `None`, by default None
        project_offset : bool, optional
            Whether `NoiseModel` projects out constant DC offsets, by default True
        model_type : str, optional
            What model type to use. Can be {"ar", "toeplitz"}, by default "ar"
        max_order : int, optional
            Maximum Burg AR model order when fitting uncached channels, by default 256
        noise_raw_prefix: str, optional
            Prefix to seach for noise files (only necessary if seeking less than all files in
            a folder)
        noise_raw_suffix: str, | None
            File suffix to search for, typically "ljh" or "arrow", sometimes "noi" for older data.
            If None, assume the same as that of a representative pulse file.

        Returns
        -------
        Channels
            New `Channels` instance with updated `NoiseModel` on each channel.
        """
        if pulse_length is None:
            pulse_length = self.ch0.n_samples
        if noise_raw_suffix is None:
            assert self.ch0.meta.data_source is not None
            noise_raw_suffix = Path(self.ch0.meta.data_source).suffix.lstrip(".")
        resolved_cache = (
            Path(cache_path)
            if cache_path is not None
            else (Path(noise_folder) / "noise_analysis.parquet" if noise_folder is not None else None)
        )

        # Lightweight scan + Polars metadata expansion to find matching cached row indices
        models_by_ch: dict[int, NoiseModel | None] = {}
        if resolved_cache is not None and resolved_cache.exists():
            models_by_ch = load_cached_noise_analysis(
                resolved_cache, self.channels.keys(), pulse_length, project_offset=project_offset, model_type=model_type
            )

        # Identify all cache misses before fitting any
        missing_ch_nums = [ch_num for ch_num in self.channels if ch_num not in models_by_ch]

        # Fit all misses and append once to Parquet
        if missing_ch_nums:
            assert noise_folder is not None
            assert pulse_length is not None
            new_models = compute_and_cache_noise_analysis(
                resolved_cache,
                noise_folder,
                missing_ch_nums,
                pulse_length=pulse_length,
                model_type=model_type,
                max_order=max_order,
                noise_raw_prefix=noise_raw_prefix,
                noise_raw_suffix=noise_raw_suffix,
            )
            models_by_ch.update(new_models)

        # Return a new Channels instance with each Channel's noise model updated
        new_channels = {
            ch_num: dataclasses.replace(ch, noise=models_by_ch[ch_num])  # or ch.with_noise_model(...)
            for ch_num, ch in self.channels.items()
        }
        return dataclasses.replace(self, channels=new_channels)

    def get_experiment_state_df(self, experiment_state_path: str | Path | None = None) -> pl.DataFrame:
        """Return a DataFrame containing experiment state information.

        Parameters
        ----------
        experiment_state_path : str | Path | None, optional
            load experiment state info from the given path or (if None) infer the path from an LJH file, by default None

        Returns
        -------
        pl.DataFrame
            A Data Frame with a table of experiment state labels and the corresponding start time (in Polars timestamp format).
        """
        if experiment_state_path is None:
            ljh_path = self.get_an_ljh_path()
            experiment_state_path = ljhutil.experiment_state_path_from_ljh_path(ljh_path)
        df = pl.read_csv(experiment_state_path, new_columns=["unixnano", "state_label"])
        df_es = df.select(pl.from_epoch("unixnano", time_unit="ns").dt.cast_time_unit("us").alias("timestamp"))

        # Strip leading/trailing whitespace from state labels. Convert string -> categorical
        df_labels = df.select(pl.col("state_label").str.strip_chars()).cast(pl.Categorical)
        df_es = df_es.with_columns(df_labels)
        return df_es

    def with_experiment_state_df(self, df_es: pl.DataFrame) -> Channels:
        """Return a copy of this Channels object with experiment state information added to each Channel.

        Parameters
        ----------
        df_es : pl.DataFrame
            experiment state info

        Returns
        -------
        Channels
            An enhanced copy of self, with experiment state information added to each channel.
        """
        # TODO: the following is less performant than making a use_expr for each state,
        # and using .set_sorted on the timestamp column.
        ch2s = {}
        for ch_num, ch in self.channels.items():
            ch2s[ch_num] = ch.with_experiment_state_df(df_es)
        return dataclasses.replace(self, channels=ch2s)

    def with_experiment_state_by_path(self, experiment_state_path: str | Path | None = None) -> Channels:
        """Return a copy of this Channels object with experiment state information added to each Channel.

        Parameters
        ----------
        experiment_state_path : str | Path | None, optional
            load experiment state info from the given path or (if None) infer the path from an LJH file, by default None

        Returns
        -------
        Channels
            An enhanced copy of self, with experiment state information added to each channel.
        """
        df_es = self.get_experiment_state_df(experiment_state_path)
        return self.with_experiment_state_df(df_es)

    def with_external_trigger_by_path(
        self,
        path: str | Path | None,
        output_control: ExtTriggerControl = ExtTriggerControl(),
    ) -> Channels:
        """Return a copy of this Channels object with external trigger information added, loaded
        from the given path or EVENTUALLY (if None) inferring it from an LJH file (not yet implemented).

        Parameters
        ----------
        path : str | Path | None, optional
            load external trigger info from the given path or (if None) infer the path from an LJH file, by default None
        output_control: ExtTriggerControl
            Control which columns are added to the channels' dataframes:
            ms_nearest_trig : bool, optional
                whether to generate a column by this name, giving milliseconds since the last trigger (as + value) or
                ms until the next one (as - value), whichever is nearer, by default True.
            ms_last_trig : bool, optional
                whether to generate a column by this name, giving ms since the last trigger, by default False
            ms_next_trig : bool, optional
                whether to generate a column by this name, giving ms until the next trigger, by default False
            sf_last_trig : bool, optional
                whether to generate a column by this name, giving subframes since the last trigger, by default False
            sf_next_trig : bool, optional
                whether to generate a column by this name, giving subframes until the next trigger, by default False

        Returns
        -------
        Channels
            An enhanced copy of self, with experiment state information added to each channel.
        """
        if path is None:
            raise NotImplementedError("cannot infer external trigger path yet")
        with open(path, "rb") as _f:
            _header_line = _f.readline()  # read the one header line before opening the binary data
            external_trigger_subframe_count = np.fromfile(_f, "int64")
        df_ext = pl.DataFrame({
            "subframecount": external_trigger_subframe_count,
        })
        return self.with_external_trigger_df(df_ext, output_control)

    def with_external_trigger_df(self, df_ext: pl.DataFrame, output_control: ExtTriggerControl) -> Channels:
        """Return a copy of this Channels object with external trigger information added to each Channel,
        found from the given DataFrame. `output_columns` controls what columns to store."""

        def with_etrig_df(channel: Channel) -> Channel:
            """Return a copy of one Channel object with external trigger information added to it"""
            return channel.with_external_trigger_df(df_ext, output_control)

        return self.map(with_etrig_df)

    def with_steps_dict(self, steps_dict: dict[int, Recipe]) -> Channels:
        """Return a copy of this Channels object with the given Recipe objects added to each Channel."""

        def load_recipes(channel: Channel) -> Channel:
            """Return a copy of one Channel object with Recipe steps added to it"""
            try:
                steps = steps_dict[channel.meta.ch_num]
            except KeyError:
                raise Exception("steps dict did not contain steps for this ch_num")
            return channel.with_steps(steps)

        return self.map(load_recipes)

    def save_recipes(
        self, filename: str | Path, required_fields: str | Iterable[str] | None = None, drop_debug: bool = True
    ) -> dict[int, Recipe]:
        """Pickle a dictionary (one entry per channel) of Recipe objects.

        If you want to save a "recipe", a minimal series of steps required to reproduce the required field(s),
        then set `required_fields` to be a list/tuple/set of DataFrame column names (or a single column name)
        whose production from raw data should be possible.

        Parameters
        ----------
        filename : str | Path
            Filename to store recipe in, typically of the form "*.pkl"
        required_fields : str | Iterable[str] | None
            The field (str) or fields (Iterable[str]) that the recipe should be able to generate from a raw LJH file.
            Drop all steps that do not lead (directly or indireactly) to producing this field or these fields.
            If None, then preserve all steps (default None).
        drop_debug: bool
            Whether to remove debugging-related data from each `RecipeStep`, if the subclass supports this (via the
            `RecipeStep.drop_debug() method).

        Returns
        -------
        dict
            Dictionary with keys=channel numbers, values=the (possibly trimmed and debug-dropped) Recipe objects.
        """
        steps = {}
        for channum, ch in self.channels.items():
            steps[channum] = ch.steps.trim_dead_ends(required_fields=required_fields, drop_debug=drop_debug)
        mass2.safe_dill.dump_signed(steps, filename=filename)
        return steps

    def load_recipes(self, filename: str | Path, allow_untrusted: bool = False) -> Channels:
        """Return a copy of this Channels object with analysis recipes loaded from the indicated file
        and applied to each Channel.

        Parameters
        ----------
        filename : str | Path
            The pickle file containing a dictionary of `RecipeSteps` objects.
        allow_untrusted : bool, optional
            Whether to use a pickle file that can't be validated, by default False.
            Allowing recipe files without this integrity check will make you vulnerable to malicious recipe files that
            execute arbitrary python code, if deliberately packed into a dictionary of `RecipeSteps` objects.
            If True, allow a pickle file that lacks the crytographic hash header produced by `mass2.safe_dill.dump_signed()`
            or a pickle file whose hash doesn't match any key known by the user.

        Returns
        -------
        Channels
            `self`, with each `Channel` updated by running the stored recipes.
        """
        steps = mass2.safe_dill.load_signed(filename, allow_untrusted=allow_untrusted)
        return self.with_steps_dict(steps)

    def parent_folder_path(self) -> pathlib.Path:
        """Return the parent folder of the files used to create this Channels object. Specifically, the
        `self.ch0` channel's directory is used (normally the answer would be the same for all channels)."""
        if self.ch0.meta.data_source is None:
            raise ValueError("no on-disk file exists for this Channels object")

        parent_folder_path = pathlib.Path(self.ch0.meta.data_source).parent
        print(f"{parent_folder_path=}")
        return parent_folder_path

    def concat_data(self, other_data: Channels) -> Channels:
        """Return a new Channels object with data from this and the other Channels object concatenated together.
        Only channels that exist in both objects are included in the result."""
        # sorting here to show intention, but I think set is sorted by insertion order as
        # an implementation detail so this may not do anything
        ch_nums = sorted(list(set(self.channels.keys()).intersection(other_data.channels.keys())))
        new_channels = {}
        for ch_num in ch_nums:
            ch = self.channels[ch_num]
            other_ch = other_data.channels[ch_num]
            assert other_ch.frametime_s == ch.frametime_s
            assert other_ch.n_presamples == ch.n_presamples
            assert other_ch.n_samples == ch.n_samples
            combined_df = mass2.core.misc.concat_dfs_with_concat_state(ch.df, other_ch.df)
            combined_pulseframer = mass2.core.misc.concat_pulseframers([ch.pulseframer, other_ch.pulseframer])
            sources = ch.meta.leaf_data_sources() + other_ch.meta.leaf_data_sources()
            meta = dataclasses.replace(ch.meta, data_source=None, pulse_data_sources=sources)
            new_ch = dataclasses.replace(ch, meta=meta, df=combined_df, npulses=len(combined_df), pulseframer=combined_pulseframer)
            new_channels[ch_num] = new_ch
        bad = mass2.misc.merge_dicts_ordered_by_keys(self.bad_channels, other_data.bad_channels)
        return mass2.Channels(new_channels, self.description + other_data.description, bad_channels=bad)

    @classmethod
    def from_oneChannel(cls, ch: Channel) -> Channels:
        "Create a Channels object from a single Channel object"
        return Channels({ch.ch_num: ch}, ch.meta.description)

    @classmethod
    def combine_channels(cls, sourcename: str, constituents: dict[str, Channels]) -> Channels:
        """Combine 2 or more compatible `mass2.Channels` objects into one. See `mass2.Channel.combine_channels()`
        for more info about what "compatible" might mean. Certainly all `Channel` objects should have equal
        `n_samples`, `n_presamples`, and `frametime_s`.

        Parameters
        ----------
        sourcename : str
            Each `Channel` object will get a new column in its dataframe with this name.
        constituents : dict[str, mass2.Channels]
            The keys in this dictionary will become values in the `sourcename` data frame.

        Returns
        -------
        Channels
            An object combining the named values in the `constitutents` input.
        """
        base = next(iter(constituents.values()))
        chdict: dict[int, mass2.Channel] = {}
        for chnum in base.channels.keys():
            if not all(chnum in v.channels for v in constituents.values()):
                continue
            d = {k: v.channels[chnum] for (k, v) in constituents.items()}
            chdict[chnum] = mass2.Channel.combine_channels(sourcename=sourcename, constituents=d)
        bad: dict[int, BadChannel] = {}
        for v in constituents.values():
            bad = mass2.misc.merge_dicts_ordered_by_keys(bad, v.bad_channels)
        return Channels(chdict, base.description, bad_channels=bad)

    @classmethod
    def from_df(
        cls,
        df_in: pl.DataFrame,
        frametime_s: float,
        n_presamples: int,
        n_samples: int,
        description: str = "from Channels.channels_from_df",
    ) -> Channels:
        """Create a Channels object from a single DataFrame that holds data from multiple channels."""
        # requres a column named "ch_num" containing the channel number
        keys_df: dict[tuple, pl.DataFrame] = df_in.partition_by(by=["ch_num"], as_dict=True)
        dfs: dict[int, pl.DataFrame] = {keys[0]: df for (keys, df) in keys_df.items()}
        channels: dict[int, Channel] = {}
        for ch_num, df in dfs.items():
            channels[ch_num] = Channel(
                df,
                meta=ChannelMetadata(
                    description="from a pl.DataFrame",
                    data_source=None,
                    ch_num=ch_num,
                    frametime_s=frametime_s,
                    n_presamples=n_presamples,
                    n_samples=n_samples,
                ),
                npulses=len(df),
            )
        return Channels(channels, description)

    def save_analysis(
        self, zip_path: Path | str, overwrite: bool = False, trim_debug: bool = False, trim_timestamp_and_subframecount: bool = False
    ) -> None:
        """Save an analysis-in-progress completely to a zip file, only tested for ljh backed channels so far

        Parameters
        ----------
        zip_path : Path | str
            File to save work in. If it doesn't exist, its parent should. If it is a directory, the filename defaults to
            "analysis_savefile.zip". If its suffix is not ".zip", the suffix will be changed to ".zip".
        overwrite : bool, optional
            If `zip_path` exists, whether to overwrite it, by default False
        trim_debug : bool, optional
            Whether to make save file smaller (potentially) at the cost of breaking some debugging plots, by default False
        trim_timestamp_and_subframecount: bool, optional
            Whether to make the save file smaller at the cost of reduced information avaialble when the ljh files are
            not available, eg when loading on another computer.
        """
        DEFAULT_ZIPNAME = "analysis_savefile.zip"
        zip_path = pathlib.Path(zip_path)
        if zip_path.is_dir():
            zip_path /= DEFAULT_ZIPNAME
        if zip_path.suffix.lower() != ".zip":
            zip_path = zip_path.with_name(zip_path.name + ".zip")

        if os.path.exists(zip_path) and not overwrite:
            raise ValueError(f"File exists; use `save_analysis(...overwrite=True)` to overwrite the existing {zip_path=}")

        def raw_location(framer: mass2.core.misc.PulseDataFramer, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
            """Return the leaf source index and the row within that source for each of `rows`, and the number of leaves."""
            if isinstance(framer, mass2.core.misc.ReindexedPulseDataFramer):
                return raw_location(framer.base, framer.indices[rows])
            if isinstance(framer, mass2.core.misc.ConcatPulseDataFramer):
                offsets = framer._offsets
                part = np.searchsorted(offsets, rows, side="right") - 1
                source = np.zeros_like(rows)
                raw = np.zeros_like(rows)
                nleaves = 0
                for i, p in enumerate(framer.parts):
                    mask = part == i
                    s, r, n = raw_location(p, rows[mask] - offsets[i])
                    source[mask] = s + nleaves
                    raw[mask] = r
                    nleaves += n
                return source, raw, nleaves
            return np.zeros_like(rows), rows, 1

        def store_dataframe_to_parquet_and_return_pickleable_channel(ch: Channel, zf: ZipFile, parquet_path: str) -> Channel:
            """Store the `ch.df` to a parquet file of the given name in the ZipFile (open for writing).
            Prepare `ch` for pickling by removing its dataframe and dataframe history, and stripping debug info from `steps`

            Parameters
            ----------
            ch : Channel
                The channel to modify by storing dataframe to parquet and removing it.
            zf : ZipFile
                A ZipFile object currently open for writing.
            parquet_file : str
                The name to use for storing the parquet file within `zf`

            Returns
            -------
            Channel
                A copy of `ch` amenable to pickling with the dataframe and dataframe history removed and with trimmed steps.
            """
            # Don't store the memmapped LJH pulse info (if present) in the Parquet file
            if trim_timestamp_and_subframecount:
                df = ch.df.drop("pulse", "timestamp", "subframecount", strict=False)
            else:
                df = ch.df.drop("pulse", strict=False)
            if ch.pulseframer is not None and ch.pulseframer.npulses != len(df):
                warnings.warn(f"channel {ch.meta.ch_num}: rows and raw records differ; no raw-data mapping saved", stacklevel=2)
                df = df.drop("_raw_source", "_raw_row", strict=False)
            elif ch.pulseframer is not None and "_raw_row" not in df.columns:
                source, raw, _ = raw_location(ch.pulseframer, np.arange(len(df)))
                df = df.with_columns(_raw_source=source, _raw_row=raw)
            buffer = io.BytesIO()
            df.write_parquet(buffer)
            zf.writestr(parquet_path, buffer.getvalue())
            sha256[parquet_path] = hashlib.sha256(buffer.getvalue()).hexdigest()
            if trim_debug:
                steps = ch.steps.trim_debug_info()
            else:
                steps = ch.steps
            return dataclasses.replace(ch, df=pl.DataFrame(), df_history=[], noise=None, steps=steps, pulseframer=None)

        sha256: dict[str, str] = {}
        partial_path = zip_path.with_name(zip_path.name + ".partial")
        with ZipFile(str(partial_path), "w") as zf:
            channels = {}
            bad_channels = {}
            for ch_num, ch in self.channels.items():
                parquet_path = f"data_chan{ch_num:04d}.parquet"
                channels[ch_num] = store_dataframe_to_parquet_and_return_pickleable_channel(ch, zf, parquet_path)
                assert channels[ch_num].pulseframer is None
            for ch_num, badch in self.bad_channels.items():
                parquet_path = f"data_bad_chan{ch_num:04d}.parquet"
                ch = store_dataframe_to_parquet_and_return_pickleable_channel(badch.ch, zf, parquet_path)
                assert ch.pulseframer is None
                bad_channels[ch_num] = dataclasses.replace(badch, ch=ch)
            data = dataclasses.replace(self, channels=channels, bad_channels=bad_channels)
            pickle_file = "data_all.pkl"
            zf.writestr(pickle_file, mass2.safe_dill.dumps_signed((package_versions(), sha256, dill.dumps(data))))
        os.replace(partial_path, zip_path)

    @staticmethod
    def load_analysis(path: Path | str, allow_untrusted: bool = False) -> Channels:
        """Load an analysis-in-progress from a zipfile

        Parameters
        ----------
        path : Path | str
            Zipfile that work was saved in.
        allow_untrusted : bool, optional
            Whether to load an archive whose `data_all.pkl` is unsigned or signed by an unknown key, by default False.
            As for `load_recipes`, this makes you vulnerable to malicious files that execute arbitrary python code.
        """
        path = pathlib.Path(path)
        assert path.exists() and path.is_file()

        def _restore_dataframe(ch: Channel, df: pl.DataFrame) -> Channel:
            """Take a channel and replace its dataframe with the given one, loaded from a parquet file

            Parameters
            ----------
            ch : Channel
                A channel, loaded from a pickle file, with an empty dataframe
            df : DataFrame
                A replacement dataframe for the existing one (typically, the existing one is empty)

            Returns
            -------
            Channel
                The Channel `ch` but with `ch.df` updated, including any raw data backed by an LJH file
            """

            def _reload_leaf_chan(data_source: str | None) -> Channel | None:
                """Reopen a single leaf raw-data path, if it's a file type mass2 knows how to reload."""
                if data_source is not None and data_source.endswith((".ljh", ".noi")) and os.path.exists(data_source):
                    return Channel.from_ljh(data_source)
                return None

            pulseframer = None
            raw_source = df["_raw_source"].to_numpy() if "_raw_source" in df else None
            raw_row = df["_raw_row"].to_numpy() if "_raw_row" in df else None
            df_with_raw_location = df
            df = df.drop("_raw_source", "_raw_row", strict=False)
            sources = ch.meta.pulse_data_sources
            if sources is not None:
                restored_parts = [_reload_leaf_chan(src) for src in sources]
                found_parts = [part for part in restored_parts if part is not None]
                if restored_parts and len(found_parts) == len(restored_parts):
                    raw_df = pl.concat([part.df for part in found_parts], how="vertical")
                    pulseframer = mass2.core.misc.concat_pulseframers([part.pulseframer for part in found_parts])
                    if raw_source is not None and raw_row is not None:
                        offsets = np.cumsum([0] + [len(part.df) for part in found_parts])
                        rows = offsets[raw_source] + raw_row
                        raw_df = raw_df[rows]
                        pulseframer = pulseframer.select_rows(rows) if pulseframer is not None else None
                    df = df.with_columns(raw_df.select(pl.exclude(df.columns)))
            else:
                ljh_backed_chan = _reload_leaf_chan(ch.meta.data_source)
                if ljh_backed_chan is not None:
                    raw_df = ljh_backed_chan.df
                    pulseframer = ljh_backed_chan.pulseframer
                    if raw_row is not None:
                        raw_df = raw_df[raw_row]
                        pulseframer = pulseframer.select_rows(raw_row) if pulseframer is not None else None
                    df = df.with_columns(raw_df.select(pl.exclude(df.columns)))
            reloadable = any(src is not None and src.endswith((".ljh", ".noi")) for src in ch.meta.leaf_data_sources())
            if pulseframer is None and reloadable:
                df = df_with_raw_location
            df_history = [df] * len(ch.steps)
            if ch.meta.noise_data_source is not None and os.path.exists(ch.meta.noise_data_source):
                noise = mass2.NoiseChannel.from_ljh(ch.meta.noise_data_source)
                noise_model = noise.model_noise(pulse_length=ch.n_samples)
                ch = dataclasses.replace(ch, noise=noise_model)
            return dataclasses.replace(ch, df=df, df_history=df_history, pulseframer=pulseframer)

        with ZipFile(path, "r") as zf:
            pickle_file = "data_all.pkl"
            loaded = mass2.safe_dill.loads_signed(zf.read(pickle_file), allow_untrusted=allow_untrusted)
            if isinstance(loaded, Channels):
                data, sha256 = loaded, None
            else:
                saved_versions, sha256, pickled = loaded
                data = _unpickle_analysis(pickled, saved_versions, path)

            def read_parquet(parquet_file: str) -> pl.DataFrame:
                """Read one parquet member, after checking it against its SHA-256 hash in the signed pickle."""
                parquet_bytes = zf.read(parquet_file)
                if sha256 is not None and hashlib.sha256(parquet_bytes).hexdigest() != sha256[parquet_file]:
                    raise mass2.safe_dill.UntrustedPayloadError(f"{parquet_file} in {path} was changed after it was saved.")
                return pl.read_parquet(parquet_bytes)

            restored_channels = {}
            for ch_num, ch in data.channels.items():
                parquet_file = f"data_chan{ch_num:04d}.parquet"
                df = read_parquet(parquet_file)
                restored_channels[ch_num] = _restore_dataframe(ch, df)

            restored_bad_channels = {}
            for ch_num, badch in data.bad_channels.items():
                parquet_file = f"data_bad_chan{ch_num:04d}.parquet"
                df = read_parquet(parquet_file)
                ch = _restore_dataframe(badch.ch, df)
                restored_bad_channels[ch_num] = dataclasses.replace(badch, ch=ch)

            return dataclasses.replace(data, channels=restored_channels, bad_channels=restored_bad_channels)


def _record_failure(
    failed: dict[int, BadChannel],
    f: Callable[[Channel], Channel],
    key: int,
    channel: Channel,
    ex: Exception,
) -> None:
    """Log a failed channel step and record a `BadChannel` entry.

    Parameters
    ----------
    failed : dict[int, BadChannel]
        Mapping of failed channel keys to `BadChannel` instances, updated in place.
    f : Callable[[Channel], Channel]
        Channel-mapping function that raised `ex`.
    key : int
        Channel identifier within the `Channels` collection.
    channel : Channel
        Original `Channel` object being processed when `ex` occurred.
    ex : Exception
        Exception raised while evaluating `f(channel)` or retrieving its result.
    """
    error_type: type = type(ex)
    error_message: str = str(ex)
    backtrace: str = traceback.format_exc()
    print(f"{key=} {channel=} failed the step {f}")
    print(f"{error_type=}")
    print(f"{error_message=}")
    failed[key] = channel.as_bad(error_type, error_message, backtrace)


def _run_in_worker(
    channel: Channel,
    f: Callable[[Channel], Channel],
    recreate_framer: Callable[[], PulseDataFramer] | None,
) -> Channel:
    """Restore `pulseframer` in a worker process if needed and apply `f` to `channel`.

    Parameters
    ----------
    channel : Channel
        Unpickled `Channel` instance in the worker process.
    f : Callable[[Channel], Channel]
        Function to apply to `channel`.
    recreate_framer : Callable[[], PulseDataFramer] | None
        Optional zero-argument callable (such as `PulseDataFramer.recreate_for_worker`)
        used to recreate a live pulse framer in the worker when `channel.pulseframer` is `None`.

    Returns
    -------
    Channel
        The transformed `Channel` returned by `f`.
    """
    if channel.pulseframer is None and recreate_framer is not None:
        framer = recreate_framer()
        channel = dataclasses.replace(channel, pulseframer=framer)
    return f(channel)


def _iter_channel_results(
    items: list[tuple[int, Channel]],
    f: Callable[[Channel], Channel],
    *,
    use_multiprocessing: bool,
    max_workers: int | None,
) -> Iterator[tuple[int, Channel, Callable[[], Channel]]]:
    """Yield `(key, channel, get_result)` tuples in sequential or completion order.

    Parameters
    ----------
    items : list[tuple[int, Channel]]
        Sequence of `(channel_key, channel)` pairs to process.
    f : Callable[[Channel], Channel]
        Function applied to each `Channel`.
    use_multiprocessing : bool
        Whether to execute `f` across worker processes via `ProcessPoolExecutor`.
    max_workers : int | None
        Maximum number of worker processes passed to `ProcessPoolExecutor`, or `None`
        to let Python choose a default.

    Yields
    ------
    tuple[int, Channel, Callable[[], Channel]]
        Tuple of `(key, channel, get_result)` where calling `get_result()` returns the
        mapped `Channel` or raises the exception produced for that channel.
    """
    if not use_multiprocessing or len(items) <= 1:
        for key, channel in items:
            # Bind `channel` by default arg so the closure does not capture loop state
            yield key, channel, lambda ch=channel: f(ch)
        return

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_item: dict[Future[Channel], tuple[int, Channel]] = {}
        for key, channel in items:
            recreate_framer = channel.pulseframer.recreate_for_worker if channel.pulseframer is not None else None
            future = executor.submit(_run_in_worker, channel, f, recreate_framer)
            future_to_item[future] = (key, channel)
        for future in as_completed(future_to_item):
            key, channel = future_to_item[future]
            yield key, channel, future.result


def _run_channel_map(
    items: list[tuple[int, Channel]],
    f: Callable[[Channel], Channel],
    *,
    allow_throw: bool,
    use_multiprocessing: bool,
    max_workers: int | None,
    progress: Progress,
    task: TaskID,
) -> tuple[dict[int, Channel], dict[int, BadChannel]]:
    """Execute `f` across `items`, handle per-channel errors, and advance progress.

    Parameters
    ----------
    items : list[tuple[int, Channel]]
        Sequence of `(channel_key, channel)` pairs to process.
    f : Callable[[Channel], Channel]
        Function applied to each `Channel`.
    allow_throw : bool
        If `True`, re-raise exceptions immediately instead of recording `BadChannel` entries.
    use_multiprocessing : bool
        Whether to run channel evaluations in a `ProcessPoolExecutor`.
    max_workers : int | None
        Maximum number of worker processes when `use_multiprocessing` is `True`.
    progress : Progress
        Active Rich `Progress` instance tracking task completion.
    task : TaskID
        Task identifier within `progress` to advance after each channel finishes.

    Returns
    -------
    tuple[dict[int, Channel], dict[int, BadChannel]]
        Pair of `(succeeded, failed)` dictionaries keyed by channel number.
    """
    succeeded: dict[int, Channel] = {}
    failed: dict[int, BadChannel] = {}

    for key, channel, get_result in _iter_channel_results(
        items,
        f,
        use_multiprocessing=use_multiprocessing,
        max_workers=max_workers,
    ):
        try:
            succeeded[key] = get_result()
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            if allow_throw:
                raise
            _record_failure(failed, f, key, channel, ex)
        finally:
            progress.advance(task)

    return succeeded, failed


def map_channels(
    channels_obj: Channels,
    f: Callable[[Channel], Channel],
    *,
    allow_throw: bool = False,
    use_multiprocessing: bool = True,
    max_workers: int | None = None,
    description: str = "Analyzing channels",
) -> Channels:
    """Apply `f` to each Channel in `channels_obj`, optionally using multiprocessing.

    Parameters
    ----------
    channels_obj : Channels
        Source collection of channels and prior `bad_channels`.
    f : Callable[[Channel], Channel]
        Top-level picklable function that transforms a `Channel` into a new `Channel`.
    allow_throw : bool, optional
        If `True`, propagate exceptions instead of recording failed channels in
        `bad_channels`, by default `False`.
    use_multiprocessing : bool, optional
        If `True`, run channel mapping in parallel worker processes; otherwise run
        sequentially in the current process, by default `True`.
    max_workers : int | None, optional
        Maximum worker processes for `ProcessPoolExecutor`, or `None` for the default,
        by default `None`.
    description : str, optional
        Label displayed in the progress bar, by default `"Analyzing channels"`.

    Returns
    -------
    Channels
        A new `Channels` instance preserving original channel ordering, restoring
        original `pulseframer` instances where present, and merging any newly recorded
        `BadChannel` entries.
    """
    items = list(channels_obj.channels.items())

    with Progress() as progress:
        task = progress.add_task(f"[cyan]{description}...", total=len(items))
        succeeded, failed = _run_channel_map(
            items,
            f,
            allow_throw=allow_throw,
            use_multiprocessing=use_multiprocessing,
            max_workers=max_workers,
            progress=progress,
            task=task,
        )

    new_channels: dict[int, Channel] = {}
    for key, orig_ch in items:
        if key not in succeeded:
            continue
        mapped_ch = succeeded[key]
        if orig_ch.pulseframer is not None:
            mapped_ch = dataclasses.replace(mapped_ch, pulseframer=orig_ch.pulseframer)
        new_channels[key] = mapped_ch

    new_bad_channels = mass2.misc.merge_dicts_ordered_by_keys(channels_obj.bad_channels, failed)
    return Channels(new_channels, channels_obj.description, bad_channels=new_bad_channels)


def _load_arrow_config(folder: Path, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load *_configuration.toml if available."""
    toml_file: Path | None
    if config_path is not None:
        toml_file = Path(config_path)
    else:
        matches = sorted(folder.glob("*_configuration.toml"))
        toml_file = matches[0] if matches else None
    if toml_file is not None and toml_file.exists():
        with toml_file.open("rb") as f:
            return tomllib.load(f)
    return {}
