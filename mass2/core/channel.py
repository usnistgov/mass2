"""
Data structures and methods for handling a single microcalorimeter channel's pulse data and metadata.
"""

import dataclasses
import os
import lmfit
import polars as pl
import pylab as plt
import marimo as mo
import numpy as np
import time
import tomllib

from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable, Collection, Sequence
from functools import reduce
from pathlib import Path
from matplotlib.colors import Colormap
from matplotlib.backend_bases import MouseEvent
from numpy.typing import ArrayLike, NDArray
from polars.datatypes import Datetime
from typing import Any, TypeAlias

import tzlocal

import mass2
from ..calibration.fluorescence_lines import SpectralLine
from ..calibration.line_models import GenericLineModel, LineModelResult
from . import misc
from . import safe_dill
from .apache_files import ArrowFile
from .filter_steps import OptimalFilterStep
from .misc import alwaysTrue, plot_zoomable, PulseDataFramer, PulseDataFromNumpy
from .multifit import MultiFit, MultiFitQuadraticGainStep, MultiFitMassCalibrationStep
from .offfiles import OffFile
from .optimal_filtering import FilterMaker
from .drift_correction import DriftCorrectStep, TimeDriftCorrectStep
from .recipe import Recipe, RecipeStep, SummarizeStep, ChangeTimeZoneStep
from .noise_algorithms import NoiseModel
from .noise_channel import NoiseChannel

_local_timezone_name = tzlocal.get_localzone_name()

# Define an alias for one or more spectral lines to anchor a calibration, whether by name or line energy
AnchorLine: TypeAlias = str | float | Collection[str | float]


@dataclass(frozen=True)
class ExtTriggerControl:
    """Parameters to control what columns are added when we incorporate external trigger timing info"""

    ms_nearest_trig: bool = True
    ms_last_trig: bool = False
    ms_next_trig: bool = False
    sf_last_trig: bool = False
    sf_next_trig: bool = False
    absolute_sfs: bool = False

    @property
    def require_last(self) -> bool:
        return self.ms_last_trig or self.sf_last_trig or self.ms_nearest_trig or self.absolute_sfs

    @property
    def require_next(self) -> bool:
        return self.ms_next_trig or self.sf_next_trig or self.ms_nearest_trig or self.absolute_sfs


@dataclass(frozen=True)
class ChannelHeader:
    """Metadata about a Channel, of the sort read from file header."""

    description: str  # filename or date/run number, etc
    data_source: str | None  # complete file path, if read from a file
    ch_num: int
    frametime_s: float
    n_presamples: int
    n_samples: int
    df: pl.DataFrame = field(repr=False)
    pulse_data_sources: tuple[str | None, ...] | None = field(default=None, repr=False)
    noise_data_source: str | None = field(default=None, repr=False)

    def leaf_data_sources(self) -> tuple[str | None, ...]:
        """Leaf file paths behind this header's raw data, or `(data_source,)` if not itself a concatenation."""
        if self.pulse_data_sources is not None:
            return self.pulse_data_sources
        return (self.data_source,)

    @classmethod
    def from_ljh_header_df(cls, df: pl.DataFrame) -> "ChannelHeader":
        """Construct from the LJH header dataframe as returned by LJHFile.to_polars()"""
        filepath = df["Filename"][0]
        return cls(
            description=os.path.split(filepath)[-1],
            data_source=filepath,
            ch_num=df["Channel"][0],
            frametime_s=df["Timebase"][0],
            n_presamples=df["Presamples"][0],
            n_samples=df["Total Samples"][0],
            df=df,
        )


@dataclass(frozen=True)  # noqa: PLR0904
class Channel:
    """A single microcalorimeter channel's pulse data and associated metadata."""

    df: pl.DataFrame = field(repr=False)
    header: ChannelHeader = field(repr=True)
    npulses: int
    subframediv: int | None = None
    noise: NoiseModel | None = field(default=None, repr=False)
    good_expr: pl.Expr = field(default_factory=alwaysTrue)
    df_history: list[pl.DataFrame] = field(default_factory=list, repr=False)
    steps: Recipe = field(default_factory=Recipe.new_empty, repr=False)
    steps_elapsed_s: list[float] = field(default_factory=list)
    transform_raw: Callable | None = None
    pulseframer: PulseDataFramer | None = None

    def __post_init__(self) -> None:
        # If column "pulse" exists and is an Array, make sure it has the same number of samples as the header
        pulse_col = "pulse"
        if pulse_col in self.df.columns:
            dtype = self.df[pulse_col].dtype
            if isinstance(dtype, pl.Array) and dtype.size != self.header.n_samples:
                raise ValueError(f"Column '{pulse_col}' has array width {dtype.size} but header.n_samples={self.header.n_samples}")

    def to_noisechannel(self) -> NoiseChannel:
        """Convert a normal Channel to a NoiseChannel"""
        return NoiseChannel(df=self.df, header_df=self.header.df, frametime_s=self.header.frametime_s, pulseframer=self.pulseframer)

    @property
    def shortname(self) -> str:
        """A short name for this channel, suitable for plot titles."""
        return self.header.description

    @property
    def file_prefix(self) -> str:
        """The data source's file prefix, everything before the _chanXYZ.suffix"""
        if not self.header.data_source:
            return ""
        fname = Path(self.header.data_source).name
        return "".join(fname.split("_chan")[:-1])

    @property
    def ch_num(self) -> int:
        "Channel number, from the filename"
        return self.header.ch_num

    @property
    def frametime_s(self) -> float:
        "Sample (or frame) period in seconds, from the file header"
        return self.header.frametime_s

    @property
    def n_presamples(self) -> int:
        "Pretrigger samples in each pulse record, from the file header"
        return self.header.n_presamples

    @property
    def n_samples(self) -> int:
        "Samples per pulse, from the file header"
        return self.header.n_samples

    def head(self, n: int) -> "Channel":
        "Return a new Channel, using only the first `n` pulse records (or if n<0, then all but the last abs(n))."
        if self.pulseframer is not None:
            self.pulseframer.check_rows(len(self.df))
        df = self.df.head(n)
        framer = self.pulseframer.select_rows(np.arange(len(df))) if self.pulseframer is not None else None
        return replace(self, df=df, npulses=len(df), pulseframer=framer)

    def tail(self, n: int) -> "Channel":
        "Return a new Channel, using only the last `n` pulse records (or if n<0, then all but the first abs(n))."
        if self.pulseframer is not None:
            self.pulseframer.check_rows(len(self.df))
        orig_len = len(self.df)
        df = self.df.tail(n)
        start = orig_len - len(df)
        framer = self.pulseframer.select_rows(np.arange(start, orig_len)) if self.pulseframer is not None else None
        return replace(self, df=df, npulses=len(df), pulseframer=framer)

    def sample(self, n: int | None, fraction: float | None = None) -> "Channel":
        "Return a new Channel, using only a random selection of `n` pulse records."
        if self.pulseframer is not None:
            self.pulseframer.check_rows(len(self.df))
        df_indexed = self.df.with_row_index("__sample_idx__")
        sampled = df_indexed.sample(n=n, fraction=fraction, with_replacement=False)
        row_indices = sampled["__sample_idx__"].to_numpy()
        df = sampled.drop("__sample_idx__")
        framer = self.pulseframer.select_rows(row_indices) if self.pulseframer is not None else None
        return replace(self, df=df, npulses=len(df), pulseframer=framer)

    def mo_stepplots(self) -> mo.ui.dropdown:
        """Marimo UI element to choose and display step plots, with a dropdown to choose channel number."""
        desc_ind = {step.description: i for i, step in enumerate(self.steps)}
        first_non_summarize_step = self.steps[0]
        for step in self.steps:
            if isinstance(step, SummarizeStep):
                continue
            first_non_summarize_step = step
            break
        mo_ui = mo.ui.dropdown(
            desc_ind,
            value=first_non_summarize_step.description,
            label=f"choose step for ch {self.ch_num}",
        )

        def show() -> mo.Html:
            """Show the selected step plot."""
            return self._mo_stepplots_explicit(mo_ui)

        def step_ind() -> Any:
            """Get the selected step index from the dropdown item, if any."""
            return mo_ui.value

        mo_ui.show = show
        mo_ui.step_ind = step_ind
        return mo_ui

    def _mo_stepplots_explicit(self, mo_ui: mo.ui.dropdown) -> mo.Html:
        """Marimo UI element to choose and display step plots."""
        step_ind = mo_ui.value
        self.step_plot(step_ind)
        fig = plt.gcf()
        return mo.vstack([mo_ui, misc.show(fig)])

    def get_step(self, index: int) -> tuple[RecipeStep, int]:
        """Get the step at the given index, supporting negative indices."""
        # normalize the index to a positive index
        if index < 0:
            index = len(self.steps) + index
        step = self.steps[index]
        return step, index

    def step_plot(self, step_ind: int, **kwargs: Any) -> plt.Axes:
        """Make a debug plot for the given step index, supporting negative indices."""
        step, step_ind = self.get_step(step_ind)
        if step_ind + 1 == len(self.df_history):
            df_after = self.df
        else:
            df_after = self.df_history[step_ind + 1]
        return step.dbg_plot(df_after, **kwargs)

    def hist(
        self,
        col: str,
        bin_edges: ArrayLike,
        use_good_expr: bool = True,
        use_expr: pl.Expr = pl.lit(True),
    ) -> tuple[NDArray, NDArray]:
        """Compute a histogram of the given column, optionally filtering by good_expr and use_expr."""
        if use_good_expr and self.good_expr is not True:
            # True doesn't implement .and_, haven't found a exper literal equivalent that does
            # so we special case True
            filter_expr = self.good_expr.and_(use_expr)
        else:
            filter_expr = use_expr

        # Group by the specified column and filter using good_expr
        df_small = (self.df.lazy().filter(filter_expr).select(col)).collect()

        values = df_small[col]
        bin_centers, counts = misc.hist_of_series(values, bin_edges)
        return bin_centers, counts

    def plot_hist(
        self,
        col: str,
        bin_edges: ArrayLike,
        axis: plt.Axes | None = None,
        use_good_expr: bool = True,
        use_expr: pl.Expr = pl.lit(True),
    ) -> tuple[NDArray, NDArray]:
        """Compute and plot a histogram of the given column, optionally filtering by good_expr and use_expr.

        Args:
            col (str): Name of the column to histogram
            bin_edges (ArrayLike): Histogram bin edges
            axis (plt.Axes | None, optional): The Axes to plot on, if None, create a new figure. Defaults to None.
            use_good_expr (bool, optional): Whether to use the channel's built-in good expresion. Defaults to True.
            use_expr (pl.Expr, optional): A use-expression to apply before plotting. Defaults to pl.lit(True).

        Returns:
            tuple[NDArray, NDArray]: Array of bin centers and counts, respectively
        """
        if axis is None:
            _, ax = plt.subplots()  # Create a new figure if no axis is provided
        else:
            ax = axis

        bin_centers, counts = self.hist(col, bin_edges=bin_edges, use_good_expr=use_good_expr, use_expr=use_expr)
        _, step_size = misc.midpoints_and_step_size(bin_edges)
        ax.step(bin_centers, counts, where="mid")

        # Customize the plot
        ax.set_xlabel(str(col))
        ax.set_ylabel(f"Counts per {step_size:.02f} unit bin")
        ax.set_title(f"Histogram of {col} for {self.shortname}")
        plot_zoomable()
        return bin_centers, counts

    def plot_hists(
        self,
        col: str,
        bin_edges: ArrayLike,
        group_by_col: str,
        axis: plt.Axes | None = None,
        use_good_expr: bool = True,
        use_expr: pl.Expr = pl.lit(True),
        skip_none: bool = True,
    ) -> tuple[NDArray, dict[str, NDArray]]:
        """
        Plots histograms for values in the given column, grouped by the specified column. There will be
        one separate histogram for each distinct values of the `group_by_col` column.

        Args:
            col (str): The column name to plot.
            bin_edges (array-like): The edges of the bins for the histogram.
            group_by_col (str): The column name to group by. This is required.
            axis (matplotlib.Axes, optional): The axis to plot on. If None, a new figure is created.
            use_good_expr (bool, optional): Whether to use the channel's built-in good expresion. Defaults to True.
            use_expr (pl.Expr, optional): A use-expression to apply before plotting. Defaults to pl.lit(True).
            skip_none (bool, optional): Whether to skip None in the groupings. Defaults to True.

        Returns:
            tuple[NDArray,dict[str, NDArray]]: Array of bin centers and a dictionary mapping group name to
            counts in the histograms.
        """
        if axis is None:
            _, ax = plt.subplots()  # Create a new figure if no axis is provided
        else:
            ax = axis

        if use_good_expr and self.good_expr is not True:
            # True doesn't implement .and_, haven't found a exper literal equivalent that does
            # so we special case True
            filter_expr = self.good_expr.and_(use_expr)
        else:
            filter_expr = use_expr

        # Group by the specified column and filter using good_expr
        df_small = (self.df.lazy().filter(filter_expr).select(col, group_by_col)).collect().sort(group_by_col, descending=False)

        # Plot a histogram for each group
        counts_dict: dict[str, NDArray] = {}
        bin_centers, step_size = misc.midpoints_and_step_size(bin_edges)
        made_plots = False
        for (group_name,), group_data in df_small.group_by(group_by_col, maintain_order=True):
            if group_name is None and skip_none:
                continue
            # Get the data for the column to plot
            values = group_data[col]
            _, counts = misc.hist_of_series(values, bin_edges)
            group_name_str = str(group_name)
            counts_dict[group_name_str] = counts
            ax.step(bin_centers, counts, where="mid", label=group_name_str)
            made_plots = True

        # Customize the plot
        ax.set_xlabel(str(col))
        if len(counts_dict) > 0:
            ax.set_ylabel(f"Counts per {step_size:.02f} unit bin")
        ax.set_title(f"Histogram of {col} grouped by {group_by_col}")

        # Add a legend to label the groups
        if made_plots:
            ax.legend(title=group_by_col)
        plot_zoomable()

        return bin_centers, counts_dict

    def plot_scatter(  # noqa: PLR0917
        self,
        x_col: str,
        y_col: str,
        cont_color_col: str | None = None,
        color_col: str | None = None,
        use_expr: pl.Expr = pl.lit(True),
        use_good_expr: bool = True,
        skip_none: bool = True,
        axis: plt.Axes | None = None,
        annotate: bool = False,
        max_points: int | None = None,
        extended_title: bool = True,
    ) -> None:
        """Generate a scatter plot of `y_col` vs `x_col`, optionally colored by `color_col`.

        Parameters
        ----------
        x_col : str
            Name of the column to put on the x axis
        y_col : str
            Name of the column to put on the y axis
        cont_color_col : str | None, optional
            Name of the column to use for continuously coloring points, by default None
        color_col : str | None, optional
            Name of the column to discretely color points by (generally a low cardinality
            category like "state_label"), by default None
            At least of `cont_color_col` and `color_col` must be None
        use_expr : pl.Expr, optional
            An expression to select plottable points, by default pl.lit(True)
        use_good_expr : bool, optional
            Whether to apply the object's `good_expr` before plotting, by default True
        skip_none : bool, optional
            Whether to skip color categories with no name, by default True
        axis : plt.Axes | None, optional
            Axes to plot on, by default None
        annotate : bool, optional
            Whether to annotate points that are hovered over or clicked on by the mouse, by default True
        max_points: int, optional
            Maximum number of points allowed in scatter plot (or if None, no maximum). To ensure representative
            from all portions of the data, only 1 of each consecutive N points will be plotted, with N chosen to
            be consistent with the `max_points` requirement.
        extended_title : bool, optional
            Whether to represent the use and good expressions as lines 2-3 in the plot title,
        """
        # You can't have both kinds of colors: you either use `color_col` for categorical coloring,
        # or cont_color_col for continuous coloring, or neither.
        assert color_col is None or cont_color_col is None

        if axis is None:
            fig = plt.figure()
            axis = plt.gca()
        plt.sca(axis)  # set current axis so I can use plt api
        filter_expr = use_expr
        if use_good_expr:
            filter_expr = self.good_expr.and_(use_expr)
        index_name = "pulse_idx"
        # Caused errors in Polars 1.35 if this was "index". See issue #85.

        # Plot only 1 data value out of every n, if max_points argument is an integer.
        # Compute n from the ratio of all points to max_points.
        plot_every_nth = 1
        if max_points is not None:
            if max_points < self.npulses:
                plot_every_nth = 1 + (self.npulses - 1) // max_points

        columns_to_keep = [x_col, y_col, index_name]
        if color_col is not None:
            columns_to_keep.append(color_col)
        if cont_color_col is not None:
            columns_to_keep.append(cont_color_col)
        df_small = (
            self.df
            .lazy()
            .with_row_index(name=index_name)
            .filter(filter_expr)
            .select(*columns_to_keep)
            .gather_every(plot_every_nth)
            .collect()
        )
        lines_pnums: list[tuple[plt.Line2D, pl.Series]] = []

        if cont_color_col is not None:
            line = plt.scatter(
                df_small.select(x_col).to_series(),
                df_small.select(y_col).to_series(),
                s=3,
                c=df_small.select(cont_color_col).to_series(),
            )

        else:
            for (name,), data in df_small.group_by(color_col, maintain_order=True):
                if name is None and skip_none and color_col is not None:
                    continue
                (line,) = plt.plot(
                    data.select(x_col).to_series(),
                    data.select(y_col).to_series(),
                    ".",
                    label=name,
                )
                lines_pnums.append((line, data.select(index_name).to_series()))

        if annotate:
            fig = plt.gcf()
            annotation = axis.annotate(
                "",
                xy=(0, 0),
                xytext=(-20, 20),
                textcoords="offset points",
                bbox=dict(boxstyle="round", fc="w"),
                arrowprops=dict(arrowstyle="->"),
            )
            annotation.set_visible(False)

            def update_note(points: list) -> None:
                """Generate a matplotlib hovering note about the data point index

                Parameters
                ----------
                points : list
                    List of the plotted data points that are hovered over
                """
                # TODO: this only works if the first line object has the pulse we want.
                line, pnum = lines_pnums[0]
                x, y = line.get_data()
                idx = int(points[0])
                x_arr = np.asarray(x)
                y_arr = np.asarray(y)
                annotation.xy = (float(x_arr.item(idx)), float(y_arr.item(idx)))
                text2 = " ".join([str(pnum[idx]) for n in points])
                if len(points) > 1:
                    text = f"Pulses [{text2}]"
                else:
                    text = f"Pulse {text2}"
                annotation.set_text(text)
                patch = annotation.get_bbox_patch()
                if patch:
                    patch.set_alpha(0.75)

            def hover(event: MouseEvent) -> None:
                """Callback to be used when mouse hovers near a plotted point

                Parameters
                ----------
                event : MouseEvent
                    The mouse-related event; contains location information
                """
                vis = annotation.get_visible()
                if event.inaxes != axis:
                    return
                cont, ind = line.contains(event)
                if cont:
                    update_note(ind["ind"])
                    annotation.set_visible(True)
                    fig.canvas.draw_idle()
                elif vis:
                    annotation.set_visible(False)
                    fig.canvas.draw_idle()

            def click(event: MouseEvent) -> None:
                """Callback to be used when mouse clicks near a plotted point

                Parameters
                ----------
                event : MouseEvent
                    The mouse-related event; contains location information
                """
                if event.inaxes != axis:
                    return
                cont, ind = line.contains(event)
                if cont:
                    pnum = lines_pnums[0][1]
                    rownum = pnum[int(ind["ind"][0])]
                    print(f"This is pulse# {rownum}")
                    print(self.df.drop("pulse").row(rownum, named=True))

            fig.canvas.mpl_connect("motion_notify_event", hover)
            fig.canvas.mpl_connect("button_press_event", click)

        plt.xlabel(str(x_col))
        plt.ylabel(str(y_col))

        if extended_title:
            title_parts = [self.header.description]

            def truncated_str(s: str, max: int = 50) -> str:
                if len(s) <= 50:
                    return s
                return s[:50] + "..."

            if use_expr is not pl.lit(True):
                usestr = truncated_str("Use: " + str(use_expr))
                title_parts.append(usestr)
            title_parts.append("Good: " + truncated_str(str(self.good_expr)))
            title_str = "\n".join(title_parts)
        else:
            title_str = self.header.description
        plt.title(title_str)
        if color_col is not None:
            plt.legend(title=color_col)
        plot_zoomable()

    def plot_pulses(  # noqa: PLR0914, PLR0917
        self,
        length: int = 30,
        skip: int = 0,
        random: bool = False,
        record_numbers: Collection[Any] | pl.Series | None = None,
        subtract_baseline: bool = False,
        derivative: bool = False,
        summarize: bool = True,
        summary_columns: Collection[Any] | None = None,
        pulse_field: str = "pulse",
        use_expr: pl.Expr = pl.lit(True),
        use_good_expr: bool = True,
        axis: plt.Axes | None = None,
        cm: str | Colormap = "viridis_r",
    ) -> None:
        """Plot some example pulses

        Parameters
        ----------
        length : int, optional
            How many pulses to plot, by default 30
        skip : int, optional
            Start plotting at this pulse record number, by default 0
        random : bool, optional
            Whether to plot `length` randomly selected records, by default False
            If True, `skip` is ignored.
        record_numbers : Collection[Any] | pl.Series | None, optional
            Plot the specified records, numbered from 0 for the first in the dataframe, by default None.
            If given, `length`, `skip`, and `random` are ignored.
        subtract_baseline : bool, optional
            Whether to subtract the pretrigger mean before plotting each record, by default False
        derivative : bool, optional
            Whether to plot the "derivative" of a pulse (actually the successive differences), by default False
        summarize : bool, optional
            Whether to summarize key facts about each plotted pulse to the terminal, by default True
        summary_columns : Collection[Any] | None, optional
            Which specific data columns to report in the summary to the terminal, by default None
            If None, then a pre-selected set are reported.
        pulse_field : str
            The column name in the polars dataframe where plottable pulses, by default "pulse"
        use_expr : pl.Expr, optional
            An expression to select plottable points, by default pl.lit(True)
        use_good_expr : bool, optional
            Whether to apply the object's `good_expr` before plotting, by default True
            If True, then the existing `good_expr` will be applied AND the `use_expr` will be, too.
        axis : plt.Axes | None, optional
            Axes to plot on, by default None
            If None, create a new figure.
        cm : str | Colormap, optional
            The colormap to use for distinguishing pulses, by default "viridis_r"
        """
        assert self.pulseframer is not None
        self.pulseframer.check_rows(len(self.df))
        test_df = self.pulseframer.load_raw_pulses([0])
        pulse_type = test_df[pulse_field].dtype
        assert pulse_type in (pl.Array, pl.List), (  # noqa: PLR6201
            f"Cannot plot column '{pulse_field}' as pulse records: not a pl.Array or pl.List type"
        )

        if axis is None:
            _, axis = plt.subplots()  # Create a new figure if no axis is provided

        if use_good_expr and self.good_expr is not True:
            # True doesn't implement .and_, haven't found a exper literal equivalent that does
            # so we special case True
            filter_expr = self.good_expr.and_(use_expr)
        else:
            filter_expr = use_expr

        if isinstance(cm, str):
            cmap = plt.get_cmap(cm)
        else:
            cmap = cm

        lf = self.df.lazy().with_row_index("Record #")
        if record_numbers is None:
            if random:
                title = f"{length} random pulses"
                lf = lf.filter(filter_expr).collect().sample(length).lazy().sort("Record #")
            else:
                lf = lf.filter(filter_expr).slice(skip, length)
                title = f"{length} selected pulses"
        else:
            title = f"Pulses #{record_numbers}"
            lf = lf.filter(pl.col("Record #").is_in(record_numbers))
        axis.set_title(f"{title} from Chan {self.ch_num}")
        if summarize:
            # Preferred data info to print to terminal.
            if summary_columns is None:
                summary_columns = [
                    "Record #",
                    "pretrig_mean",
                    "pulse_rms",
                    "pulse_average",
                    "rise_time",
                    "peak_value",
                    "energy_5lagy",
                    "state_label",
                ]
            # Remove preferred column if it doesn't exist
            columns = [c for c in summary_columns if c in lf.collect_schema().names()]
            summary_df = lf.select(columns).collect()
            summary_df.show(limit=None)

        frametime_ms = self.frametime_s * 1e3
        sample_x = np.arange(self.header.n_samples) - self.header.n_presamples

        def samples2ms(s: ArrayLike) -> ArrayLike:
            return np.asarray(s) * frametime_ms

        def ms2samples(ms: ArrayLike) -> ArrayLike:
            return np.asarray(ms) / frametime_ms

        upper_axis = axis.secondary_xaxis("top", functions=(samples2ms, ms2samples))
        upper_axis.set_xlabel("Time after trigger (ms)")
        axis.set_xlabel("Samples after trigger")

        df = lf.select(("Record #", "pretrig_mean")).collect()
        idx = df["Record #"]
        ptmean = df["pretrig_mean"]
        pulses = self.pulseframer.load_raw_pulses(idx)[pulse_field].to_numpy()
        if self.transform_raw is not None:
            pulses = self.transform_raw(pulses)
        N = len(idx)
        for i in range(N):
            pulse = pulses[i]
            color = cmap(i / N)
            if subtract_baseline:
                pulse = pulse - ptmean[i]  # noqa: PLR6104
            if derivative:
                pulse = np.hstack((0, np.diff(np.asarray(pulse, dtype=float))))
            axis.plot(sample_x, pulse, color=color)
        plot_zoomable()

    def good_series(self, col: str, use_expr: pl.Expr = pl.lit(True)) -> pl.Series:
        """Return a Polars Series of the given column, filtered by good_expr and use_expr."""
        return mass2.misc.good_series(self.df, col, self.good_expr, use_expr)

    @property
    def last_avg_pulse(self) -> NDArray | None:
        """Return the average pulse stored in the last recipe step that's an optimal filter step

        Returns
        -------
        NDArray | None
            The last filtering step's signal model, or None if no such step
        """
        for step in reversed(self.steps):
            if isinstance(step, OptimalFilterStep):
                return step.filter_maker.signal_model
        return None

    @property
    def last_filter(self) -> NDArray | None:
        """Return the average pulse stored in the last recipe step that's an optimal filter step

        Returns
        -------
        NDArray | None
            The last filtering step's signal model, or None if no such step
        """
        for step in reversed(self.steps):
            if isinstance(step, OptimalFilterStep):
                return step.filter.values
        return None

    @property
    def last_v_over_dv(self) -> float | None:
        """Return the predicted V/dV stored in the last recipe step that's an optimal filter step

        Returns
        -------
        float | None
            The last filtering step's predicted V/dV ratio, or None if no such step
        """
        for step in reversed(self.steps):
            if isinstance(step, OptimalFilterStep):
                return step.filter.predicted_v_over_dv
        return None

    def last_noise_psd(self, model: bool = False) -> tuple[NDArray, NDArray] | None:
        """Return the noise PSD estimated directly from the data or approximated by the whitening model.

        Params
        ------
        model: bool
            Whether to return the whitening model power spectrum, by default False.

        Returns
        -------
        tuple[NDArray, NDArray] | None
            The tuple (frequencies, noise spectrum), or None if there is no noise model
        """
        if not self.noise:
            return None
        if model:
            nfreq = len(self.noise.welch_psd)
            return self.noise.model_psd(nfreq)
        return self.noise.welch_psd

    @property
    def last_noise_autocorrelation(self) -> NDArray | None:
        """Return the noise autocorrelation, approximated by the whitening model.

        Returns
        -------
        NDArray | None
            The noise autocorrelation, or None if there is no noise model
        """
        if not self.noise:
            return None
        n_lags = self.noise.pulse_length
        return self.noise.model_autocorrelation(n_lags, normalize=False)

    def rough_cal_combinatoric(
        self,
        line_names: list[str],
        uncalibrated_col: str,
        calibrated_col: str,
        ph_smoothing_fwhm: float,
        n_extra: int = 3,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Learn a rough calibration by trying all combinatorically possible peak assignments."""
        step = mass2.core.RoughCalibrationStep.learn_combinatoric(
            self,
            line_names,
            uncalibrated_col=uncalibrated_col,
            calibrated_col=calibrated_col,
            ph_smoothing_fwhm=ph_smoothing_fwhm,
            n_extra=n_extra,
            use_expr=use_expr,
        )
        return self.with_step(step)

    def rough_cal_combinatoric_height_info(
        self,
        line_names: list[str],
        line_heights_allowed: list[list[int]],
        uncalibrated_col: str,
        calibrated_col: str,
        ph_smoothing_fwhm: float,
        n_extra: int = 3,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Learn a rough calibration by trying all combinatorically possible peak assignments,
        using known relative peak heights to limit the possibilities."""
        step = mass2.core.RoughCalibrationStep.learn_combinatoric_height_info(
            self,
            line_names,
            line_heights_allowed,
            uncalibrated_col=uncalibrated_col,
            calibrated_col=calibrated_col,
            ph_smoothing_fwhm=ph_smoothing_fwhm,
            n_extra=n_extra,
            use_expr=use_expr,
        )
        return self.with_step(step)

    def rough_cal(  # noqa: PLR0917
        self,
        line_names: list[str | float],
        uncalibrated_col: str = "filtValue",
        calibrated_col: str | None = None,
        use_expr: pl.Expr = pl.lit(True),
        max_fractional_energy_error_3rd_assignment: float = 0.1,
        min_gain_fraction_at_ph_30k: float = 0.25,
        fwhm_pulse_height_units: float = 75,
        n_extra_peaks: int = 10,
        acceptable_rms_residual_e: float = 10,
    ) -> "Channel":
        """Learn a rough calibration by trying to assign the 3 brightest peaks,
        then fitting a line to those and looking for other peaks that fit that line.
        """
        step = mass2.core.RoughCalibrationStep.learn_3peak(
            self,
            line_names,
            uncalibrated_col,
            calibrated_col,
            use_expr,
            max_fractional_energy_error_3rd_assignment,
            min_gain_fraction_at_ph_30k,
            fwhm_pulse_height_units,
            n_extra_peaks,
            acceptable_rms_residual_e,
        )
        return self.with_step(step)

    def stepwise_cal(
        self,
        plan: Sequence[tuple[AnchorLine, float | None, float | None]],
        uncalibrated_col: str = "filtValue",
        calibrated_col: str | None = None,
        fwhm_pulse_height_units: float = 75,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Learn a rough calibration from a stepwise heuristic.
        A sequence of (sets of) lines are named, and identified with the N most intense lines in a given energy range.
        At each step, "energy range" is based on a calibration that comes from lines found in all previous steps.
        For the first step, before any calibration, "energy range" refers to raw uncalibrated units (so it often makes
        sense to choose no energy range for that step, if you can identify the brightest line across all energies).

        Parameters
        ----------
        plan : Sequence[tuple[AnchorLine, float  |  None, float  |  None]]
            A sequence (list or tuple) of values of the form (`lines`, minE, maxE), where
            lines is one of:
                A line name (string), which must be a key to the `mass2.STANDARD_FEATURES` dictionary
                A line energy (integer or float)
                A list/tuple of names and/or energies
            minE is the minimum approximate energy to check for peaks, or None if no minimum is needed
            maxE is the maximum approximate energy to check for peaks, or None if no maximum is needed

            If the plan contains N>1 line names and/or energies, then they are assumed to be the N most intense
            lines in the energy range defined by [minE, maxE].
        uncalibrated_col : str
            Name of the uncalibrated data to be extracted from `ch.df`
        calibrated_col : str | None, optional
            Name of the energy-calibrated data to be added to `ch.df`, by default None.
            If None, then the calibrated column will be the uncalibrated name, with "energy_" prepended.
        fwhm_pulse_height_units : float, optional
            The smearing (initially in pulse height units) to use for peak-finding, by default 75
        use_expr : pl.Expr, optional
            A use-data expression, by default pl.lit(True). Often an expression like `pl.col("state_label")="MyCal"`
            would make sense.

        Returns
        -------
        Channel
            This channel, with the calibration step included
        """
        step = mass2.core.StepwiseCalStep.learn(self, plan, uncalibrated_col, calibrated_col, fwhm_pulse_height_units, use_expr)
        return self.with_step(step)

    def with_step(self, step: RecipeStep) -> "Channel":
        """Return a new Channel with the given step applied to generate new columns in the dataframe."""
        existing = set(step.output) & set(self.df.columns)
        if existing:
            raise ValueError(f"step outputs {sorted(existing)} already exist")
        t_start = time.time()
        df2 = step.calc_from_df(self.df, self.pulseframer)
        elapsed_s = time.time() - t_start
        ch2 = dataclasses.replace(
            self,
            df=df2,
            good_expr=self.good_expr if isinstance(step, ChangeTimeZoneStep) else step.good_expr,
            df_history=self.df_history + [self.df],
            steps=self.steps.with_step(step),
            steps_elapsed_s=self.steps_elapsed_s + [elapsed_s],
        )
        return ch2

    def with_steps(self, steps: Recipe) -> "Channel":
        """Return a new Channel with the given steps applied to generate new columns in the dataframe."""
        ch2 = self
        for step in steps:
            ch2 = ch2.with_step(step)
        return ch2

    def with_good_expr(self, good_expr: pl.Expr, replace: bool = False) -> "Channel":
        """Return a new Channel with the given good_expr, combined with the existing good_expr by "and",
        of by replacing it entirely if `replace` is True."""
        # the default value of self.good_expr is pl.lit(True)
        # and_(True) will just add visual noise when looking at good_expr and not affect behavior
        if good_expr is True:
            good_expr = pl.lit(True)
        if not replace:
            if good_expr is True or good_expr.meta.eq(pl.lit(True)):
                return self
            good_expr = good_expr.and_(self.good_expr)
        return dataclasses.replace(self, good_expr=good_expr)

    def with_column_map_step(self, input_col: str, output_col: str, f: Callable) -> "Channel":
        """f should take a numpy array and return a numpy array with the same number of elements"""
        step = mass2.core.recipe.ColumnAsNumpyMapStep([input_col], [output_col], good_expr=self.good_expr, use_expr=pl.lit(True), f=f)
        return self.with_step(step)

    def with_good_expr_pretrig_rms_and_postpeak_deriv(
        self, n_sigma_pretrig_rms: float = 20, n_sigma_postpeak_deriv: float = 20, replace: bool = False
    ) -> "Channel":
        """Set good_expr to exclude pulses with pretrigger RMS or postpeak derivative above outlier-resistant thresholds."""
        max_postpeak_deriv = misc.outlier_resistant_nsigma_above_mid(
            self.df["postpeak_deriv"].to_numpy(), nsigma=n_sigma_postpeak_deriv
        )
        max_pretrig_rms = misc.outlier_resistant_nsigma_above_mid(self.df["pretrig_rms"].to_numpy(), nsigma=n_sigma_pretrig_rms)
        good_expr = (pl.col("postpeak_deriv") < max_postpeak_deriv).and_(pl.col("pretrig_rms") < max_pretrig_rms)
        return self.with_good_expr(good_expr, replace)

    def with_range_around_median(self, col: str, range_up: float, range_down: float) -> "Channel":
        """Set good_expr to exclude pulses with `col` outside the given range around its median."""
        med = np.nanmedian(self.df[col].to_numpy())
        return self.with_good_expr(pl.col(col).is_between(med - range_down, med + range_up))

    def with_good_expr_below_nsigma_outlier_resistant(
        self, col_nsigma_pairs: Iterable[tuple[str, float]], replace: bool = False, use_prev_good_expr: bool = True
    ) -> "Channel":
        """Set good_expr to exclude pulses with any of the given columns above outlier-resistant thresholds.
        Always sets lower limit at 0, so don't use for values that can be negative
        """
        if use_prev_good_expr:
            df = self.df.lazy().select(pl.exclude("pulse")).filter(self.good_expr).collect()
        else:
            df = self.df

        exprs = [
            pl.col(col).is_between(0, misc.outlier_resistant_nsigma_above_mid(df[col].to_numpy(), nsigma=nsigma))
            for col, nsigma in col_nsigma_pairs
        ]
        assert exprs, "col_nsigma_pairs must not be empty"
        good_expr: pl.Expr = reduce(lambda a, b: a.and_(b), exprs)
        return self.with_good_expr(good_expr, replace)

    def with_good_expr_nsigma_range_outlier_resistant(
        self, col_nsigma_pairs: Iterable[tuple[str, float]], replace: bool = False, use_prev_good_expr: bool = True
    ) -> "Channel":
        """Set good_expr to exclude pulses with any of the given columns above outlier-resistant thresholds.
        Always sets lower limit at 0, so don't use for values that can be negative
        """
        if use_prev_good_expr:
            df = self.df.lazy().select(pl.exclude("pulse")).filter(self.good_expr).collect()
        else:
            df = self.df

        exprs = [
            pl.col(col).is_between(0, misc.outlier_resistant_nsigma_above_mid(df[col].to_numpy(), nsigma=nsigma))
            for col, nsigma in col_nsigma_pairs
        ]
        assert exprs, "col_nsigma_pairs must not be empty"
        good_expr: pl.Expr = reduce(lambda a, b: a.and_(b), exprs)
        return self.with_good_expr(good_expr, replace)

    def typical_peak_ind(self, col: str = "pulse") -> int:
        """Return the typical peak index of the given column, using the median peak index for the first 100 pulses."""
        assert self.pulseframer is not None
        raw = self.pulseframer.load_raw_chunk(0, 100)[col].to_numpy()
        if self.transform_raw is not None:
            raw = self.transform_raw(raw)
        return int(np.median(raw.argmax(axis=1)))

    def summarize_pulses(self, col: str = "pulse", pretrigger_ignore_samples: int = 0, peak_index: int | None = None) -> "Channel":
        """Summarize the pulses, adding columns for pulse height, pretrigger mean, etc."""
        if peak_index is None:
            peak_index = self.typical_peak_ind(col)
        out_names = mass2.core.pulse_algorithms.result_dtype.names
        # mypy (incorrectly) thinks `out_names` might be None, and `list(None)` is forbidden. Assertion makes it happy again.
        assert out_names is not None
        assert self.pulseframer is not None
        outputs = list(out_names)
        step = SummarizeStep(
            inputs=[col],
            output=outputs,
            good_expr=self.good_expr,
            use_expr=pl.lit(True),
            frametime_s=self.frametime_s,
            peak_index=peak_index,
            pretrigger_ignore_samples=pretrigger_ignore_samples,
            n_presamples=self.n_presamples,
            transform_raw=self.transform_raw,
        )
        return self.with_step(step)

    def correct_pretrig_mean_jumps(
        self, uncorrected: str = "pretrig_mean", corrected: str = "ptm_jf", period: int = 4096
    ) -> "Channel":
        """Correct pretrigger mean jumps in the raw pulse data, writing to a new column."""
        step = mass2.core.recipe.PretrigMeanJumpFixStep(
            inputs=[uncorrected, next(c for c in ("subframecount", "framecount", "timestamp") if c in self.df.columns)],
            output=[corrected],
            good_expr=self.good_expr,
            use_expr=pl.lit(True),
            period=period,
        )
        return self.with_step(step)

    def with_select_step(self, col_expr_dict: dict[str, pl.Expr]) -> "Channel":
        """
        This step is meant for interactive exploration; it's basically like the df.select() method, but it's saved as a step.
        """
        extract = mass2.misc.extract_column_names_from_polars_expr
        inputs: set[str] = set()
        for expr in col_expr_dict.values():
            inputs.update(extract(expr))
        step = mass2.core.recipe.SelectStep(
            inputs=list(inputs),
            output=list(col_expr_dict.keys()),
            good_expr=self.good_expr,
            use_expr=pl.lit(True),
            col_expr_dict=col_expr_dict,
        )
        return self.with_step(step)

    def with_categorize_step(self, category_condition_dict: dict[str, pl.Expr], output_col: str = "category") -> "Channel":
        """Add a recipe step that categorizes pulses based on the given conditions."""
        # ensure the first condition is True, to be used as a fallback
        first_expr = next(iter(category_condition_dict.values()))
        if not first_expr.meta.eq(pl.lit(True)):
            category_condition_dict = {"fallback": pl.lit(True), **category_condition_dict}
        extract = mass2.misc.extract_column_names_from_polars_expr
        inputs: set[str] = set()
        for expr in category_condition_dict.values():
            inputs.update(extract(expr))
        step = mass2.core.recipe.CategorizeStep(
            inputs=list(inputs),
            output=[output_col],
            good_expr=self.good_expr,
            use_expr=pl.lit(True),
            category_condition_dict=category_condition_dict,
        )
        return self.with_step(step)

    def compute_average_pulse(self, pulse_col: str = "pulse", use_expr: pl.Expr = pl.lit(True), limit: int = 2000) -> NDArray:
        """Compute an average pulse given a use expression.

        Parameters
        ----------
        pulse_col : str, optional
            Name of the column in self.df containing raw pulses, by default "pulse"
        use_expr : pl.Expr, optional
            Selection (in addition to self.good_expr) to use, by default pl.lit(True)
        limit : int, optional
            Use no more than this many pulses, by default 2000

        Returns
        -------
        NDArray
            _description_
        """
        assert self.pulseframer is not None
        self.pulseframer.check_rows(len(self.df))
        idx = (self.df.lazy().with_row_index("Record #").filter(self.good_expr).filter(use_expr).limit(limit).collect())["Record #"]
        pulses = self.pulseframer.load_raw_pulses(idx)[pulse_col].to_numpy()
        if self.transform_raw is not None:
            pulses = self.transform_raw(pulses)
        avg_pulse = pulses.mean(axis=0)
        avg_pulse -= avg_pulse[: self.n_presamples].mean()
        return avg_pulse

    def filter5lag(  # noqa: PLR0917
        self,
        pulse_col: str = "pulse",
        peak_y_col: str = "5lagy",
        peak_x_col: str = "5lagx",
        f_3db: float = 25e3,
        use_expr: pl.Expr = pl.lit(True),
        time_constant_s_of_exp_to_be_orthogonal_to: float | None = None,
        fourier: bool = False,
        cut_pre: int = 0,
        cut_post: int = 0,
    ) -> "Channel":
        """Compute a 5-lag optimal filter and apply it.

        Parameters
        ----------
        pulse_col : str, optional
            Which column contains raw data, by default "pulse"
        peak_y_col : str, optional
            Column to contain the optimal filter results, by default "5lagy"
        peak_x_col : str, optional
            Column to contain the 5-lag filter's estimate of arrival-time/phase, by default "5lagx"
        f_3db : float, optional
            A low-pass filter 3 dB point to apply to the computed filter, by default 25e3
        use_expr : pl.Expr, optional
            An expression to select pulses for averaging, by default pl.lit(True)
        time_constant_s_of_exp_to_be_orthogonal_to : float | None, optional
            Optionally an exponential decay time to make the filter insensitive to, by default None
        fourier : bool, optional
            Whether to use filters constructed in the Fourier domain, by default False
            The alternative, default choice is to construct time-domain filters using the noise autocorrelation
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Channel
            This channel with a Filter5LagStep added to the recipe.
        """
        assert self.noise
        shortening_5lag = 4  # 5-lag filters shorten the pulse by 2 on each end
        avg_pulse = self.compute_average_pulse(pulse_col=pulse_col, use_expr=use_expr)
        filter_maker = FilterMaker(
            signal_model=avg_pulse,
            n_pretrigger=self.n_presamples,
            noise_model=self.noise.with_pulse_length(len(avg_pulse) - shortening_5lag),
            sample_time_sec=self.frametime_s,
        )

        if time_constant_s_of_exp_to_be_orthogonal_to is None:
            if fourier:
                filter5lag = filter_maker.compute_fourier(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)
            else:
                filter5lag = filter_maker.compute_5lag(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)
        else:
            if fourier:
                raise NotImplementedError(
                    "Can't make filters orthogonal to an exponential AND in Fourier domain (i.e. without noise autocorrelation)"
                )
            ets = time_constant_s_of_exp_to_be_orthogonal_to
            filter5lag = filter_maker.compute_5lag_noexp(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post, exp_time_seconds=ets)
        step = OptimalFilterStep(
            inputs=[pulse_col],
            output=[peak_x_col, peak_y_col],
            good_expr=self.good_expr,
            use_expr=use_expr,
            filter=filter5lag,
            noise_model=self.noise,
            filter_maker=filter_maker,
            transform_raw=self.transform_raw,
        )
        return self.with_step(step)

    def filter1lag(  # noqa: PLR0917
        self,
        pulse_col: str = "pulse",
        peak_y_col: str = "1lagy",
        peak_x_col: str = "1lagx",
        f_3db: float = 25e3,
        use_expr: pl.Expr = pl.lit(True),
        fourier: bool = False,
        longest_autocorr_filter: int = 10_000,
        cut_pre: int = 0,
        cut_post: int = 0,
    ) -> "Channel":
        """Compute a 1-lag optimal filter and apply it.

        Parameters
        ----------
        pulse_col : str, optional
            Which column contains raw data, by default "pulse"
        peak_y_col : str, optional
            Column to contain the optimal filter results, by default "1lagy"
        peak_x_col : str, optional
            Column to contain the 5-lag filter's estimate of arrival-time/phase, by default "1lagx"
        f_3db : float, optional
            A low-pass filter 3 dB point to apply to the computed filter, by default 25e3
        use_expr : pl.Expr, optional
            An expression to select pulses for averaging, by default pl.lit(True)
        fourier : bool, optional
            Whether to use filters constructed in the Fourier domain, by default False
            The alternative, default choice is to construct time-domain filters using the noise autocorrelation
        longest_autocorr_filter: int, optional
            Don't compute noise autocorrelation-based filters if the record length exceeds this limit, by default 10000.
            (Filters based on very long autocorrelations take O(N^2) operations and memory to generate.)
            If exceeded, filters will be Fourier-space filters.
        cut_pre : int
            The number of initial samples to be given zero weight, by default 0
        cut_post : int
            The number of samples at the end of a record to be given zero weight, by default 0

        Returns
        -------
        Channel
            This channel with a Filter5LagStep added to the recipe.
        """
        assert self.noise
        shortening_1lag = 0  # 1-lag filters do not shorten the pulse records
        n_samples_1lag = self.n_samples - shortening_1lag
        if not fourier:
            suggest = "use `fourier=True` or increase `longest_autocorr_filter`"
            assert n_samples_1lag <= longest_autocorr_filter, (
                f"Autocorrelation not computed for records exceeding {longest_autocorr_filter}; {suggest}"
            )

        assert self.noise
        avg_pulse = self.compute_average_pulse(pulse_col=pulse_col, use_expr=use_expr)
        filter_maker = FilterMaker(
            signal_model=avg_pulse,
            n_pretrigger=self.n_presamples,
            noise_model=self.noise,
            sample_time_sec=self.frametime_s,
        )

        if fourier:
            filter1lag = filter_maker.compute_fourier(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)
        else:
            filter1lag = filter_maker.compute_1lag(f_3db=f_3db, cut_pre=cut_pre, cut_post=cut_post)
        step = OptimalFilterStep(
            inputs=[pulse_col],
            output=[peak_x_col, peak_y_col],
            good_expr=self.good_expr,
            use_expr=use_expr,
            filter=filter1lag,
            noise_model=self.noise,
            filter_maker=filter_maker,
            transform_raw=self.transform_raw,
        )
        return self.with_step(step)

    def compute_ats_model(self, pulse_col: str, use_expr: pl.Expr = pl.lit(True), limit: int = 2000) -> tuple[NDArray, NDArray]:
        """Compute the average pulse and arrival-time model for an ATS filter.
        We use the first `limit` pulses that pass `good_expr` and `use_expr`.

        Parameters
        ----------
        pulse_col : str
            _description_
        use_expr : pl.Expr, optional
            _description_, by default pl.lit(True)
        limit : int, optional
            _description_, by default 2000

        Returns
        -------
        tuple[NDArray, NDArray]
            _description_
        """
        assert self.pulseframer is not None
        self.pulseframer.check_rows(len(self.df))
        # idx = (self.df.lazy().with_row_index("Record #").filter(self.good_expr).filter(use_expr).limit(limit).collect())["Record #"]
        # pulses = self.pulseframer.load_raw_pulses(idx)[pulse_col].to_numpy()
        df = (
            self.df
            .lazy()
            .with_row_index("Record #")
            .filter(self.good_expr)
            .filter(use_expr)
            .limit(limit)
            .select("Record #", "pulse_rms", "promptness", "pretrig_mean")
            .collect()
        )

        # Adjust promptness: subtract a linear trend with pulse_rms
        prms = df["pulse_rms"].to_numpy()
        promptness = df["promptness"].to_numpy()
        poly = np.poly1d(np.polyfit(prms, promptness, 1))
        pshifted = promptness - poly(prms)
        df = df.with_columns(promptshifted=pshifted)

        # Rescale promptness quadratically to span approximately [-0.5, +0.5], dropping any pulses with abs(t) > 0.45.
        x, y, z = np.percentile(df["promptshifted"], [10, 50, 90])
        A = np.array([[x * x, x, 1], [y * y, y, 1], [z * z, z, 1]])
        param = np.linalg.solve(A, [-0.4, 0, +0.4])
        ATime = np.poly1d(param)(pshifted)
        df = df.with_columns(ATime=ATime).filter(np.abs(ATime) < 0.45).drop("promptshifted")

        # Compute mean pulse and dt model as the offset and slope of a linear fit to each pulse sample vs ATime
        idx = df["Record #"]
        pulse = self.pulseframer.load_raw_pulses(idx)[pulse_col].to_numpy()
        if self.transform_raw is not None:
            pulse = self.transform_raw(pulse)
        avg_pulse = np.zeros(self.n_samples, dtype=float)
        dt_model = np.zeros(self.n_samples, dtype=float)
        for i in range(self.n_presamples, self.n_samples):
            slope, offset = np.polyfit(df["ATime"], (pulse[:, i] - df["pretrig_mean"]), 1)
            dt_model[i] = -slope
            avg_pulse[i] = offset
        return avg_pulse, dt_model

    def filterATS(
        self,
        pulse_col: str = "pulse",
        peak_y_col: str = "ats_y",
        peak_x_col: str = "ats_x",
        f_3db: float = 25e3,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Compute an arrival-time-safe (ATS) optimal filter and apply it.

        Parameters
        ----------
        pulse_col : str, optional
            Which column contains raw data, by default "pulse"
        peak_y_col : str, optional
            Column to contain the optimal filter results, by default "ats_y"
        peak_x_col : str, optional
            Column to contain the ATS filter's estimate of arrival-time/phase, by default "ats_x"
        f_3db : float, optional
            A low-pass filter 3 dB point to apply to the computed filter, by default 25e3
        use_expr : pl.Expr, optional
            An expression to select pulses for averaging, by default pl.lit(True)

        Returns
        -------
        Channel
            This channel with a Filter5LagStep added to the recipe.
        """
        assert self.noise
        mprms = self.good_series("pulse_rms", use_expr).median()
        use = use_expr.and_(np.abs(pl.col("pulse_rms") / mprms - 1.0) < 0.3)
        limit = 4000
        avg_pulse, dt_model = self.compute_ats_model(pulse_col, use, limit)
        filter_maker = FilterMaker(
            signal_model=avg_pulse,
            n_pretrigger=self.n_presamples,
            noise_model=self.noise,
            dt_model=dt_model,
            sample_time_sec=self.frametime_s,
        )
        filter_ats = filter_maker.compute_ats(f_3db=f_3db)
        step = OptimalFilterStep(
            inputs=[pulse_col],
            output=[peak_x_col, peak_y_col],
            good_expr=self.good_expr,
            use_expr=use_expr,
            filter=filter_ats,
            noise_model=self.noise,
            filter_maker=filter_maker,
            transform_raw=self.transform_raw,
        )
        return self.with_step(step)

    def good_df(self, cols: list[str] | pl.Expr = pl.all(), use_expr: pl.Expr = pl.lit(True)) -> pl.DataFrame:
        """Return a Polars DataFrame of the given columns, filtered by good_expr and use_expr."""
        good_df = self.df.lazy().filter(self.good_expr)
        if use_expr is not True:
            good_df = good_df.filter(use_expr)
        return good_df.select(cols).collect()

    def bad_df(self, cols: list[str] | pl.Expr = pl.all(), use_expr: pl.Expr = pl.lit(True)) -> pl.DataFrame:
        """Return a Polars DataFrame of the given columns, filtered by the inverse of good_expr, and use_expr."""
        bad_df = self.df.lazy().filter(self.good_expr.fill_null(False).not_())
        if use_expr is not True:
            bad_df = bad_df.filter(use_expr)
        return bad_df.select(cols).collect()

    def good_serieses(self, cols: list[str], use_expr: pl.Expr = pl.lit(True)) -> list[pl.Series]:
        """Return a list of Polars Series of the given columns, filtered by good_expr and use_expr."""
        df2 = self.good_df(cols, use_expr)
        return [df2[col] for col in cols]

    def driftcorrect(
        self,
        indicator_col: str = "pretrig_mean",
        uncorrected_col: str = "5lagy",
        corrected_col: str | None = None,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Correct for gain drift correlated with the given indicator column."""
        # by defining a seperate learn method that takes ch as an argument,
        # we can move all the code for the step outside of Channel
        step = DriftCorrectStep.learn(
            ch=self,
            indicator_col=indicator_col,
            uncorrected_col=uncorrected_col,
            corrected_col=corrected_col,
            use_expr=use_expr,
        )
        return self.with_step(step)

    def time_drift_correct(
        self,
        time_col: str = "timestamp",
        uncorrected_col: str = "5lagy_dc",
        corrected_col: str = "5lagy_tdc",
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Correct for gain drifing slowly with time."""
        # by defining a seperate learn method that takes ch as an argument,
        # we can move all the code for the step outside of Channel
        step = TimeDriftCorrectStep.learn(
            ch=self, time_col=time_col, uncorrected_col=uncorrected_col, corrected_col=corrected_col, use_expr=use_expr
        )
        return self.with_step(step)

    def linefit(  # noqa: PLR0917
        self,
        line: GenericLineModel | SpectralLine | str | float,
        col: str,
        use_expr: pl.Expr = pl.lit(True),
        has_linear_background: bool = False,
        has_tails: bool = False,
        dlo: float = 50,
        dhi: float = 50,
        binsize: float = 0.5,
        params_update: lmfit.Parameters = lmfit.Parameters(),
    ) -> LineModelResult:
        """Fit a spectral line to the  binned data from the given column, optionally filtering by use_expr."""
        model = mass2.calibration.algorithms.get_model(line, has_linear_background=has_linear_background, has_tails=has_tails)
        pe = model.spect.peak_energy
        _bin_edges = np.arange(pe - dlo, pe + dhi, binsize)
        df_small = self.df.lazy().filter(self.good_expr).filter(use_expr).select(col).collect()
        bin_centers, counts = misc.hist_of_series(df_small[col], _bin_edges)
        params = model.guess(counts, bin_centers=bin_centers, dph_de=1)
        params["dph_de"].set(1.0, vary=False)
        params = params.update(params_update)
        result = model.fit(counts, params, bin_centers=bin_centers, minimum_bins_per_fwhm=3)
        result.set_label_hints(
            binsize=bin_centers[1] - bin_centers[0],
            ds_shortname=self.header.description,
            unit_str="eV",
            attr_str=col,
            states_hint=f"{use_expr=}",
            cut_hint="",
        )
        return result

    def step_summary(self) -> list[tuple[str, float]]:
        """Return a list of (step type name, elapsed time in seconds) for each step in the recipe."""
        return [(type(a).__name__, b) for (a, b) in zip(self.steps, self.steps_elapsed_s)]

    def __hash__(self) -> int:
        """Return a hash based on the object's id."""
        return hash(id(self))

    def __eq__(self, other: object) -> bool:
        """Return True if the other object is the same object (by id)."""
        return id(self) == id(other)

    @classmethod
    def from_ljh(
        cls,
        path: str | Path,
        keep_posix_usec: bool = False,
        transform_raw: Callable | None = None,
        max_pulses: int | None = None,
    ) -> "Channel":
        """Load a Channel from an LJH file."""
        ljh = mass2.LJHFile.open(path, max_pulses=max_pulses)
        df, header_df = ljh.to_polars(keep_posix_usec=keep_posix_usec)
        header = dataclasses.replace(ChannelHeader.from_ljh_header_df(header_df), n_presamples=ljh.npresamples)
        channel = cls(
            df,
            header=header,
            npulses=ljh.npulses,
            subframediv=ljh.subframediv,
            transform_raw=transform_raw,
            pulseframer=ljh,
        )
        return channel

    @classmethod
    def from_off(cls, off: OffFile) -> "Channel":
        """Load a Channel from an OFF file."""
        assert off._mmap is not None
        df = pl.from_numpy(np.asarray(off._mmap))
        df = (
            df
            .select(
                pl
                .from_epoch("unixnano", time_unit="ns")
                .dt.cast_time_unit("us")
                .dt.convert_time_zone(_local_timezone_name)
                .alias("timestamp")
            )
            .with_columns(df)
            .select(pl.exclude("unixnano"))
        )
        df_header = pl.DataFrame(off.header)
        df_header = df_header.with_columns(pl.Series("Filename", [off.filename]))
        header = ChannelHeader(
            f"{os.path.split(off.filename)[1]}",
            off.filename,
            off.header["ChannelNumberMatchingName"],
            off.framePeriodSeconds,
            off._mmap["recordPreSamples"][0],
            off._mmap["recordSamples"][0],
            df_header,
        )
        channel = cls(df, header, off.nRecords, subframediv=off.subframediv)
        return channel

    @classmethod
    def from_numpy(  # noqa: PLR0917
        cls,
        samplerate: float,
        npresamples: int,
        pulse_fname: str | Path,
        noise_fname: str | Path | None = None,
        description: str = "",
        ch_num: int = 0,
        invert_data: bool = False,
        timestamps: bool = True,
        rescale: float = 1.0,
        noise_continuous: bool = False,
    ) -> "Channel":
        """Create a Channel object from a numpy *.npy file representing pulse records.
        Assume shape is (nsamples x npulses). If there are 3 dimensions, as with optical TES data,
        use array[0, :, :] as the pulse data. Because the numpy file is not stored with a header,
        information such as sample rate and # of presamples must be given.

        Parameters
        ----------
        samplerate : float
            Samples per second
        npresamples : int
            How many samples in each record precede the pulse trigger
        pulse_fname : str | Path
            File containing the raw pulse data  (assumes a *.npy file)
        noise_fname : str | Path | None, optional
            File containing the raw noise data, by default None
        description : str, optional
            A description to store with the channel, by default ""
        ch_num : int, optional
            A channel id number, by default 0
        invert_data : bool, optional
            Whether to take the negative of the raw data, by default False
        timestamps : bool, optional
            Whether to generate timestamp guesses, based on file creation time, by default True
        rescale: float, optional
            Multiply the raw data by this value to get reasonable scaling, by default 1.0
        noise_continuous: bool, optional
            Whether the noise records form one continuous stream, by default False

        Returns
        -------
        mass2.Channel
            The Channel created from the numpy file
        """

        def load(fname: str | Path) -> NDArray:
            data = np.load(str(fname))
            if data.ndim == 3:
                data = data[0, :, :]
            assert data.ndim == 2
            if invert_data:
                data = -np.asarray(data, dtype=np.result_type(data, 1.0))
            return data * rescale

        frametime_s = 1 / samplerate
        pdata = load(pulse_fname)
        nsamples, npulses = pdata.shape
        pulse_df = pl.DataFrame({"index": range(npulses)})

        # Numpy files don't contain pulse timestamps. Just assume:
        # a) the records are contiguous in time, and
        # b) the file's creation time = the time of the first record.
        # This is clearly wrong, but it at least gives SOME timestamp values.
        # If you don't like it, set timestamps to False.
        if timestamps:
            us_per_second = 1e6
            ns_per_us = 1000
            initial_time = os.stat(pulse_fname).st_ctime_ns // ns_per_us
            times = initial_time + np.asarray(np.arange(npulses) * int(nsamples * us_per_second / samplerate), dtype=np.int64)
            pulse_df = pulse_df.with_columns(timestamp=times).with_columns(
                timestamp=pl.from_epoch("timestamp", "us").dt.convert_time_zone(_local_timezone_name)
            )

        if noise_fname is None:
            noise_model = None
        else:
            ndata = load(noise_fname)
            _, nnoise = ndata.shape
            noise_df = pl.DataFrame({"index": range(nnoise)})
            noise_header = pl.DataFrame({
                "filename": noise_fname,
                "continuous": noise_continuous,
                "Presamples": npresamples,
            })
            framer = PulseDataFromNumpy(ndata.T)
            nch = mass2.NoiseChannel(noise_df, noise_header, frametime_s, pulseframer=framer)
            noise_model = nch.model_noise(pulse_length=nsamples)

        source = os.path.basename(pulse_fname)
        header = ChannelHeader(
            description, source, ch_num, frametime_s, n_presamples=npresamples, n_samples=nsamples, df=pl.DataFrame()
        )
        framer = PulseDataFromNumpy(pdata.T)
        return cls(pulse_df, header, npulses, noise=noise_model, pulseframer=framer)

    @classmethod
    def from_arrow(  # ruff: ignore[too-many-positional-arguments]
        cls,
        path: str | Path,
        ch_num: int | None = None,
        config_path: str | Path | None = None,
        frametime_s: float | None = None,
        n_presamples: int | None = None,
        n_samples: int | None = None,
        subframediv: int | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
        transform_raw: Callable | None = None,
        max_pulses: int | None = None,
    ) -> "Channel":
        """Load a Channel from an Arrow IPC Feather or Stream file.

        Reads pulse metadata into ``Channel.df`` while attaching an ``ArrowFile``
        ``pulseframer`` to load raw waveforms on demand. Channel header parameters
        are read from ``*_configuration.toml`` (if found or provided) and/or
        explicit keyword arguments.

        Parameters
        ----------
        path : str | Path
            Path to the Arrow IPC Feather or Stream file.
        ch_num : int | None, optional
            Channel number to select from multi-channel files (exact integer match
            on ``chan_col``), or ``None`` for single-channel data, by default ``None``.
        config_path : str | Path | None, optional
            Path to ``*_configuration.toml``. If ``None``, looks for a matching
            ``*_configuration.toml`` file in ``path.parent`` when present, by default ``None``.
        frametime_s : float | None, optional
            Sample/frame period in seconds; overrides ``Timebase`` from config if given.
        n_presamples : int | None, optional
            Number of pretrigger samples; overrides ``Npresamples`` from config if given.
        n_samples : int | None, optional
            Samples per pulse; overrides ``Nsamples`` from config if given.
        subframediv : int | None, optional
            Subframe divisions per frame; overrides ``SubFrameDivisions`` from config if given.
        chan_col : str, optional
            Name of the integer channel column when ``ch_num`` is provided,
            by default ``"channel_number"``.
        pulse_col : str, optional
            Name of the raw pulse waveform column in the Arrow file, by default ``"pulse"``.
        transform_raw : Callable | None, optional
            Optional callable applied to raw pulse arrays when loaded, by default ``None``.
        max_pulses : int | None, optional
            If provided, truncate the channel to at most this many initial pulses,
            by default ``None``.

        Returns
        -------
        Channel
            Constructed ``Channel`` instance backed by an ``ArrowFile`` pulse framer.
        """
        p = Path(path)
        framer = ArrowFile.open(p, chan_num=ch_num, chan_col=chan_col, pulse_col=pulse_col)

        # Read metadata columns without materializing raw pulse waveforms.
        df = framer.lf.drop(pulse_col, strict=False).collect()

        # Resolve configuration from *_configuration.toml if available.
        toml_file: Path | None
        if config_path is not None:
            toml_file = Path(config_path)
        else:
            matches = sorted(p.parent.glob("*_configuration.toml"))
            toml_file = matches[0] if matches else None

        cfg: dict[str, Any] = {}
        if toml_file is not None and toml_file.exists():
            with toml_file.open("rb") as f:
                cfg = tomllib.load(f)

        inferred_ch = misc.str2channum(p)
        if ch_num is not None:
            resolved_ch_num = int(ch_num)
        elif inferred_ch is not None:
            resolved_ch_num = inferred_ch
        elif cfg.get("Channels"):
            resolved_ch_num = int(cfg["Channels"][0])
        else:
            resolved_ch_num = 0
        resolved_frametime_s = float(frametime_s if frametime_s is not None else cfg["Timebase"])
        resolved_n_presamples = int(n_presamples if n_presamples is not None else cfg["Npresamples"])
        resolved_n_samples = int(n_samples if n_samples is not None else cfg["Nsamples"])
        resolved_subframediv = (
            subframediv
            if subframediv is not None
            else (int(cfg["SubFrameDivisions"]) if cfg.get("SubFrameDivisions") is not None else None)
        )

        header_df = pl.DataFrame({k: [v] for k, v in cfg.items()}) if cfg else pl.DataFrame()
        header = ChannelHeader(
            description=p.name,
            data_source=str(p),
            ch_num=resolved_ch_num,
            frametime_s=resolved_frametime_s,
            n_presamples=resolved_n_presamples,
            n_samples=resolved_n_samples,
            df=header_df,
        )

        ch = cls(
            df=df,
            header=header,
            npulses=framer.npulses,
            subframediv=resolved_subframediv,
            transform_raw=transform_raw,
            pulseframer=framer,
        )
        if max_pulses is not None:
            return ch.head(max_pulses)
        return ch

    def with_noise(self, noise_model: NoiseModel) -> "Channel":
        return replace(self, noise=noise_model)

    @classmethod
    def combine_channels(cls, sourcename: str, constituents: dict[str, "Channel"]) -> "Channel":
        """Combine 2 or more channels into 1 (they presumably correspond to one microcalorimeter used
        under different, discrete conditions). Add a new column to the combined channel's dataframe that
        tracks their names (i.e, their keys in the dictionary `constituents`). The constituents must have
        equal `n_samples`, `n_presamples`, and `frametime_s`. Any other incompatibility is used at your own
        risk.

        The first entry in `constituents` will govern the good expression and history of steps. For this reason,
        it is best to combine channel objects before any receipe steps are performed.

        Example:
        ----------
        >>> constituents = {
        ...     "Be": mass2.Channel.from_ljh(pathBe),
        ...     "Fe": mass2.Channel.from_ljh(pathFe),
        ...     "Ge": mass2.Channel.from_ljh(pathGe),
        ...     "Se": mass2.Channel.from_ljh(pathSe),
        ...     "Xe": mass2.Channel.from_ljh(pathXe),
        ... }
        >>> composite = mass2.Channel.combine_channels(sourcename="element", constituents=constituents)

        This will create 5 mass2.Channel objects from 5 separate LJH files, perhaps corresponding to measurements of
        x rays from distinct elemental samples. The `combine_channels` call will generate a new `mass2.Channel`
        holding the data from all 5 objects, plus a new column named "element", which will be one of
        {"Be", "Fe", "Ge", "Se", "Xe"}, according to which LJH file it came from.

        Parameters
        ----------
        sourcename : str
            The name of the new dataframe column that will indicate the separate source of the original data.
        constituents : dict[str, mass2.Channel]
            A dictionary of named `mass2.Channel` objects. Their keys in this dictionary will be the string value
            of the new `sourcename` column in the dataframe of the resulting `Channel`.

        Returns
        -------
        Channel
            A channel formed by combining the dataframes of the values of `constituents`, and assuming the header
            info of the first entry in that dictionary applies to all other entries.
        """
        # We'll copy the header and other non-dataframe stuff from the first constituent.
        combined_chan = next(iter(constituents.values()))
        df = pl.DataFrame()
        framers: list[PulseDataFramer | None] = []
        sources: list[str | None] = []
        for k, ch in constituents.items():
            assert ch.frametime_s == combined_chan.frametime_s
            assert ch.n_presamples == combined_chan.n_presamples
            assert ch.n_samples == combined_chan.n_samples
            df = df.vstack(ch.df.with_columns(pl.lit(k).alias(sourcename)))
            framers.append(ch.pulseframer)
            sources.extend(ch.header.leaf_data_sources())
        combined_pulseframer = mass2.core.misc.concat_pulseframers(framers)
        header = replace(combined_chan.header, data_source=None, pulse_data_sources=tuple(sources))
        return replace(combined_chan, header=header, df=df, npulses=len(df), pulseframer=combined_pulseframer)

    def with_experiment_state_df(self, df_es: pl.DataFrame, force_timestamp_monotonic: bool = False) -> "Channel":
        """Add experiment states from an existing dataframe"""
        existing = (set(df_es.columns) - {"timestamp"}) & set(self.df.columns)
        if existing:
            raise ValueError(f"experiment state columns {sorted(existing)} already exist")

        # Make sure experiment state dataframe and self.df agree on time zones. If not, convert the former.
        times = df_es["timestamp"]
        expt_state_time_type = times.dtype
        self_time_type = self.df["timestamp"].dtype
        assert isinstance(expt_state_time_type, Datetime)
        assert isinstance(self_time_type, Datetime)
        desired_time_zone = self_time_type.time_zone
        if desired_time_zone is None:
            if expt_state_time_type.time_zone is not None:
                times = times.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
                df_es = df_es.with_columns(timestamp=times)
        elif expt_state_time_type.time_zone != desired_time_zone:
            times = times.dt.convert_time_zone(desired_time_zone)
            df_es = df_es.with_columns(timestamp=times)
        df_es = df_es.with_columns(pl.col("timestamp").dt.cast_time_unit(self_time_type.time_unit))

        if force_timestamp_monotonic:
            df = self.df.with_columns(pl.col("timestamp").cum_max())
            df2 = df.join_asof(df_es, on="timestamp", strategy="backward")
        else:
            df = self.df.with_row_index("_record").sort("timestamp")
            df2 = df.join_asof(df_es, on="timestamp", strategy="backward").sort("_record").drop("_record")
        return self.with_replacement_df(df2)

    def with_external_trigger_df(self, df_ext: pl.DataFrame, output_control: ExtTriggerControl) -> "Channel":
        """Add external trigger times from an existing dataframe"""
        df = self.df
        _subframediv = self.subframediv
        if _subframediv is None:
            raise ValueError(f"channel {self.header.ch_num} has unknown subframe divisions")

        # Expect "subframecount" will be in the dataframe for LJH 2.2 files, but have to add it for OFF files:
        if "subframecount" not in df:
            df = self.df.with_columns(subframecount=pl.col("framecount") * _subframediv)

        assert output_control.require_last or output_control.require_next
        subframe_time_ms = self.frametime_s * 1000.0 / _subframediv
        df_ext = df_ext.with_columns(pl.col("subframecount").cast(pl.Int64))

        df_subframe = df.select("subframecount").with_row_index("_record").sort("subframecount")
        if output_control.require_last:
            df_subframe = df_subframe.join_asof(
                df_ext, on="subframecount", strategy="backward", coalesce=False, suffix="_prev_ext_trig"
            )
            delta = pl.col("subframecount").cast(pl.Int64) - pl.col("subframecount_prev_ext_trig")
            df_subframe = df_subframe.with_columns(dsf_last_ext_trig=delta)
        if output_control.require_next:
            df_subframe = df_subframe.join_asof(
                df_ext, on="subframecount", strategy="forward", coalesce=False, suffix="_next_ext_trig"
            )
            delta = pl.col("subframecount_next_ext_trig") - pl.col("subframecount").cast(pl.Int64)
            df_subframe = df_subframe.with_columns(dsf_next_ext_trig=delta)

        if output_control.ms_last_trig:
            df_subframe = df_subframe.with_columns(ms_last_ext_trig=(pl.col("dsf_last_ext_trig") * subframe_time_ms))
        if output_control.ms_next_trig:
            df_subframe = df_subframe.with_columns(ms_next_ext_trig=(pl.col("dsf_next_ext_trig") * subframe_time_ms))
        if output_control.ms_nearest_trig:
            df_subframe = df_subframe.with_columns(
                pl
                .when((pl.col("dsf_last_ext_trig") < pl.col("dsf_next_ext_trig")) | pl.col("dsf_next_ext_trig").is_null())
                .then(pl.col("dsf_last_ext_trig") * subframe_time_ms)
                .otherwise(-pl.col("dsf_next_ext_trig") * subframe_time_ms)
                .alias("ms_nearest_ext_trig")
            )

        # Drop columns that the user doesn't want
        if not output_control.absolute_sfs:
            df_subframe = df_subframe.drop("subframecount_prev_ext_trig", "subframecount_next_ext_trig", strict=False)
        if not output_control.sf_last_trig:
            df_subframe = df_subframe.drop("dsf_last_ext_trig", strict=False)
        if not output_control.sf_next_trig:
            df_subframe = df_subframe.drop("dsf_next_ext_trig", strict=False)

        df_subframe = df_subframe.sort("_record").drop("_record")
        existing = (set(df_subframe.columns) - {"subframecount"}) & set(self.df.columns)
        if existing:
            raise ValueError(f"external trigger columns {sorted(existing)} already exist")
        df2 = self.df.with_columns(df_subframe)
        return self.with_replacement_df(df2)

    def with_replacement_df(self, df2: pl.DataFrame) -> "Channel":
        """Replace the dataframe with a new one, keeping all other attributes the same."""
        return dataclasses.replace(self, df=df2, npulses=len(df2))

    def drop(self, *args: str) -> "Channel":
        "Return a Channel, after dropping one or more columns from the dataframe, by name"
        df = self.df.drop(*args)
        return self.with_replacement_df(df)

    def with_columns(self, *exprs: pl.Expr | Iterable[pl.Expr] | pl.DataFrame, **named_exprs: pl.Expr) -> "Channel":
        """Append expressions from *exprs or **named_exprs to the existing dataframe, preserving all other attributes.

        Possible uses include:
        1. ch.with_columns(pl.col("oldcolumn").sqrt().alias("newsqrt"), ... )
        2. ch.with_columns(newsqrt=pl.col("oldcolumn").sqrt())
        3. Two steps: construct a pl.DataFrame from a dict first
            df = {"newsqrt": pl.col("oldcolumn").sqrt()}
            ch.with_columns(df)
        """
        enhanced_df = self.df.with_columns(*exprs, **named_exprs)
        return self.with_replacement_df(enhanced_df)

    def multifit_quadratic_gain_cal(
        self,
        multifit: MultiFit,
        previous_cal_step_index: int,
        calibrated_col: str,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Fit multiple spectral lines, to create a quadratic gain calibration."""
        step = MultiFitQuadraticGainStep.learn(
            self,
            multifit_spec=multifit,
            previous_cal_step_index=previous_cal_step_index,
            calibrated_col=calibrated_col,
            use_expr=use_expr,
        )
        return self.with_step(step)

    def multifit_mass_cal(
        self,
        multifit: MultiFit,
        previous_cal_step_index: int,
        calibrated_col: str,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Fit multiple spectral lines, to create a Mass1-style gain calibration."""
        step = MultiFitMassCalibrationStep.learn(
            self,
            multifit_spec=multifit,
            previous_cal_step_index=previous_cal_step_index,
            calibrated_col=calibrated_col,
            use_expr=use_expr,
        )
        return self.with_step(step)

    def concat_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> "Channel":
        """Concat the given dataframe to the existing dataframe, keeping all other attributes the same.
        If the new frame `df` has a history and/or steps, those will be lost.

        Parameters
        ----------
        df : pl.DataFrame
            Rows to append after this channel's existing rows.
        pulseframer : PulseDataFramer | None, optional
            A source of raw pulses for the rows of `df`, by default None. When given (and this channel
            already has a `pulseframer`), the result's `pulseframer` serves raw pulses from both sources,
            in order. If omitted, the result's `pulseframer` is None, since raw pulses for the appended
            rows would otherwise be unavailable.
        """
        combined_df = mass2.core.misc.concat_dfs_with_concat_state(self.df, df)
        combined_pulseframer = mass2.core.misc.concat_pulseframers([self.pulseframer, pulseframer])
        sources = self.header.leaf_data_sources() + (None,)
        header = replace(self.header, data_source=None, pulse_data_sources=sources)
        ch2 = Channel(
            combined_df,
            header,
            len(combined_df),
            subframediv=self.subframediv,
            noise=self.noise,
            good_expr=self.good_expr,
            transform_raw=self.transform_raw,
            pulseframer=combined_pulseframer,
        )
        # we won't copy over df_history and steps. I don't think you should use this when those are filled in?
        return ch2

    def concat_ch(self, ch: "Channel") -> "Channel":
        """Concat the given channel's dataframe (and raw-pulse source) to this one's, keeping all other
        attributes the same. If the new channel `ch` has a history and/or steps, those will be lost"""
        assert ch.frametime_s == self.frametime_s
        assert ch.n_presamples == self.n_presamples
        assert ch.n_samples == self.n_samples
        result = self.concat_df(ch.df, pulseframer=ch.pulseframer)
        sources = self.header.leaf_data_sources() + ch.header.leaf_data_sources()
        header = replace(result.header, data_source=None, pulse_data_sources=sources)
        return replace(result, header=header)

    def phase_correct_mass_specific_lines(
        self,
        indicator_col: str,
        uncorrected_col: str,
        line_names: Iterable[str | float],
        previous_cal_step_index: int,
        corrected_col: str | None = None,
        use_expr: pl.Expr = pl.lit(True),
    ) -> "Channel":
        """Apply phase correction to the given uncorrected column, where specific lines are used to judge the correction."""
        if corrected_col is None:
            corrected_col = uncorrected_col + "_pc"
        step = mass2.core.phase_correct_steps.phase_correct_mass_specific_lines(
            self,
            indicator_col,
            uncorrected_col,
            corrected_col,
            previous_cal_step_index,
            line_names,
            use_expr,
        )
        return self.with_step(step)

    def as_bad(self, error_type: type | None, error_msg: str, backtrace: str | None) -> "BadChannel":
        """Return a BadChannel object, which wraps this Channel and includes error information."""
        return BadChannel(self, error_type, error_msg, backtrace)

    def save_recipes(self, filename: str) -> dict[int, Recipe]:
        """Save the recipe steps to a pickle file, keyed by channel number."""
        steps = {self.ch_num: self.steps}
        safe_dill.dump_signed(steps, filename)
        return steps

    def plot_summaries(self, use_expr_in: pl.Expr | None = None, downsample: int | None = None, log: bool = False) -> None:
        """Plot a summary of the data set, including time series and histograms of key pulse properties.

        Parameters
        ----------
        use_expr_in: pl.Expr | None, optional
            A polars expression to determine valid pulses, by default None. If None, use `self.good_expr`
        downsample: int | None, optional
            Plot only every one of `downsample` pulses in the scatter plots, by default None.
            If None, choose the smallest value so that no more than 10000 points appear
        log: bool, optional
            Whether to make the histograms have a logarithmic y-scale, by default False.
        """
        plt.figure()
        use_expr = self.good_expr if use_expr_in is None else use_expr_in

        if downsample is None:
            downsample = -(-self.npulses // 10000)
        downsample = max(downsample, 1)

        df = self.df.lazy().gather_every(downsample)
        df = df.with_columns(
            ((pl.col("peak_index").cast(pl.Int64) - self.n_presamples) * (1e6 * self.frametime_s)).alias("peak_time_µs"),
            (pl.col("rise_time") * 1e6).alias("rise_time_µs"),
        )

        tpi_microsec = df.filter(self.good_expr).select("peak_time_µs").median().collect().item()
        plottables = (
            ("pulse_rms", "Pulse RMS", "#dd00ff", None),
            ("pulse_average", "Pulse Avg", "purple", None),
            ("peak_value", "Peak value", "blue", None),
            ("pretrig_rms", "Pretrig RMS", "green", (0, 4000)),
            ("pretrig_mean", "Pretrig Mean", "#00ff26", None),
            ("postpeak_deriv", "Max PostPk deriv", "gold", (0, 200)),
            ("rise_time_µs", "Rise time (µs)", "orange", (-0.3 * tpi_microsec, 2 * tpi_microsec)),
            ("peak_time_µs", "Peak time (µs)", "red", (-0.3 * tpi_microsec, 2 * tpi_microsec)),
        )

        existing_columns = df.collect_schema().names()
        preserve = [p[0] for p in plottables if p[0] in existing_columns]
        preserve.append("timestamp")
        df2 = df.filter(use_expr).select(preserve).collect()

        # Plot timeseries relative to 0 = the last 00 UT during or before the run.
        timestamp = df2["timestamp"].to_numpy()
        last_midnight = timestamp[-1].astype("datetime64[D]")
        hour_rel = (timestamp - last_midnight).astype(float) / 3600e6

        for i, (column_name, label, color, limits) in enumerate(plottables):
            if column_name not in df2:
                continue
            y = df2[column_name].to_numpy()

            # Time series scatter plots (left-hand panels)
            plt.subplot(len(plottables), 2, 1 + i * 2)
            plt.ylabel(label)
            plt.plot(hour_rel, y, ".", ms=1, color=color)
            if i == len(plottables) - 1:
                plt.xlabel("Time since last UT midnight (hours)")

            # Histogram (right-hand panels)
            plt.subplot(len(plottables), 2, 2 + i * 2)
            contents, _, _ = plt.hist(y, 200, range=limits, log=log, histtype="stepfilled", fc=color, alpha=0.5)
            if log:
                plt.ylim(ymin=np.min(contents))
            if i == 0:
                print(f"Plotting {len(y)} out of {self.npulses} data points")

    def fit_pulse(self, index: int = 0, col: str = "pulse", verbose: bool = True) -> LineModelResult:
        """Fit a single pulse to a 2-exponential-with-tail model, returning the fit result."""
        assert self.pulseframer is not None
        self.pulseframer.check_rows(len(self.df))
        pulse = self.pulseframer.load_raw_pulses([index])[col].to_numpy()
        if self.transform_raw is not None:
            pulse = self.transform_raw(pulse)
        pulse = pulse[0]
        result = mass2.core.pulse_algorithms.fit_pulse_2exp_with_tail(pulse, npre=self.n_presamples, dt=self.frametime_s)
        if verbose:
            print(f"ch={self}")
            print(f"pulse index={index}")
            print(result.fit_report())
        return result

    def __getstate__(self) -> dict[str, Any]:
        """Define what gets pickled (ignore the live mmap in self.pulseframer)."""
        state = self.__dict__.copy()
        state.pop("pulseframer", None)
        return state


@dataclass(frozen=True)
class BadChannel:
    """A wrapper around Channel that includes error information."""

    ch: Channel
    error_type: type | None
    error_msg: str
    backtrace: str | None
