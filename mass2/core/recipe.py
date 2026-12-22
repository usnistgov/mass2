"""
Define RecipeStep and Recipe classes for processing pulse data in a sequence of steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
from dataclasses import dataclass
from typing import Any, overload
from collections.abc import Iterable, Callable, Sequence
import polars as pl
import numpy as np
import pylab as plt
from . import pulse_algorithms
from .misc import PulseDataFramer, extract_column_names_from_polars_expr


@dataclass(frozen=True)
class RecipeStep(ABC):
    """Represent one step in a data processing recipe.

    A step has inputs, outputs, and a calculation method. It also has a good_expr and use_expr that
    can be used to filter the data before processing.

    This is an abstract base class, subclasses should implement calc_from_df and dbg_plot.
    """

    inputs: list[str]
    output: list[str]
    good_expr: pl.Expr
    use_expr: pl.Expr

    @property
    def name(self) -> str:
        """The name of this step, usually the class name."""
        return str(type(self))

    @property
    def description(self) -> str:
        """A short description of this step, including its inputs and outputs."""
        return f"{type(self).__name__} inputs={self.inputs} outputs={self.output}"

    @abstractmethod
    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calculate the outputs from the inputs in the given DataFrame, returning a new DataFrame.
        A RecipeStep that needs access to raw data, like optimal filtering or SummarizeData, will
        use its non-trivial `PulseDataFramer` argument. But steps that work only on analyzed data, like
        drift correction, will supply `pulseframer=None`."""
        # A simplest possible implementation would be something like:
        # return df.filter(self.good_expr)
        pass

    def dbg_plot(self, df_after: pl.DataFrame, **kwargs: Any) -> plt.Axes:
        """Generate a diagnostic plot of the results after this step."""
        # this is a no-op, subclasses can override this to plot something
        plt.figure()
        plt.text(0.0, 0.5, f"No plot defined for: {self.description}")
        return plt.gca()

    def drop_debug(self) -> RecipeStep:
        "Return self, or a copy of it with debug information removed"
        return self


@dataclass(frozen=True)
class PretrigMeanJumpFixStep(RecipeStep):
    """A step to fix jumps in the pretrigger mean by unwrapping the phase angle, a periodic quantity

    self.inputs name the following fields in the input pl.Dataframe:
        [0] The pretrigger mean field that needs to have flux jumps removed.
        [1] Any field that indicates strict time-ordering, generally "subframecount".
    """

    period: float  # Periodicity to be removed, typically 4096 or other power of 2.

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calculate the jump-corrected pretrigger mean and return a new DataFrame.

        Thanks to fixing [issue 166](https://github.com/usnistgov/mass2/issues/166),
        this will work whether or not the dataframe is already in time order.
        """
        ptmean_name, orderingfield_name = self.inputs
        ptm1 = df[ptmean_name].to_numpy()

        # Use the second column named in self.inputs as a strict time-ordering column.
        # Generally this will prove to be already in order. But if it isn't, reorder the
        # pretrigger means, apply the unwrap algorithm, and then restore the original ordering.
        timeorder = df[orderingfield_name].to_numpy()
        already_in_timeorder = np.all(timeorder[1:] >= timeorder[:-1])
        if already_in_timeorder:
            ptm2 = np.unwrap(ptm1 % self.period, period=self.period)
        else:
            sort_idx = timeorder.argsort()
            ptm1 = ptm1[sort_idx]
            ptm2 = np.unwrap(ptm1 % self.period, period=self.period)
            # The following is an O(N) algorithm,
            # whereas restore_idx = np.argsort(sort_idx) would work, but it takes O(N log N)
            restore_idx = np.empty_like(sort_idx)
            restore_idx[sort_idx] = np.arange(len(sort_idx))
            ptm2 = ptm2[restore_idx]
        df2 = pl.DataFrame({self.output[0]: ptm2}).with_columns(df)
        return df2

    def dbg_plot(self, df_after: pl.DataFrame, **kwargs: Any) -> plt.Axes:
        """Make a diagnostic plot of the pretrigger mean before and after the jump fix."""
        plt.figure()
        plt.plot(df_after["timestamp"], df_after[self.inputs[0]], ".", label=self.inputs[0], **kwargs)
        plt.plot(df_after["timestamp"], df_after[self.output[0]], ".", label=self.output[0], **kwargs)
        plt.legend()
        plt.xlabel("timestamp")
        plt.ylabel("pretrig mean")
        return plt.gca()


@dataclass(frozen=True)
class SummarizeStep(RecipeStep):
    """Summarize raw pulse data into summary statistics using numba-accelerated code."""

    frametime_s: float
    peak_index: int
    pretrigger_ignore_samples: int
    n_presamples: int
    transform_raw: Callable | None = None
    preserve_dastard_summaries: bool = True

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calculate the summary statistics and return a new DataFrame."""
        assert pulseframer is not None
        pulseframer.check_rows(len(df))
        rawcol = self.inputs[0]
        summaries = []
        for raw_df in pulseframer.iterate_raw_pulses(chunksize=4096):
            raw = raw_df[rawcol].to_numpy()
            if self.transform_raw is not None:
                raw = self.transform_raw(raw)

            s = pl.from_numpy(
                pulse_algorithms.summarize_data_numba(
                    raw,
                    self.frametime_s,
                    peak_samplenumber=self.peak_index,
                    pretrigger_ignore_samples=self.pretrigger_ignore_samples,
                    nPresamples=self.n_presamples,
                )
            )
            summaries.append(s)

        df2 = pl.concat(summaries)
        shared_columns = set(df.columns) & set(df2.columns)
        if len(shared_columns) > 0:
            if self.preserve_dastard_summaries:
                df2 = df2.drop(shared_columns)
            else:
                df = df.drop(shared_columns)
        return df2.with_columns(df)


@dataclass(frozen=True)
class ChangeTimeZoneStep(RecipeStep):
    """Replace all polars `Datetime` type series in the dataframe with ones using the given time zone.

    Alternatively, replace only the columns named in `inputs` if not an empty collection.

    Usage:
    >>> ctzstep = mass2.core.ChangeTimeZoneStep.new("America/Chicago")
    >>> ch2 = ch.with_step(ctzstep)
    """

    new_time_zone: str

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        "Change timezones for all `Datetime`-type series in `df`"

        # When there are no fields listed in self.inputs, convert all `pl.Datetime`-type columns
        if len(self.inputs) == 0:
            return df.with_columns(pl.col(pl.Datetime).dt.convert_time_zone(self.new_time_zone))

        def change_zone(col_name: str) -> pl.Expr:
            return pl.col(col_name).dt.convert_time_zone(self.new_time_zone)

        return df.with_columns([change_zone(col_name) for col_name in self.inputs])

    @classmethod
    def new(cls, new_time_zone: str, inputs: list[str] = []) -> ChangeTimeZoneStep:
        """Create a ChangeTimeZoneStep

        Parameters
        ----------
        new_time_zone : str
            The time zone to change to
        inputs : list[str], optional
            the dataframe columns to change, by default [], which means all the columns of type Datetime

        Returns
        -------
        ChangeTimeZoneStep
            A RecipeStep for changing time zones.
        """
        return cls(
            inputs=inputs,
            output=[],
            good_expr=pl.lit(True),
            use_expr=pl.lit(True),
            new_time_zone=new_time_zone,
        )


@dataclass(frozen=True)
class ColumnAsNumpyMapStep(RecipeStep):
    """
    This step is meant for interactive exploration, it takes a column and applies a function to it,
    and makes a new column with the result. It makes it easy to test functions on a column without
    having to write a whole new step class,
    while maintaining the benefit of being able to use the step in a Recipe chain, like replaying steps
    on another channel.

    example usage:
    >>> def my_function(x):
    ...     return x * 2
    >>> step = ColumnAsNumpyMapStep(inputs=["my_column"], output=["my_new_column"], f=my_function)
    >>> ch2 = ch.with_step(step)
    """

    f: Callable[[np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        """Check that inputs and outputs are valid (single column each) and that `f` is a callable object."""
        assert len(self.inputs) == 1, "ColumnMapStep expects exactly one input"
        assert len(self.output) == 1, "ColumnMapStep expects exactly one output"
        if not callable(self.f):
            raise ValueError(f"f must be a callable, got {self.f}")

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calculate the new column by applying `f` to the input column, returning a new DataFrame."""
        output_col = self.output[0]
        output_segments = []
        slices = df.select(self.inputs).iter_slices() if df[self.inputs[0]].dtype.base_type() is pl.Array else [df.select(self.inputs)]
        for df_iter in slices:
            series1 = df_iter[self.inputs[0]]
            # Have to apply the function differently when series elements are arrays vs scalars
            if series1.dtype.base_type() is pl.Array:
                output_numpy = np.array([self.f(v.to_numpy()) for v in series1])
            else:
                output_numpy = self.f(series1.to_numpy())
            this_output_segment = pl.Series(output_col, output_numpy)
            output_segments.append(this_output_segment)

        combined = pl.concat(output_segments)
        # Put into a DataFrame with one column
        df2 = pl.DataFrame({output_col: combined}).with_columns(df)
        return df2


@dataclass(frozen=True)
class CategorizeStep(RecipeStep):
    """A step to categorize pulses into discrete categories based on conditions given in a dictionary mapping
    category names to polars expressions. The first condition must be True, to be used as a fallback."""

    category_condition_dict: dict[str, pl.Expr]

    def __post_init__(self) -> None:
        """Verify that the first condition is always True."""
        err_msg = "The first condition must be True, to be used as a fallback"
        first_condition = next(iter(self.category_condition_dict.values()))
        assert first_condition is True or first_condition.meta.eq(pl.lit(True)), err_msg

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calculate the category for each pulse and return a new DataFrame with a column for the category names."""
        output_col = self.output[0]

        def categorize_df(df: pl.DataFrame, category_condition_dict: dict[str, pl.Expr], output_col: str) -> pl.DataFrame:
            """returns a series showing which category each pulse is in
            pulses will be assigned to the last category for which the condition evaluates to True"""
            categories = list(category_condition_dict.keys())
            dtype = pl.Enum(categories)

            # 1. Reverse items to have "last match overwrites" logic, because polars when-then uses first-match logic
            reversed_items = list(category_condition_dict.items())[::-1]
            first_cat, first_cond_expr = reversed_items[0]

            # 2. Build the when/then chain dynamically
            expr: Any = None
            for cat_str, cond_expr in reversed_items:
                cond = pl.lit(True) if cond_expr is True else cond_expr.fill_null(False)

                if expr is None:
                    expr = pl.when(cond).then(pl.lit(cat_str))
                else:
                    expr = expr.when(cond).then(pl.lit(cat_str))

            # 3. Default unmatched rows to 0 (the first category)
            final_expr = expr.otherwise(pl.lit(categories[0]))

            # 4. Execute the entire mapping and cast to Enum in a single Rust multi-threaded pass
            return df.with_columns(final_expr.cast(dtype).alias(output_col))

        return categorize_df(df, self.category_condition_dict, output_col).with_columns(df)


@dataclass(frozen=True)
class SelectStep(RecipeStep):
    """
    This step is meant for interactive exploration, it's basically like the df.select() method, but it's saved as a step.
    """

    col_expr_dict: dict[str, pl.Expr]

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Select the given columns and return a new DataFrame."""
        df2 = df.with_columns(**self.col_expr_dict)
        return df2


def _exprs_in(value: Any) -> list[pl.Expr]:
    """Return the polars expressions held directly by a step field (an expression or a dict of them)."""
    if isinstance(value, pl.Expr):
        return [value]
    if isinstance(value, dict):
        return [v for v in value.values() if isinstance(v, pl.Expr)]
    return []


@dataclass(frozen=True)
class Recipe(Sequence[RecipeStep]):
    """A sequence of RecipeStep objects to be applied in order to a DataFrame."""

    steps: list[RecipeStep]

    # TODO: leaves many optimizations on the table, but is very simple
    # 1. we could calculate filt_value_5lag and filt_phase_5lag at the same time
    # 2. we could calculate intermediate quantities optionally and not materialize all of them

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        "return a dataframe with all the newly calculated info"
        for step in self.steps:
            df = step.calc_from_df(df, pulseframer)
        return df

    @classmethod
    def new_empty(cls) -> Recipe:
        """Create a new empty Recipe."""
        return cls([])

    @overload
    def __getitem__(self, key: int) -> RecipeStep:
        """Return the step at a given index."""
        ...

    @overload
    def __getitem__(self, key: slice) -> Sequence[RecipeStep]:
        """Return the steps at a given slice of indices."""
        ...

    def __getitem__(self, key: int | slice) -> RecipeStep | Sequence[RecipeStep]:
        """Return the step at the given index, or the steps at a slice of steps."""
        return self.steps[key]

    def __len__(self) -> int:
        """Return the number of steps in the recipe."""
        return len(self.steps)

    def with_step(self, step: RecipeStep) -> Recipe:
        """Create a new Recipe with the given step added to the end."""
        # return a new Recipe with the step added, no mutation!
        return Recipe(self.steps + [step])

    def trim_dead_ends(self, required_fields: Iterable[str] | str | None, drop_debug: bool = True) -> Recipe:
        """Create a new Recipe object with all dead-end steps (and optionally also debug info) removed.

        The purpose is to replace the fully useful interactive Recipe with a trimmed-down object that can
        repeat the current steps as a "recipe" without having the extra information from which the recipe
        was first created. In one test, this method reduced the pickle file's size from 3.4 MB per channel
        to 30 kB per channel, or a 112x size reduction (with `drop_debug=True`).

        Dead-end steps are defined as any step that can be omitted without affecting the ability to
        compute any of the fields given in `required_fields`. The result of this method is to return
        a Recipe where any step is remove if it does not contribute to computing any of the `required_fields`
        (i.e., if it is a dead end).

        Examples of a dead end are typically steps used to prepare a tentative, intermediate calibration function.

        Parameters
        ----------
        required_fields : Iterable[str] | str | None
            Steps will be preserved if any of their outputs are among `required_fields`, or if their outputs are
            found recursively among the inputs to (or the columns used in the `good_expr` of) any such steps.
            Steps without outputs (they modify existing columns in place) are always preserved.
            If a string, treat as a list of that one string.
            If None, preserve all steps.

        drop_debug : bool
            Whether to run `step.drop_debug()` to remove debugging information from the preserved steps.

        Returns
        -------
        Recipe
            A copy of `self`, except that any steps not required to compute any of `required_fields` are omitted.
        """
        if isinstance(required_fields, str):
            required_fields = [required_fields]

        nsteps = len(self)
        required = np.zeros(nsteps, dtype=bool)

        # The easiest approach is to traverse the steps from last to first to build our list of required
        # fields, because necessarily no later step can produce the inputs needed by an earlier step.
        if required_fields is None:
            required[:] = True
        else:
            all_fields_out: set[str] = set(required_fields)
            keep_all_earlier = False
            for istep in range(nsteps - 1, -1, -1):
                step = self[istep]
                if keep_all_earlier or not step.output or any(field in all_fields_out for field in step.output):
                    required[istep] = True
                    all_fields_out.update(step.inputs)
                    good_expr_names = extract_column_names_from_polars_expr(step.good_expr)
                    all_fields_out.update(good_expr_names)
                    if not good_expr_names and not step.good_expr.meta.is_literal():
                        keep_all_earlier = True
                    step_exprs = [e for f in dataclasses.fields(step) for e in _exprs_in(getattr(step, f.name))]
                    if any(e.meta.has_multiple_outputs() for e in step_exprs):
                        keep_all_earlier = True

        if required_fields is not None and not np.any(required):
            # If this error ever because a problem, where user _acutally_ wants an empty series of steps
            # to be a non-err, then add argument `error_on_empty_output=True` to this method.
            raise ValueError("trim_dead_ends found no steps to be preserved")

        steps = []
        for i in range(nsteps):
            if required[i]:
                if drop_debug:
                    steps.append(self[i].drop_debug())
                else:
                    steps.append(self[i])
        return Recipe(steps)

    def trim_debug_info(self) -> Recipe:
        """Create a new Recipe object with all debug info removed from each step, but no steps removed.

        The following are exactly equivalent:
        >>> recipe2 = recipe.trim_debug_info()
        >>> recipe2 = recipe.trim_dead_ends(required_fields=None, drop_debug=True)

        Returns
        -------
        Recipe
            A copy of `self`, except that `drop_debug()` is called to replace each step with a less-baggage
            version of that step.
        """
        slim_steps = []
        for step in self:
            slim_steps.append(step.drop_debug())
        return Recipe(slim_steps)
