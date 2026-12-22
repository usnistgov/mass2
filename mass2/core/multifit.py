"""
Tools for fitting multiple spectral lines in a single pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import dataclasses
from typing import TypeVar, Protocol, Any, TYPE_CHECKING
from numpy.typing import NDArray, ArrayLike
from collections.abc import Sequence, Callable
import lmfit
import copy
import math
import numpy as np
import polars as pl
import pylab as plt

from ..calibration.algorithms import get_model
from ..calibration.energy_calibration import Curvetypes, EnergyCalibration, EnergyCalibrationMaker
from ..calibration.fluorescence_lines import SpectralLine
from ..calibration.line_models import GenericLineModel, LineModelResult
from .recipe import RecipeStep
from .misc import alwaysTrue, PulseDataFramer

if TYPE_CHECKING:
    from .channel import Channel
import mass2


class _HasEnergy2Ph(Protocol):
    inputs: Sequence[str]
    output: Sequence[str]

    def energy2ph(self, energy: Any) -> Any: ...


T = TypeVar("T")


def handle_none(val: T | None, default: T) -> T:
    "If val is None, return a copy of default, else return val."
    if val is None:
        return copy.copy(default)
    return val


@dataclass(frozen=True)
class FitSpec:
    """Specification of a single line fit within a MultiFit."""

    model: GenericLineModel
    bin_edges: np.ndarray
    use_expr: pl.Expr
    params_update: lmfit.parameter.Parameters

    def params(self, bin_centers: NDArray, counts: NDArray) -> lmfit.Parameters:
        """Return a reasonable guess at the parameters given the spectrum to be fit."""
        params = self.model.make_params()
        params = self.model.guess(counts, bin_centers=bin_centers, dph_de=1)
        params[self.model.prefix + "dph_de"].set(1.0, vary=False)
        params = params.update(self.params_update)
        return params

    def fit_series_without_use_expr(self, series: pl.Series) -> LineModelResult:
        """Fit the given Series without applying a use_expr filter."""
        bin_centers, counts = mass2.misc.hist_of_series(series, self.bin_edges)
        params = self.params(bin_centers, counts)
        bin_centers, bin_size = mass2.misc.midpoints_and_step_size(self.bin_edges)
        result = self.model.fit(counts, params, bin_centers=bin_centers)
        result.set_label_hints(
            binsize=bin_size,
            ds_shortname="??",
            unit_str="eV",
            attr_str=series.name,
            states_hint=f"{self.use_expr}",
            cut_hint="",
        )
        return result

    def fit_df(self, df: pl.DataFrame, col: str, good_expr: pl.Expr) -> LineModelResult:
        """Fit the given DataFrame column `col` after applying good_expr and use_expr filters."""
        series = mass2.misc.good_series(df, col, good_expr, use_expr=self.use_expr)
        return self.fit_series_without_use_expr(series)

    def fit_ch(self, ch: Channel, col: str) -> LineModelResult:
        """Fit the given Channel's DataFrame column `col` after applying the Channel's good_expr and
        this FitSpec's use_expr filters."""
        return self.fit_df(ch.df, col, ch.good_expr)


@dataclass(frozen=True)
class MultiFit:
    """Specification of multiple emission-line fits to be done in one pass."""

    default_fit_width: float = 50
    default_bin_size: float = 0.5
    default_use_expr: pl.Expr = field(default_factory=alwaysTrue)
    default_params_update: lmfit.Parameters = field(default_factory=lmfit.Parameters)
    fitspecs: list[FitSpec] = field(default_factory=list)
    results: list | None = None
    max_fractional_shift: float = 0.02

    def with_line(
        self,
        line: GenericLineModel | SpectralLine | str | float,
        dlo: float | None = None,
        dhi: float | None = None,
        bin_size: float | None = None,
        use_expr: pl.Expr | None = None,
        params_update: lmfit.Parameters | None = None,
    ) -> MultiFit:
        """Return a copy of this MultiFit with an additional FitSpec for the given line."""
        model = line if isinstance(line, GenericLineModel) else get_model(line)
        peak_energy = model.spect.peak_energy
        dlo = handle_none(dlo, self.default_fit_width / 2)
        dhi = handle_none(dhi, self.default_fit_width / 2)
        bin_size = handle_none(bin_size, self.default_bin_size)
        params_update = handle_none(params_update, self.default_params_update)
        use_expr = handle_none(use_expr, self.default_use_expr)
        bin_edges = np.arange(-dlo, dhi + bin_size, bin_size) + peak_energy
        fitspec = FitSpec(model, bin_edges, use_expr, params_update)
        return self.with_fitspec(fitspec)

    def with_fitspec(self, fitspec: FitSpec) -> MultiFit:
        """Return a copy of this MultiFit with a new FitSpec added."""
        # make sure they're always sorted by energy
        newfitspecs = sorted(self.fitspecs + [fitspec], key=lambda x: x.model.spect.peak_energy)
        return dataclasses.replace(self, fitspecs=newfitspecs)

    def with_results(self, results: list) -> MultiFit:
        """Return a copy of this MultiFit with the given results added."""
        return dataclasses.replace(self, results=results)

    def results_params_as_df(self) -> pl.DataFrame:
        """Return a DataFrame made from the fit parameters from the results."""
        assert self.results is not None
        param_names = list(dict.fromkeys(k.removeprefix(r.model.prefix) for r in self.results for k in r.params))
        d: dict[str, list] = {}
        d["line"] = [fitspec.model.spect.shortname for fitspec in self.fitspecs]
        d["peak_energy_ref"] = [fitspec.model.spect.peak_energy for fitspec in self.fitspecs]
        d["peak_energy_ref_err"] = []
        # for quickline, position_uncertainty is a string
        # translate that into a large value for uncertainty so we can proceed without crashing
        for fitspec in self.fitspecs:
            if isinstance(fitspec.model.spect.position_uncertainty, str):
                v = 0.1 * fitspec.model.spect.peak_energy  # 10% error is large!
            else:
                v = fitspec.model.spect.position_uncertainty
            d["peak_energy_ref_err"].append(v)
        for param_name in param_names:
            params = [r.params.get(r.model.prefix + param_name) for r in self.results]
            d[param_name] = [None if p is None else float(p.value) for p in params]
            d[param_name + "_stderr"] = [None if p is None or p.stderr is None else float(p.stderr) for p in params]
        return pl.DataFrame(d)

    def fit_series_without_use_expr(self, series: pl.Series) -> MultiFit:
        "Fit all the FitSpecs in this MultiFit to the given Series without applying any use_expr filter."
        results = [fitspec.fit_series_without_use_expr(series) for fitspec in self.fitspecs]
        return self.with_results(results)

    def with_windows_aligned(self, values: ArrayLike) -> MultiFit:
        """Return a copy of this MultiFit with every fit window moved by one common factor, within
        1 +- max_fractional_shift, chosen to put the most `values` near all the line peaks at once.

        A rough calibration can be off by more than the fit windows allow (e.g., when the gain changed
        since it was learned); then a window holds only the tail of its line or a neighboring line.
        Requiring all lines to agree on one factor keeps a single misleading peak from winning."""
        values = np.asarray(values, dtype=float)
        values = np.sort(values[np.isfinite(values)])
        if self.max_fractional_shift <= 0 or len(self.fitspecs) == 0 or len(values) == 0:
            return self
        peaks = np.array([fitspec.model.spect.peak_energy for fitspec in self.fitspecs])
        halfwidths = np.array([(fitspec.bin_edges[-1] - fitspec.bin_edges[0]) / 8 for fitspec in self.fitspecs])
        step = halfwidths.min() / (2 * peaks.max())
        n = int(np.ceil(self.max_fractional_shift / step))
        factors = 1 + step * np.arange(-n, n + 1)
        factors = factors[np.argsort(np.abs(factors - 1), kind="stable")]
        centers = np.outer(factors, peaks)
        counts = np.searchsorted(values, centers + halfwidths) - np.searchsorted(values, centers - halfwidths)
        factor = factors[np.argmax(counts.sum(axis=1))]
        fitspecs = [
            dataclasses.replace(fitspec, bin_edges=fitspec.bin_edges + (factor - 1) * peak)
            for fitspec, peak in zip(self.fitspecs, peaks)
        ]
        return dataclasses.replace(self, fitspecs=fitspecs)

    def fit_df(self, df: pl.DataFrame, col: str, good_expr: pl.Expr) -> MultiFit:
        """Fit all the FitSpecs in this MultiFit to the given DataFrame column `col` after applying good_expr filter.
        The fit windows first follow a common gain shift of up to max_fractional_shift (see `with_windows_aligned`)."""
        values = mass2.misc.good_series(df, col, good_expr, use_expr=self.default_use_expr).to_numpy()
        multifit = self.with_windows_aligned(values)
        results = []
        for fitspec in multifit.fitspecs:
            result = fitspec.fit_df(df, col, good_expr)
            results.append(result)
        return multifit.with_results(results)

    def fit_ch(self, ch: Channel, col: str) -> MultiFit:
        """Fit all the FitSpecs in this MultiFit to the given Channel's DataFrame column `col`
        after applying the Channel's good_expr filter."""
        return self.fit_df(ch.df, col, ch.good_expr)

    def plot_results(self, n_extra_axes: int = 0) -> tuple[plt.Figure, Any]:
        """Plot all the fit results in subplots, with n_extra_axes empty subplots included at the end."""
        assert self.results is not None
        n = len(self.results) + n_extra_axes
        cols = min(3, n)
        rows = math.ceil(n / cols)
        fig, raw_axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))  # Adjust figure size as needed

        axes_list: list[Any]
        if rows == 1 and cols == 1:
            axes_list = [raw_axes]
        elif rows == 1 or cols == 1:
            axes_list = list(np.asarray(raw_axes).flatten())
        else:
            axes_list = list(np.asarray(raw_axes).ravel())

        for result, ax in zip(self.results, axes_list):
            result.plotm(ax=ax)

        for ax in axes_list[n:]:
            ax.axis("off")

        return fig, axes_list

    def plot_results_and_pfit(self, uncalibrated_name: str, previous_energy2ph: Callable, n_extra_axes: int = 0) -> plt.Axes:
        """Plot all the fit results in subplots, and also plot the gain curve on an extra axis."""
        assert self.results is not None
        _fig, axes = self.plot_results(n_extra_axes=1 + n_extra_axes)
        ax = axes[len(self.results)]
        multifit_df = self.results_params_as_df()
        peaks_in_energy_rough_cal = multifit_df["peak_ph"].to_numpy()
        peaks_uncalibrated = previous_energy2ph(peaks_in_energy_rough_cal)
        peaks_in_energy_reference = multifit_df["peak_energy_ref"].to_numpy()
        pfit_gain, rms_residual_energy = self.to_pfit_gain(previous_energy2ph)
        plt.sca(ax)
        x = np.linspace(0, np.amax(peaks_uncalibrated), 100)
        plt.plot(x, pfit_gain(x), "k", label="fit")
        gain = peaks_uncalibrated / peaks_in_energy_reference
        plt.plot(peaks_uncalibrated, gain, "o")
        plt.xlabel(uncalibrated_name)
        plt.ylabel("gain")
        plt.title(f"{rms_residual_energy=:.3f}")
        for name, xi, y in zip(multifit_df["line"], peaks_uncalibrated, gain):
            ax.annotate(str(name), (xi, y))
        return axes

    def to_pfit_gain(self, previous_energy2ph: Callable) -> tuple[np.polynomial.Polynomial, float]:
        """Return a best-fit polynomial of degree min(number of lines - 1, 2) for gain (ph/energy) vs uncalibrated ph,
        and the rms residual in energy after applying that gain correction."""
        multifit_df = self.results_params_as_df()
        peaks_in_energy_rough_cal = multifit_df["peak_ph"].to_numpy()
        peaks_uncalibrated = np.array([previous_energy2ph(e) for e in peaks_in_energy_rough_cal]).ravel()
        peaks_in_energy_reference = multifit_df["peak_energy_ref"].to_numpy()
        gain = peaks_uncalibrated / peaks_in_energy_reference
        pfit_gain = np.polynomial.Polynomial.fit(peaks_uncalibrated, gain, deg=min(len(gain) - 1, 2))

        def ph2energy(ph: NDArray) -> NDArray:
            "Given an array `ph` of pulse heights, return the corresponding energies as an array."
            gain = pfit_gain(ph)
            return ph / gain

        e_predicted = ph2energy(peaks_uncalibrated)
        rms_residual_energy = float(mass2.misc.root_mean_squared(e_predicted - peaks_in_energy_reference))
        return pfit_gain, rms_residual_energy

    def to_mass_cal(
        self, previous_energy2ph: Callable, curvetype: Curvetypes = Curvetypes.GAIN, approximate: bool = False
    ) -> EnergyCalibration:
        """Return a calibration object made from the fit results in this MultiFit."""
        df = self.results_params_as_df()
        peak = df["peak_ph"].to_numpy()
        h = 1e-4 * np.abs(peak)
        slope = np.array([(previous_energy2ph(x + d) - previous_energy2ph(x - d)) / (2 * d) for x, d in zip(peak, h)]).ravel()
        maker = EnergyCalibrationMaker(
            ph=np.array([previous_energy2ph(x) for x in peak]).ravel(),
            energy=df["peak_energy_ref"].to_numpy(),
            dph=df["peak_ph_stderr"].to_numpy() * slope,
            de=np.nan_to_num(df["peak_energy_ref_err"].to_numpy()),
            names=[name for name in df["line"]],
        )
        cal = maker.make_calibration(curvename=curvetype, approximate=approximate)
        return cal


@dataclass(frozen=True)
class MultiFitQuadraticGainStep(RecipeStep):
    """A RecipeStep to apply a quadratic gain curve, after fitting multiple emission lines."""

    pfit_gain: np.polynomial.Polynomial
    multifit: MultiFit | None
    rms_residual_energy: float
    previous_energy2ph: Callable | None = None

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calibrate energy and return a new DataFrame with results."""
        # only works with in memory data, but just takes it as numpy data and calls function
        # is much faster than map_elements approach, but wouldn't work with out of core data without some extra book keeping
        inputs_np = [df[input].to_numpy() for input in self.inputs]
        out = self.ph2energy(inputs_np[0])
        df2 = pl.DataFrame({self.output[0]: out}).with_columns(df)
        return df2

    def dbg_plot(self, df_after: pl.DataFrame, **kwargs: Any) -> plt.Axes:
        """Plot the fit results and gain curve for debugging purposes."""
        if self.multifit is not None and self.previous_energy2ph is not None:
            self.multifit.plot_results_and_pfit(uncalibrated_name=self.inputs[0], previous_energy2ph=self.previous_energy2ph)
        return plt.gca()

    def drop_debug(self) -> MultiFitQuadraticGainStep:
        "For slimmer object pickling, return a copy of self with the fat debugging info removed"
        return dataclasses.replace(self, multifit=None, previous_energy2ph=None)

    def ph2energy(self, ph: ArrayLike) -> NDArray:
        "The quadratic gain calibration curve: ph -> energy"
        ph = np.asarray(ph)
        gain = self.pfit_gain(ph)
        return ph / gain

    def energy2ph(self, energy: ArrayLike) -> NDArray:
        """The inverse of the quadratic gain calibration curve: energy -> ph"""
        # ph2energy is equivalent to this with y=energy, x=ph
        # y = x/(c + b*x + a*x^2)
        # so
        # y*c + (y*b-1)*x + a*x^2 = 0
        # and given that we've selected for well formed calibrations,
        # we know which root we want
        energy = np.asarray(energy)
        cba = self.pfit_gain.convert().coef
        cba = np.pad(cba, (0, 3 - len(cba)))
        c, bb, a = np.multiply.outer(cba, energy)
        b = bb - 1
        ph = 2 * c / (-b + np.sqrt(b**2 - 4 * a * c))
        assert np.allclose(self.ph2energy(ph), energy, rtol=1e-6, atol=1e-3)
        return ph

    @classmethod
    def learn(
        cls,
        ch: Channel,
        multifit_spec: MultiFit,
        previous_cal_step_index: int,
        calibrated_col: str,
        use_expr: pl.Expr = pl.lit(True),
    ) -> MultiFitQuadraticGainStep:
        """Perform a multifit then make a quadratic gain calibration object."""
        raw_step = ch.steps[previous_cal_step_index]
        assert callable(getattr(raw_step, "energy2ph", None))
        previous_cal_step: _HasEnergy2Ph = raw_step  # ty: ignore[invalid-assignment]
        rough_energy_col = previous_cal_step.output[0]
        uncalibrated_col = previous_cal_step.inputs[0]

        multifit_with_results = multifit_spec.fit_df(ch.df, rough_energy_col, ch.good_expr.and_(use_expr))
        # multifit_df = multifit_with_results.results_params_as_df()
        pfit_gain, rms_residual_energy = multifit_with_results.to_pfit_gain(previous_cal_step.energy2ph)
        step = cls(
            [uncalibrated_col],
            [calibrated_col],
            ch.good_expr,
            use_expr,
            pfit_gain,
            multifit_with_results,
            rms_residual_energy,
            previous_cal_step.energy2ph,
        )
        return step


@dataclass(frozen=True)
class MultiFitMassCalibrationStep(RecipeStep):
    """A RecipeStep to apply a mass-style calibration derived from a MultiFit."""

    cal: EnergyCalibration
    multifit: MultiFit | None
    previous_energy2ph: Callable | None = None

    def calc_from_df(self, df: pl.DataFrame, pulseframer: PulseDataFramer | None = None) -> pl.DataFrame:
        """Calibrate energy and return a new DataFrame with results."""
        # only works with in memory data, but just takes it as numpy data and calls function
        # is much faster than map_elements approach, but wouldn't work with out of core data without some extra book keeping
        inputs_np = [df[input].to_numpy() for input in self.inputs]
        out = self.ph2energy(inputs_np[0])
        df2 = pl.DataFrame({self.output[0]: out}).with_columns(df)
        return df2

    def drop_debug(self) -> MultiFitMassCalibrationStep:
        "For slimmer object pickling, return a copy of self with the fat debugging info removed"
        return dataclasses.replace(self, multifit=None, previous_energy2ph=None)

    def dbg_plot(self, df_after: pl.DataFrame, **kwargs: Any) -> plt.Axes:
        "Plot the fit results and gain curve for debugging purposes."
        assert self.multifit is not None
        assert self.previous_energy2ph is not None
        axes = self.multifit.plot_results_and_pfit(
            uncalibrated_name=self.inputs[0],
            previous_energy2ph=self.previous_energy2ph,
        )
        return axes

    def ph2energy(self, ph: ArrayLike) -> NDArray:
        "The quadratic gain calibration curve: ph -> energy"
        ph = np.asarray(ph)
        return self.cal.ph2energy(ph)

    def energy2ph(self, energy: ArrayLike) -> NDArray:
        """The inverse of the quadratic gain calibration curve: energy -> ph"""
        energy = np.asarray(energy)
        return self.cal.energy2ph(energy)

    @classmethod
    def learn(
        cls,
        ch: Channel,
        multifit_spec: MultiFit,
        previous_cal_step_index: int,
        calibrated_col: str,
        use_expr: pl.Expr = pl.lit(True),
    ) -> MultiFitMassCalibrationStep:
        """multifit then make a mass calibration object with curve_type=Curvetypes.GAIN and approx=False
        TODO: support more options"""
        raw_step = ch.steps[previous_cal_step_index]
        assert callable(getattr(raw_step, "energy2ph", None))
        previous_cal_step: _HasEnergy2Ph = raw_step  # ty: ignore[invalid-assignment]
        rough_energy_col = previous_cal_step.output[0]
        uncalibrated_col = previous_cal_step.inputs[0]

        multifit_with_results = multifit_spec.fit_df(ch.df, rough_energy_col, ch.good_expr.and_(use_expr))
        cal = multifit_with_results.to_mass_cal(previous_cal_step.energy2ph)
        step = cls(
            [uncalibrated_col],
            [calibrated_col],
            ch.good_expr,
            use_expr,
            cal,
            multifit_with_results,
            previous_cal_step.energy2ph,
        )
        return step
