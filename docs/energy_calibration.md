# Energy Calibration in Mass2

Energy calibration maps uncalibrated pulse size measurements to photon energy in electron volts ($\text{eV}$). In typical usage, these measurements would be optimally filtered pulse heights, but they could be raw pulse RMS values, peak value, or any other pulse amplitude estimator. In `mass2`, calibration operations are encapsulated as immutable `RecipeStep` objects attached to a, allowing you to train calibrations interactively, inspect diagnostic plots, trim intermediate steps, and replay recipes on new data.

Often, users will want to create two or more successive calibration steps, each earlier step making it easier to perform a more accurate next step. For instance, one might first do a rough calibration using peak detection on a smoothed spectrum. This rough calibration might produce a data set named `"energy_approx"`. Its inverse (`energy2ph`) can be used to estimate energy ranges in pulse height units, enabling fits or other methods for a more accurate second calibration.

This guide introduces the main calibration approaches available in `mass2`, how they fit into the `Recipe` model, and how they connect to spectral line models and efficiency corrections. It was written mostly by Gemini AI, so hallucinations are possible.

---

## How Calibration Fits Into `Recipe` and `RecipeStep`

In `mass2`, a sequence of analysis steps form a `Recipe`. Rather than mutating existing data, each step operates named input columns from a `Channel`'s Polars `DataFrame`, applies a transformation via the step's `calc_from_df` method, and writes new output column(s).

Key characteristics shared by calibration steps include:

* **Inputs and outputs:** A step designates a list of one or more columns as `inputs` (such as `["5lagy_dc"]` or `["filtValue"]`) and a list of `output` (such as `["energy_5lagy_dc"]` or `["energy_5lagy_best"]`). Energy calibration steps have a single input and a single output, but they must still be expressed as lists, to fit with the general frame.
* **Selection expressions:** Each step carries `good_expr` (persisted across analysis steps to track good pulses) and `use_expr` (a Polars expression used to scope a given step, such as `pl.col("state_label") == "CAL2"`).
* **Forward and inverse mapping:** Calibration steps expose `ph2energy` (for `calc_from_df` and converting pulse heights to energy) and `energy2ph(energy)` (for projecting known energies back into pulse-height space). These are the forward and inverse calibration functions, respectively.
* **Diagnostics and slimming:** Steps can implement `dbg_plot(df_after, ...)` for diagnostic plots and `drop_debug()` to strip heavy diagnostic payloads (such as smoothed peak-finding results) when saving lean recipes.

---

## Approaches to Energy Calibration

Depending on how well your lines are separated, how many peaks are present, how high-contrast and isolated those peaks are, and whether you have prior knowledge of the energy scale, `mass2` provides several ways to calibrate pulse heights to energy:

### 1. Combinatoric Rough Calibration (`RoughCalibrationStep.learn_combinatoric`)

Combinatoric rough calibration identifies candidate peaks by smoothing a histogram of pulse heights with a Gaussian kernel (via FFTs) and finding local maxima, then assigns candidate pulse heights to target spectral lines by minimizing the RMS energy residual across combinations.

* **When to use it:** When you have a set of known calibration lines (from `line_names` resolved via `line_names_and_energies`) and want an automated assignment based on assuming minimum curvature of the gain curve.
* **How peak assignment works:** Peaks are sorted by prominence and trimmed to `len(ee) + n_extra` candidates. Candidate assignments are scored by fitting a gain curve (where gain is pulse height divided by energy, $g = \text{PH} / E$) and evaluating energy residuals.
* **Gain-curve guardrails:** When more than one line is used, `learn_combinatoric` checks `phzerogain()`—the pulse height where gain drops to zero—and can tighten `good_expr` to exclude pulses above `max_ph` (when positive and above the median uncalibrated value).
* **Height-constrained variant (`learn_combinatoric_height_info`):** If you have prior constraints on which peak indices are allowed to match which lines, `learn_combinatoric_height_info` enforces `line_heights_allowed` while ranking assignments.

### 2. Three-Peak Gain-Curve Calibration (`RoughCalibrationStep.learn_3peak`)

When there are multiple candidate peaks and potential misassignments, `learn_3peak` narrows down 3-peak assignments first and tests how well each extrapolates across the full set of target lines.

* **How it works:**
  1. Smooths the uncalibrated pulse-height distribution using `fwhm_pulse_height_units` and selects up to `len(line_names) + n_extra_peaks` prominent peaks.
  2. Uses `rank_3peak_assignments` to screen 3-line pairs/triplets assuming a decreasing gain curve (negative gain slope, bounded gain fraction at $\text{PH} = 30{,}000$, and fractional error on the third peak below `max_fractional_energy_error_3rd_assignment`).
  3. Evaluates each candidate 3-peak assignment with `eval_3peak_assignment_pfit_gain`, fitting a quadratic polynomial gain curve, inverting it (`energy2ph`) to predict pulse heights for all target lines, matching nearest candidate pulse heights (`join_asof`), and checking physical gain criteria (negative derivative at zero pulse height, positive gain at $\text{PH} = 10^5$, real roots, and unique peak assignments).
  4. Stops early once a candidate achieves an RMS energy residual below `acceptable_rms_residual_e` (default `10` eV).
* **Handling failure:** If no valid assignment meets the criteria, `success` is set to `False` and `ph2energy` returns `NaN` so failed calibrations are explicit rather than silently producing bogus energies.

### 3. Stepwise Heuristic Calibration (`StepwiseCalStep.learn` / `learn_stepwise_cal`)

Stepwise calibration builds a calibration iteratively, anchoring one or a few peaks at a time and using the evolving calibration to narrow the energy search window for subsequent peaks.

* **How it works:**
  * Takes a `plan` sequence of `(lines, minE, maxE)` tuples, where `lines` can be a line name in `mass2.STANDARD_FEATURES`, a numeric energy, or a list/tuple of names and/or energies.
  * In each iteration, restricts the data to `[minE, maxE]` (using pulse heights on the first iteration, then the current energy estimate `cal(uncalibrated)` on later iterations).
  * Picks the `N` highest smoothed-histogram peaks in that window (matching `N` lines sorted by energy), maps peak positions back to pulse-height space via `cal.energy2ph` after the first iteration, adds calibration points to `EnergyCalibrationMaker`, rebuilds the calibration with `make_calibration_gain(approximate=False)`, and scales the peak-finding smoothing width in energy units using `cal.ph2dedph(med_uncal)`.
* **When to use it:** When peaks are easier to isolate in sequential energy windows than all at once, or when you want to specify explicit `[minE, maxE]` search ranges per step.

### 4. Bringing Your Own Calibration (`UserCalibrationStep`)

If you already have an `EnergyCalibration` object computed outside these built-in peak-finding heuristics, `UserCalibrationStep` wraps it as a `RecipeStep`.

* **When to use it:** When you fit or construct an `EnergyCalibration` manually or via a custom workflow and still want it tracked inside a `Recipe`, applied via `calc_from_df`, inverted via `energy2ph`, or inspected with `dbg_plot` (`calibration.plotgain`).

### 5. Line-Shape Fitting (`MultiFit` and `multifit_mass_cal`)

Rough calibration methods rely on smoothed histogram peaks and polynomial gain approximations. For higher-precision calibration using detailed fluorescence or highly charged ion (HCI) line shapes, `mass2` pairs `MultiFit` with `multifit_mass_cal`:

* **Prerequisite:** `multifit_mass_cal` expects an existing calibration step operating on the *same* input column (such as `5lagy_dc`) so it knows the approximate energy scale when locating lines to fit, along with the index of that prior step (such as `-1`).
* **Line libraries:** Spectral line models can be drawn from `mass2.spectra` (such as `SpectralLine` fluorescence lines) or populated from the NIST Atomic Spectral Database (`NIST_ASD` in `mass2.calibration.hci_lines` via `add_hci_line`, `add_H_like_lines_from_asd`, and `add_He_like_lines_from_asd`).

## Calibration Methods in Operation

**Combinatoric Rough Calibration** (`RoughCalibrationStep.learn_combinatoric`)
This method smooths a histogram of uncalibrated pulse heights, finds prominent local maxima, and assigns them to target energies by minimizing local-linearity residuals while fitting a polynomial gain curve.

```python
import polars as pl
import mass2
from mass2.core.rough_cal import RoughCalibrationStep

use_cal = pl.col("state_label") == "CAL2"
line_names = ["CKAlpha", "NKAlpha", "OKAlpha", "FeLl", "FeLAlpha", "NiLAlpha", "CuLAlpha"]

step_comb = RoughCalibrationStep.learn_combinatoric(
    ch=ch,
    line_names=line_names,
    uncalibrated_col="5lagy_dc",
    calibrated_col="energy_5lagy_comb",
    ph_smoothing_fwhm=6.0,
    n_extra=5,
    use_expr=use_cal,
)
ch = ch.with_step(step_comb)
```

**Three-Peak Rough Calibration** (`RoughCalibrationStep.learn_3peak`)
When you have many candidate peaks or lines and want to screen 3-peak seeds using gain-curve constraints (such as negative gain slope near zero pulse height and real roots) before evaluating a full 2nd-degree polynomial gain fit across all candidate peaks, use learn_3peak.

```python
import polars as pl
from mass2.core.rough_cal import RoughCalibrationStep

step_3peak = RoughCalibrationStep.learn_3peak(
    ch=ch,
    line_names=["CKAlpha", "OKAlpha", "FeLAlpha", "CuLAlpha"],
    uncalibrated_col="5lagy_dc",
    calibrated_col="energy_5lagy_3peak",
    use_expr=pl.col("state_label") == "CAL2",
    fwhm_pulse_height_units=75.0,
    n_extra_peaks=10,
    acceptable_rms_residual_e=10.0,
)
ch = ch.with_step(step_3peak)
```

**Stepwise Heuristic Calibration** (`StepwiseCalStep.learn`)
Stepwise calibration builds a calibration iteratively according to a plan of (lines, minE, maxE) stages. Each stage searches within an energy window defined by the calibration learned in earlier stages and matches the N most intense peaks in that window to the N specified line names or energies.

```python
import polars as pl
from mass2.core.rough_cal import StepwiseCalStep

# Each entry is (lines, min_bound, max_bound); bounds are in pulse-height units on
# iteration 0 and converted via energy2ph on subsequent iterations.
plan = [
    ("OKAlpha", None, None),
    (["FeLAlpha", "CuLAlpha"], 600.0, None),
]

step_stepwise = StepwiseCalStep.learn(
    ch=ch,
    plan=plan,
    uncalibrated_col="5lagy_dc",
    calibrated_col="energy_5lagy_stepwise",
    fwhm_pulse_height_units=75.0,
    use_expr=pl.col("state_label") == "CAL2",
)
ch = ch.with_step(step_stepwise)
```

**Line-Shape Fitting Calibration** (`MultiFit` + `multifit_mass_cal`)
To refine a rough calibration with full fluorescence/spectral line models, configure a mass2.MultiFit object with your target lines and pass the index of the prior calibration step for the same input column (5lagy_dc) into ch.multifit_mass_cal(...).

```python
import polars as pl
import mass2

multifit = mass2.MultiFit(
    default_fit_width=80,
    default_use_expr=(pl.col("state_label") == "CAL2"),
    default_bin_size=0.3,
)
line_names = ["CKAlpha", "NKAlpha", "OKAlpha", "FeLl", "FeLAlpha", "NiLAlpha", "CuLAlpha"]
dhigh = {"CuLAlpha": 12, "NiLAlpha": 12}

for line in line_names:
    multifit = multifit.with_line(line, dhi=dhigh.get(line, None))

# Assumes step -1 is a calibration from "5lagy_dc" into energy
ch = ch.multifit_mass_cal(multifit, -1, "energy_5lagy_best")
```

**User-Supplied Calibration** (`UserCalibrationStep`)
If you already have an `EnergyCalibration` object (for example, built externally or via `EnergyCalibrationMaker`) and want to apply it as a repeatable recipe step, wrap it in a `UserCalibrationStep`.

```python
import polars as pl
import mass2
from mass2.core.rough_cal import UserCalibrationStep

# Find set of pulse heights, energies, names, and uncertainties on PH and energy.
# Build calibration using `cal: mass2.calibration.EnergyCalibrationMaker`
maker = mass2.calibration.EnergyCalibrationMaker(...)
cal = maker.make_calibration_gain(approximate=True)
ch = ch.with_user_calibration(cal)
```

---

## Practical Workflow Tips

* **Pair drift correction with calibration:** Applying drift correction (such as `driftcorrect` using `pretrig_mean`) before calibrating filtered pulse heights (such as `5lagy_dc`) reduces gain smearing caused by baseline/temperature drift.
* **Inspect diagnostics before trimming:** Use `step.dbg_plot(ch.df)` on a representative channel to verify peak assignments and gain residuals while developing your analysis.
* **Trim dead-end calibration steps for replay:** If you run an exploratory rough calibration (for example, on `pulse_rms` or an initial pass) before a final calibration step, `Recipe.trim_dead_ends(required_fields=..., drop_debug=True)` removes steps not needed to compute your required output columns and strips heavy debug objects before saving a recipe for replay on new data.
* **Model instrument efficiency separately from energy calibration:** Energy calibration converts pulse height to measured energy ($\text{eV}$); to infer source intensity or line ratios from measured spectra, use `mass2.materials.FilterStack` (and subclasses like `AlFilmWithOxide`, `AlFilmWithPolymer`, or `LEX_HT`) to model absorber efficiency and filter/window transmission.
