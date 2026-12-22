"""
Hold a class to represent a channel with noise data only, and to analyze its noise characteristics.
"""

from __future__ import annotations
import multiprocessing as mp
import numpy as np
import os
import polars as pl
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from numpy.typing import NDArray
from pathlib import Path
from typing import Any
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

import mass2
from .apache_files import ArrowFile, load_channel_metadata_from_toml
from .channel_metadata import ChannelMetadata
from .misc import PulseDataFramer
from .noise_algorithms import ARNoiseWhitener, EmpiricalToeplitzNoiseModel, NoiseModel


@dataclass(frozen=True)
class NoiseChannel:
    """A class to represent a channel with noise data only, and to analyze its noise characteristics."""

    df: pl.DataFrame  # DO NOT MUTATE THIS!!!
    meta: ChannelMetadata
    pulseframer: PulseDataFramer | None = None
    path: str | None = None
    channum: int = -1
    transform_raw: Callable | None = None

    @staticmethod
    def _filter_excursions(traces_2d: NDArray, excursion_nsigma: float) -> tuple[NDArray, NDArray]:
        """Filter out 2D traces whose (max - min) excursion exceeds the outlier-resistant threshold."""
        excursion = np.amax(traces_2d, axis=1) - np.amin(traces_2d, axis=1)
        max_excursion = mass2.misc.outlier_resistant_nsigma_above_mid(excursion, nsigma=excursion_nsigma)
        rows = np.flatnonzero(excursion <= max_excursion)
        clean = traces_2d[rows]
        if clean.shape[0] == 0:
            raise ValueError("All noise records exceeded the excursion threshold.")
        return clean, rows

    def _welded_records_2d(
        self,
        pulse_length: int,
        trace_col_name: str,
        n_limit: int,
        excursion_nsigma: float,
        continuous_length_multiple: int = 8,
    ) -> NDArray:
        """Weld continuous raw noise into records of length `continuous_length_multiple * pulse_length`
        and filter out large excursions."""
        assert self.pulseframer is not None
        raw = self.pulseframer.load_raw_chunk(0, n_limit)[trace_col_name].to_numpy()
        if self.transform_raw is not None:
            raw = np.asarray(self.transform_raw(raw))

        stream = raw.ravel()
        target_len = int(continuous_length_multiple) * int(pulse_length)
        n_welded = stream.size // target_len
        if n_welded == 0:
            raise ValueError(
                f"Not enough continuous noise samples ({stream.size}) to form even one welded record "
                f"of length {target_len} ({continuous_length_multiple} * {pulse_length})."
            )

        welded = stream[: n_welded * target_len].reshape(n_welded, target_len)
        clean, _ = self._filter_excursions(welded, excursion_nsigma)
        return clean

    def model_noise(
        self,
        pulse_length: int,
        trace_col_name: str = "pulse",
        n_limit: int = 10000,
        excursion_nsigma: float = 5,
        max_order: int = 256,
        continuous_length_multiple: int = 8,
        model_type: str = "ar",
    ) -> NoiseModel:
        """Compute and return a `NoiseModel` from the noise traces."""
        if self.is_continuous:
            records = self._welded_records_2d(
                pulse_length=pulse_length,
                trace_col_name=trace_col_name,
                n_limit=n_limit,
                excursion_nsigma=excursion_nsigma,
                continuous_length_multiple=continuous_length_multiple,
            )
        else:
            records, _ = self._records_2d_and_rows(trace_col_name, n_limit, excursion_nsigma)
            if pulse_length > records.shape[1]:
                raise ValueError(
                    f"Requested pulse_length={pulse_length} exceeds discontinuous noise record length "
                    f"({records.shape[1]}). Continuous noise data is required to weld longer records."
                )

        rate = 1.0 / self.frametime_s
        label = f"Chan {self.channum}"
        metadata: dict[str, Any] = {
            "channum": self.channum,
            "filepath": str(self.path),
            "is_continuous": bool(self.is_continuous),
        }

        if model_type == "ar":
            effective_max_order = min(max_order, pulse_length - 1)
            return ARNoiseWhitener(
                sequences=records,
                pulse_length=pulse_length,
                max_order=effective_max_order,
                sample_rate=rate,
                label=label,
                metadata=metadata,
            )
        if model_type in {"toeplitz", "empirical_toeplitz"}:
            return EmpiricalToeplitzNoiseModel.from_sequences(
                sequences=records,
                pulse_length=pulse_length,
                is_continuous=self.is_continuous,
                sample_rate=rate,
                label=label,
                metadata=metadata,
            )
        raise ValueError(f"Unknown noise model_type {model_type!r}; expected 'ar' or 'toeplitz'.")

    # @functools.cache
    def calc_max_excursion(
        self, trace_col_name: str = "pulse", n_limit: int = 10000, excursion_nsigma: float = 5
    ) -> tuple[pl.DataFrame, float]:
        """Compute the maximum excursion from the median for each noise record, and store in dataframe."""

        def excursion2d(noise_trace: NDArray) -> NDArray:
            """Return the excursion (max - min) for each trace in a 2D array of traces."""
            return np.amax(noise_trace, axis=1) - np.amin(noise_trace, axis=1)

        assert self.pulseframer is not None
        noise_traces = self.pulseframer.load_raw_chunk(0, n_limit)[trace_col_name]
        if self.transform_raw is not None:
            noise_traces = pl.Series(trace_col_name, self.transform_raw(noise_traces.to_numpy()))
        excursion = excursion2d(noise_traces.to_numpy())
        max_excursion = mass2.misc.outlier_resistant_nsigma_above_mid(excursion, nsigma=excursion_nsigma)
        df_noise2 = self.df.limit(n_limit).with_columns(excursion=excursion).with_columns(noise_traces)
        return df_noise2, max_excursion

    def get_records_2d(
        self,
        trace_col_name: str = "pulse",
        n_limit: int = 10000,
        excursion_nsigma: float = 5,
        trunc_front: int = 0,
        trunc_back: int = 0,
    ) -> NDArray:
        """
        Return a 2D NumPy array of cleaned noise traces from the specified column.

        This method identifies noise traces with excursions below a threshold and
        optionally truncates the beginning and/or end of each trace.

        Parameters:
        ----------
        trace_col_name : str, optional
            Name of the column containing trace data. Default is "pulse".
        n_limit : int, optional
            Maximum number of traces to analyze. Default is 10000.
        excursion_nsigma : float, optional
            Threshold for maximum excursion in units of noise sigma. Default is 5.
        trunc_front : int, optional
            Number of samples to truncate from the front of each trace. Default is 0.
        trunc_back : int, optional
            Number of samples to truncate from the back of each trace. Must be >= 0. Default is 0.

        Returns:
        -------
        np.ndarray
            A 2D array of cleaned and optionally truncated noise traces.

            Shape: (n_pulses, len(pulse))
        """
        return self._records_2d_and_rows(trace_col_name, n_limit, excursion_nsigma, trunc_front, trunc_back)[0]

    def _records_2d_and_rows(
        self, trace_col_name: str, n_limit: int, excursion_nsigma: float, trunc_front: int = 0, trunc_back: int = 0
    ) -> tuple[NDArray, NDArray]:
        assert self.pulseframer is not None
        df_noise2, max_excursion = self.calc_max_excursion(trace_col_name, n_limit, excursion_nsigma)
        rows = np.flatnonzero(df_noise2["excursion"].to_numpy() <= max_excursion)
        noise_traces_clean = df_noise2[trace_col_name].to_numpy()[rows]
        if trunc_back == 0:
            noise_traces_clean2 = noise_traces_clean[:, trunc_front:]
        elif trunc_back > 0:
            noise_traces_clean2 = noise_traces_clean[:, trunc_front:-trunc_back]
        else:
            raise ValueError("trunc_back must be >= 0")
        assert noise_traces_clean2.shape[0] > 0
        return noise_traces_clean2, rows

    def __hash__(self) -> int:
        """A hash function based on the object's id."""
        # needed to make functools.cache work
        # if self or self.anything is mutated, assumptions will be broken
        # and we may get nonsense results
        return hash(id(self))

    def __eq__(self, other: Any) -> bool:
        """Equality based on object identity."""
        return id(self) == id(other)

    @property
    def is_continuous(self) -> bool:
        "Whether this channel is continuous data (True) or triggered records with arbitrary gaps (False)."
        if "continuous" in self.meta.extra_metadata:
            return self.meta.extra_metadata["continuous"]
        return False

    @property
    def frametime_s(self) -> float:
        "Sample (or frame) period in seconds, from the file header"
        return self.meta.frametime_s

    @classmethod
    def from_ljh(cls, path: str | Path, transform_raw: Callable | None = None) -> NoiseChannel:
        """Create a NoiseChannel by loading data from the given LJH file path."""
        ljh = mass2.LJHFile.open(path)
        df, meta = ljh.to_polars()
        noise_channel = cls(df, meta, path=str(path), channum=ljh.channum, pulseframer=ljh, transform_raw=transform_raw)
        return noise_channel

    @classmethod
    def from_arrow(  # ruff: ignore[too-many-positional-arguments]
        cls,
        path: str | Path,
        ch_num: int | None = None,
        metadata: ChannelMetadata | None = None,
        config_path: str | Path | None = None,
        chan_col: str = "channel_number",
        pulse_col: str = "pulse",
        transform_raw: Callable | None = None,
    ) -> NoiseChannel:
        """Load a NoiseChannel from an Arrow IPC Feather or Stream file.

        Reads pulse metadata into ``NoiseChannel.df`` while attaching an ``ArrowFile``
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
        metadata: ChannelMetadata | None, optional
            A pre-loaded ChannelMetadata object for this channel. If None, use ``config_path`` to
            find and load metadata. This argument is useful when Channels.from_arrow opens many files.
        config_path : str | Path | None, optional
            Path to ``*_configuration.toml``. If ``None``, looks for a matching
            ``*_configuration.toml`` file in ``path.parent`` when present, by default ``None``.
        chan_col : str, optional
            Name of the integer channel column when ``ch_num`` is provided,
            by default ``"channel_number"``.
        pulse_col : str, optional
            Name of the raw pulse waveform column in the Arrow file, by default ``"pulse"``.
        transform_raw : Callable | None, optional
            Optional callable applied to raw pulse arrays when loaded, by default ``None``.

        Returns
        -------
        Channel
            Constructed ``Channel`` instance backed by an ``ArrowFile`` pulse framer.
        """
        p = Path(path)
        meta = metadata or load_channel_metadata_from_toml(p, ch_num=ch_num, config_path=config_path)
        framer = ArrowFile.open(p, chan_num=ch_num, chan_col=chan_col, pulse_col=pulse_col)

        # Read metadata columns without materializing raw pulse waveforms.
        df = framer.lf.drop(pulse_col, strict=False).collect()

        ch = cls(
            df=df,
            meta=meta,
            transform_raw=transform_raw,
            pulseframer=framer,
        )
        return ch

    def __getstate__(self) -> dict[str, Any]:
        """Define what gets pickled (ignore the live mmap in self.pulseframer)."""
        state = self.__dict__.copy()
        state.pop("pulseframer", None)
        return state


def _analyze_one_channel_noise(noise_file: Path, pulse_length: int, max_order: int, model_type: str = "ar") -> NoiseModel:
    suffix = Path(noise_file).suffix
    if suffix in {".ljh", ".noi"}:
        noise_chan = NoiseChannel.from_ljh(noise_file)
    elif suffix in {".arrow", ".arrows"}:
        noise_chan = NoiseChannel.from_arrow(noise_file)
    else:
        raise ValueError(f"could not determine noise file type from {suffix=}")
    return noise_chan.model_noise(pulse_length=pulse_length, max_order=max_order, model_type=model_type)


def _run_noise_pool(
    tasks: Sequence[tuple[int, Path, int, int, str]],
    max_workers: int,
    progress: Progress,
    task_id: Any,
    mp_start_method: str | None = "spawn",
) -> tuple[dict[int, NoiseModel], bool]:
    """Execute noise analysis tasks across a process pool and advance `progress`."""
    results: dict[int, NoiseModel] = {}
    pool_broken = False
    if len(tasks) == 0:
        return results, pool_broken

    # Avoid the overhead of spawning processes if there's no parallel work to do
    if max_workers == 1 or len(tasks) == 1:
        for ch_num, noise_file, pulse_length, max_order, model_type in tasks:
            try:
                results[ch_num] = _analyze_one_channel_noise(noise_file, pulse_length, max_order, model_type=model_type)
            except Exception as exc:
                progress.console.print(
                    f"[red]Failed chan {ch_num} ({noise_file.name}, order={max_order}, model_type='{model_type}'):[/red] {exc}"
                )
            finally:
                progress.advance(task_id, 1)
        return results, pool_broken

    # There are 2+ workers and 2+ processes to run, so run them in parallel.
    ctx = mp.get_context(mp_start_method) if mp_start_method is not None else None
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
        future_to_task = {
            executor.submit(_analyze_one_channel_noise, noise_file, pulse_length, max_order, model_type): (
                ch_num,
                noise_file,
                pulse_length,
                max_order,
                model_type,
            )
            for ch_num, noise_file, pulse_length, max_order, model_type in tasks
        }

        for future in as_completed(future_to_task):
            ch_num, noise_file, _pulse_length, max_order, model_type = future_to_task[future]
            try:
                results[ch_num] = future.result()
            except BrokenProcessPool:
                progress.console.print("[red]Process pool broke due to a worker crash; stopping remaining checks.[/red]")
                pool_broken = True
                break
            except Exception as exc:
                progress.console.print(
                    f"[red]Failed chan {ch_num} ({noise_file.name}, order={max_order}, model_type='{model_type}'):[/red] {exc}"
                )
            finally:
                progress.advance(task_id, 1)

    return results, pool_broken


def _parallel_compute_noise_analysis(
    tasks: Sequence[tuple[int, Path, int, int, str]], *, max_workers_cap: int = 16
) -> dict[int, NoiseModel]:
    total_jobs = len(tasks)
    if total_jobs == 0:
        return {}

    cpu_budget = os.cpu_count() or 1
    max_workers = max(1, min(total_jobs, max_workers_cap, cpu_budget))

    progress_columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
    ]

    with Progress(*progress_columns) as progress:
        task_id = progress.add_task("Analyzing noise records", total=total_jobs)
        try:
            results, pool_broken = _run_noise_pool(tasks, max_workers, progress, task_id)
        except BrokenProcessPool:
            progress.console.print("[red]Process pool terminated abruptly during shutdown.[/red]")
            return {}

        if not pool_broken:
            progress.update(task_id, description="Finished analyzing noise records")

    return results


def compute_and_cache_noise_analysis(
    resolved_cache: Path | None,
    noise_folder: str | Path,
    missing_ch_nums: Collection[int],
    pulse_length: int,
    model_type: str,
    max_order: int = 256,
    noise_raw_prefix: str = "",
    noise_raw_suffix: str = "ljh",
) -> dict[int, NoiseModel | None]:
    """Fit AR noise models for missing channels in parallel and append valid models to cache.

    Parameters
    ----------
    resolved_cache : Path | None
        Destination cache path where newly fitted `NoiseModel` models are appended.
        If `None`, models are returned without writing to disk.
    noise_folder : str | Path
        Directory containing raw noise files matching
        ``{noise_raw_prefix}*_chan{ch_num}.{noise_raw_suffix}``.
    missing_ch_nums : Collection[int]
        Channel numbers that need noise models computed.
    pulse_length : int
        The anticipated pulse record length to target for analysis
    model_type : str, optional
            What model type to use. Can be {"ar", "toeplitz"}, by default "ar"
    max_order : int, optional
        Maximum autoregressive order passed to `NoiseChannel.model_noise`. Default is 256.
    noise_raw_prefix : str, optional
        Optional filename prefix before ``*_chan{ch_num}``. Default is `""`.
    noise_raw_suffix : str, optional
        File extension (without leading dot) for raw noise files. Default is `"ljh"`.

    Returns
    -------
    dict[int, NoiseModel | None]
        Mapping from channel number to the fitted `NoiseModel` model, or `None` if
        the channel's noise file was missing or modeling failed.
    """
    print(f"There are {len(missing_ch_nums)} noise files to be fit...")
    assert noise_folder is not None
    noise_folder = Path(noise_folder)
    assert noise_folder.is_dir(), f"Need valid noise_folder for cache misses {missing_ch_nums}: {noise_folder=}"

    models_by_ch: dict[int, NoiseModel | None] = {}
    tasks: list[tuple[int, Path, int, int, str]] = []
    failed_ch_nums: list[int] = []
    for ch_num in missing_ch_nums:
        filename = f"{noise_raw_prefix}*_chan{ch_num}.{noise_raw_suffix.lstrip('.')}"
        globpath = list(noise_folder.glob(filename))
        if len(globpath) == 0:
            print(f"Cannot analyze chan {ch_num:4d}. No file found as {noise_folder}/{filename}")
            models_by_ch[ch_num] = None
            continue
        if len(globpath) > 1:
            print(f"Ambiguous      chan {ch_num:4d}. {len(globpath)} files found as {noise_folder}/{filename}")
        noise_file = globpath[-1]
        tasks.append((ch_num, noise_file, pulse_length, max_order, model_type))

    computed = _parallel_compute_noise_analysis(tasks)
    new_models: list[NoiseModel] = []

    for task in tasks:
        ch_num = task[0]
        model = computed.get(ch_num)
        if model is not None:
            models_by_ch[ch_num] = model
            new_models.append(model)
        else:
            models_by_ch[ch_num] = None
            failed_ch_nums.append(ch_num)

    if failed_ch_nums:
        print(f"Warning: {len(failed_ch_nums)} channel(s) failed noise modeling: {failed_ch_nums}")

    if new_models and resolved_cache is not None:
        NoiseModel.save_many(new_models, resolved_cache, append=True)

    return models_by_ch
