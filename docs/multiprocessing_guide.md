# Choosing Multiprocessing for Channel Mapping

The `Channels.map()` method supports running per-channel functions sequentially (`use_multiprocessing=False`, the default) or in parallel via `ProcessPoolExecutor` (`use_multiprocessing=True`). There is also an optional `max_workers` argument. (By default, the system decides how many workers to use, generally or always (?) choosing one worker per CPU on the system.) Because `mass2` targets Windows and macOS (`spawn`) in addition to Linux, deciding when to use multiprocessing depends primarily on **how much work each channel does**, not just how many channels you have.

For noise analysis, the `Channels.add_noise_analysis()` function will similarly use multiprocessing (but in this case, it's the default). Of course, noise analysis is cached to disk and

## When to Choose Multiprocessing

* **Prefer sequential (`use_multiprocessing=False`) when:**
  * Each channel's step is fast (for example, quick summaries, lightweight DataFrame column operations, or steps taking well less than one second per channel).
  * You are debugging, iterating interactively, or running on a small subset of channels.
  * You want to avoid spawning child processes, re-importing packages on `spawn` platforms, and pickling `Channel` objects and DataFrames back and forth.

* **Prefer multiprocessing (`use_multiprocessing=True`) when:**
  * Each channel takes substantial CPU time (such as fitting, filtering, or heavier multi-pulse analysis) where parallel execution across workers outweighs startup and serialization overhead. This overhead is likely to run into multiple seconds for an array with 200+ channels.
  * You have enough channels and sufficient per-channel runtime to amortize process creation, `pickle` round-trips, and re-opening memory maps in worker processes.

* **Keep in mind how timing is measured:**
  * Multiprocessing can reduce main-process CPU time while still taking longer in **wall-clock time** on fast steps or smaller batches due to process startup, pickling, file/cloud storage latency, or native thread contention.
  * Always benchmark a small representative sample with `use_multiprocessing=False` vs. `use_multiprocessing=True` before running a full dataset.

## Practical Usage Notes

* **Define mapped functions at module top level:** Under `spawn`, `ProcessPoolExecutor` pickles `f` and worker helpers. To define a task, create a module-level function in your script or notebook; you must avoid using `lambda` expressions or locally nested functions for the task.
* **Pulse framers across processes:** `Channel` omits `pulseframer` during pickling to keep saved objects clean for disk storage. During multiprocessing, channels are (in effect) pickled before sending them to one of the parallel worker processes. This means that worker execution must restore the framer via `recreate_for_worker()` when available, and `map_channels` restores the original `pulseframer` on returned channels at the end.
* **Error handling:** Exceptions on individual channels are recorded as `BadChannel` entries by default (`allow_throw=False`), while `KeyboardInterrupt` propagates and `allow_throw=True` re-raises exceptions immediately.
