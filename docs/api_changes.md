# API Changes

## Noise and pulse data (v 2.1.5)

This summary highlights the main migration changes for loading pulse and noise data in `mass2` as of version 2.1.5 (December 7, 206)

### Connecting Pulse Data with Noise Data

Previously, `mass2` expected pulse and noise data to be loaded in pairs, one file per channel. This made it difficult to analyze noise once and cache it for easy re-use. It also bloated a `mass2.Channel` object by bestowing standing access to both pulse and noise data, when the latter was not generally needed. We have changed the noise access patterns now so that noise data are _not_ connected to a `Channel` or `Channels` when they are constructed. Instead, noise data are (optionally) connected in a later step, only if needed. ("If needed" will generally mean when one is going to create an optimal filter; for filter construction, either a noise autocorrelation or a noise power spectrum is required.)

- **Multi-channel runs (`Channels`)**:
  - Before:
    ```python
    data = mass2.Channels.from_ljh_folder(pulse_folder, noise_folder, exclude_ch_nums=exclude_ch_nums)
    ```
  - Now (version 2.1.5+):
    ```python
    data = mass2.Channels.from_ljh_folder(  # or .from_arrow_folder, if using Arrow files
        pulse_folder,
        include_ch_nums=include_ch_nums,
        exclude_ch_nums=exclude_ch_nums,
        limit=limit,
    )
    data = data.add_noise_analysis(noise_folder)
    ```
- **Single-channel workflows (`Channel` & `NoiseChannel`)**:
  - Before:
    ```python
    ch = mass2.Channel.from_ljh(pulse_path, noise_path)
    ```
  - Now (LJH files):
    ```python
    ch = mass2.Channel.from_ljh(pulse_path, ch_num=ch_num)
    nch = mass2.NoiseChannel.from_ljh(noise_path, ch_num=ch_num)
    noise_model = nch.model_noise(pulse_length=ch.n_samples)
    ch = ch.with_noise(noise_model)
    ```
  - or (Arrow IPC):
    ```python
    ch = mass2.Channel.from_arrow(pulse_arrow_path, ch_num=ch_num)
    nch = mass2.NoiseChannel.from_arrow(noise_arrow_path, ch_num=ch_num)
    noise_model = nch.model_noise(pulse_length=ch.n_samples)
    ch = ch.with_noise(noise_model)
    ```
  - Single-channel Arrow files without a `channel_number` column infer the channel number from `*_chan<N>` filenames.

### Metadata & Headers
- **`channel_metadata.parquet` removed**: Channel acquisition metadata is now read from `*_configuration.toml` (using capitalized keys such as `Timebase`, `Nsamples`, `Npresamples`, `SubFrameDivisions`, and `Channels`).
- **`ChannelHeader` -> `ChannelMetadata`**: Single-channel metadata is represented by `ChannelMetadata` without a 1-row Polars `DataFrame` wrapper.
- **Pre-loaded config / metadata**: `from_arrow` entry points accept optional pre-loaded configuration dictionaries or `ChannelMetadata` objects so batch loaders can parse `*_configuration.toml` once instead of per channel.


### CLI (`mass2main`)
- Added `--include` to specify an optional channel allowlist alongside `--exclude` (exclusions still take precedence if a channel appears in both).
- Updated Arrow folder detection to recognize rotating `*.arrows_timeorder` stream files in addition to Feather files.
