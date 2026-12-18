from __future__ import annotations

from typing import Any

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChannelMetadata:
    """Metadata about a single Channel, of the sort read from LJH file headers, Arrows configuration.TOML, or similar."""

    description: str  # filename or date/run number, etc
    data_source: str | None  # complete file path, if read from a file
    ch_num: int
    frametime_s: float
    n_presamples: int
    n_samples: int
    subframediv: int | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)
    pulse_data_sources: tuple[str | None, ...] | None = field(default=None, repr=False)
    noise_data_source: str | None = field(default=None, repr=False)

    def leaf_data_sources(self) -> tuple[str | None, ...]:
        """Leaf file paths behind this header's raw data, or `(data_source,)` if not itself a concatenation."""
        if self.pulse_data_sources is not None:
            return self.pulse_data_sources
        return (self.data_source,)
