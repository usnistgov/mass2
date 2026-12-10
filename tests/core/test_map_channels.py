import pytest
import polars as pl

from mass2 import Channels, Channel
from mass2.core.channel import BadChannel, ChannelHeader
from mass2.core.channels import map_channels


def _identity_channel(ch: Channel) -> Channel:
    # Replace with a real lightweight Channel transformation or method on Channel
    return ch


def _failing_channel(ch: Channel) -> Channel:
    raise ValueError(f"boom on channel {ch}")


@pytest.mark.parametrize("use_multiprocessing", [False, True])
def test_map_channels_with_real_channels(use_multiprocessing):
    # Build 2-3 real Channel objects using your repo's standard constructor/helper
    channels: dict[int, Channel] = {}
    for cnum in (1, 2):
        header = ChannelHeader("dummy", "no source", cnum, 1e-5, 500, 1000, pl.DataFrame())
        ch = Channel(pl.DataFrame(), header, 100)
        channels[cnum] = ch

    chs = Channels(channels=channels, description="real channel test")

    out = map_channels(
        chs,
        _identity_channel,
        use_multiprocessing=use_multiprocessing,
        max_workers=2,
    )

    assert list(out.channels.keys()) == [1, 2]
    assert out.bad_channels == {}
    assert out.description == "real channel test"


def _make_channels(
    cnums: tuple[int, ...] = (1, 2, 3),
    bad_channels: list[int] | None = None,
) -> Channels:
    channels: dict[int, Channel] = {}
    for cnum in cnums:
        header = ChannelHeader("dummy", "no source", cnum, 1e-5, 500, 1000, pl.DataFrame())
        channels[cnum] = Channel(pl.DataFrame(), header, 100)
    data = Channels(
        channels=channels,
        description="real channel test",
    )
    if bad_channels is not None:
        for ch_num in bad_channels:
            data = data.set_bad(ch_num, f"bad channel {ch_num}")
    return data


def _fail_on_ch2(ch: Channel) -> Channel:
    if ch.header.ch_num == 2:
        return _failing_channel(ch)
    return _identity_channel(ch)


@pytest.mark.parametrize("use_multiprocessing", [False, True])
def test_map_channels_partial_failure_records_bad_channels(use_multiprocessing):
    chs = _make_channels((0, 1, 2, 3), bad_channels=[0])

    assert list(chs.channels.keys()) == [1, 2, 3]
    assert set(chs.bad_channels.keys()) == {0}
    assert isinstance(chs.bad_channels[0], BadChannel)

    out = map_channels(
        chs,
        _fail_on_ch2,
        allow_throw=False,
        use_multiprocessing=use_multiprocessing,
        max_workers=2,
    )

    assert list(out.channels.keys()) == [1, 3]
    assert set(out.bad_channels.keys()) == {0, 2}
    assert isinstance(out.bad_channels[2], BadChannel)


@pytest.mark.parametrize("use_multiprocessing", [False, True])
def test_map_channels_allow_throw(use_multiprocessing):
    chs = _make_channels((1, 2))

    with pytest.raises(ValueError, match="boom on channel"):
        map_channels(
            chs,
            _failing_channel,
            allow_throw=True,
            use_multiprocessing=use_multiprocessing,
            max_workers=2,
        )


def _interrupt_channel(ch: Channel) -> Channel:
    raise KeyboardInterrupt("interrupted during channel processing")


@pytest.mark.parametrize("use_multiprocessing", [False, True])
def test_map_channels_keyboard_interrupt_not_swallowed(use_multiprocessing):
    chs = _make_channels((1, 2))

    with pytest.raises(KeyboardInterrupt, match="interrupted during channel processing"):
        map_channels(
            chs,
            _interrupt_channel,
            allow_throw=False,
            use_multiprocessing=use_multiprocessing,
            max_workers=2,
        )
