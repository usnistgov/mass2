import copy
import glob
import numpy as np
import os
import pickle
import struct
from packaging.version import Version
import tzlocal
import pulsedata

from mass2 import LJHFile

EXAMPLE_HEADERS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "ljh_example_headers", "*.ljh")))


def test_read_header():
    """Make sure the files in ljh_example_headers/ have headers that get parsed."""
    assert len(EXAMPLE_HEADERS) > 0
    for file in EXAMPLE_HEADERS:
        header_d, _, _ = LJHFile.read_header(file)
        assert 200 == header_d["Total Samples"]
        assert 100 == header_d["Presamples"]
        version = Version(header_d["Save File Format Version"])
        assert version >= Version("2.0.0")
        assert header_d["Timestamp offset (s)"] > 1.0e9


def test_ljh_all_versions(tmp_path):  # noqa: PLR0914
    """Generate fake LJH files using the Version 2.0, 2.1, and 2.2 headers found in ljh_example_headers/
    Fill them with random pulse data and equally-spaced timestamps and rowcounts. Check that they are read
    back correctly."""
    rng = np.random.default_rng(100)
    npulse = 101
    nsamples = 200
    times_microsec = np.linspace(0, 8000000, npulse, dtype=np.uint64)
    rowcount = np.linspace(0, 250000, npulse, dtype=np.uint64)
    pulses = rng.integers(1000, 29000, size=(npulse, nsamples), dtype=np.uint16)
    v200 = Version("2.0.0")
    v210 = Version("2.1.0")
    v220 = Version("2.2.0")
    for filename in EXAMPLE_HEADERS:
        template_file = LJHFile.open(filename)
        assert nsamples == template_file.nsamples
        npre = 100
        time_offset = round(template_file.header["Timestamp offset (s)"] * 1e6)
        version = Version(template_file.header["Save File Format Version"])
        if "Dastard" not in template_file.header["Software Version"]:
            npre += 3
        assert npre == template_file.npresamples

        # Create a temporary LJH file using the header from tests/core/ljh_example_headers, with
        # npulse records of length nsamples,
        _, basename = os.path.split(filename)
        created_path = str(tmp_path / basename)
        with open(created_path, "wb") as fp:
            fp.write(template_file.header_string.encode("utf-8"))
            if version == v200:
                for i in range(npulse):
                    t_ms = times_microsec[i] // 1000
                    b = struct.pack("<hI", 0, t_ms)
                    fp.write(b)
                    fp.write(pulses[i].tobytes())
            elif version == v210:
                for i in range(npulse):
                    t_ms = times_microsec[i] // 1000
                    b = struct.pack("<BBI", 0, 0, t_ms)
                    fp.write(b)
                    fp.write(pulses[i].tobytes())
            elif version == v220:
                for i in range(npulse):
                    b = struct.pack("<QQ", rowcount[i], time_offset + times_microsec[i])
                    fp.write(b)
                    fp.write(pulses[i].tobytes())

        file = LJHFile.open(created_path)
        assert nsamples == file.nsamples
        npre = 100
        if "Dastard" not in file.header["Software Version"]:
            npre += 3
        assert npre == file.npresamples

        assert np.all(file.datatimes_raw == times_microsec + time_offset)
        if version == v220:
            assert np.all(file.subframecount == rowcount)
        for i in range(npulse):
            assert np.all(file.read_trace(i) == pulses[i, :])

        # Check that the dataframe values are also correct
        df, _ = file.to_polars(keep_posix_usec=True, keep_raw_pulses=True)
        print(df.columns)
        assert np.all(df["pulse"].to_numpy() == pulses)
        if version == v220:
            assert np.all(df["subframecount"].to_numpy() == rowcount)
        assert np.all(df["posix_usec"].to_numpy() == times_microsec + time_offset)

        s0 = df["timestamp"]
        s1 = s0.dt.convert_time_zone(tzlocal.get_localzone_name())
        assert (s0 == s1).all()


def test_pickle_ljh_2_0(tmp_path):
    """Pickling an LJH 2.0 file object must give an equivalent object."""
    src = pulsedata.pulse_noise_ljh_pairs["regression"].pulse_folder / "20150813_regression_pulse_chan1.ljh"
    path = tmp_path / "v20_chan1.ljh"
    path.write_bytes(src.read_bytes().replace(b"Save File Format Version: 2.1.0", b"Save File Format Version: 2.0.0"))
    f = LJHFile.open(str(path))
    assert f.ljh_version == Version("2.0.0")
    for g in (pickle.loads(pickle.dumps(f)), copy.deepcopy(f)):
        assert g.npulses == f.npulses
        assert np.array_equal(g.datatimes_raw, f.datatimes_raw)
        assert np.array_equal(g.read_trace(3), f.read_trace(3))
