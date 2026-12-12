"""
mass2main

A script to start an iPython session with all LJH files in the current directory pre-loaded
"""

from IPython import start_ipython
import argparse
import os
import numpy as np
import scipy as sp
import pylab as plt
import polars as pl
from pathlib import Path
import mass2


def load_pulse_files(
    directory: str | Path, limit: int | None, include_ch_nums: list[int] | None, exclude_ch_nums: list[int] | None
) -> mass2.core.Channels:
    """Load Arrow or LJH files from the given directory,
    excluding any channels in exclude_ch_nums and including no more than `limit`."""
    if has_arrow_data(directory):
        return mass2.core.Channels.from_arrow_folder(
            directory, limit=limit, include_ch_nums=include_ch_nums, exclude_ch_nums=exclude_ch_nums
        )
    data = mass2.core.Channels.from_ljh_folder(
        directory, limit=limit, include_ch_nums=include_ch_nums, exclude_ch_nums=exclude_ch_nums
    )
    return data


def has_arrow_data(data_dir: str | Path) -> bool:
    data_dir = Path(data_dir)
    arrow_files = data_dir.glob("*_chan*.arrow*")
    return len(list(arrow_files)) > 0


def main() -> None:
    """Parse command-line arguments, load LJH files, and start an iPython session."""
    parser = argparse.ArgumentParser(
        description="Start a mass2 ipython session by loading a set of Arrow or LJH files",
        # epilog="Channels will be excluded if in both the excluded and included lists."
    )
    parser.add_argument("dir", type=str, nargs="?", default=".", help="directory to find LJH files (default: current directory)")

    parser.add_argument("--include", metavar="ch", type=int, nargs="*", help="An optional list of channel numbers to include")
    parser.add_argument("-l", "--limit", type=int, default=None, help="load only LIMIT files (default: load all)")
    parser.add_argument("--exclude", metavar="ch", type=int, nargs="*", help="An optional list of channel numbers to exclude")
    parser.add_argument("-v", "--verbose", action="store_true", help="print arguments to terminal (default: False)")
    parser.add_argument(
        "-n",
        "--no-ipython",
        action="store_true",
        help="list files that could be loaded, then quit without running ipython (default: False)",
    )

    args = parser.parse_args()

    if args.verbose:
        print(f"Loading LJH files from directory: {args.dir}")
        if args.dir == ".":
            print(f" = {os.path.abspath(args.dir)}")
        print(f"Including channels in {args.include}")
        print(f"Excluding channels in {args.exclude}")
    data = load_pulse_files(args.dir, limit=args.limit, include_ch_nums=args.include, exclude_ch_nums=args.exclude)

    print("*" * 75)
    print(f"* Object 'data' is loaded with {len(data.channels)} channels available")
    print("*" * 75)
    if args.no_ipython:
        print("No ipython session started because of the no-ipython command-line argument.")
        return

    print("Launching mass2 IPython environment.")
    print("Importing mass2, numpy as np, scipy as sp, pylab as plt, polars as pl...")
    imports = {
        "mass2": mass2,
        "pl": pl,
        "sp": sp,
        "np": np,
        "plt": plt,
        "data": data,
    }
    start_ipython(argv=[], user_ns=imports)  # Launch IPython without parsing command-line arguments


if __name__ == "__main__":
    main()
