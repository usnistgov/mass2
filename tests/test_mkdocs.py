import pathlib
import pytest

from mktestdocs import check_md_file

"""
Run tests in which we search for every markdown file in and under the `docs/` directory,
and check it for runnable python, and be sure that mktestdocs is happy.

See https://github.com/koaning/mktestdocs for where this script comes from.

Note the use of `ids=str`, makes for pretty output
"""

DOCS_DIR = pathlib.Path(__file__).parents[1] / "docs"

# Match by filename (e.g., "energy_calibration.md") or relative path under docs/
SKIP_LIST = {
    "energy_calibration.md",
    "api_changes.md",
}

doc_params = []
for fpath in sorted(DOCS_DIR.glob("**/*.md")):
    rel_name = fpath.relative_to(DOCS_DIR).as_posix()
    if fpath.name in SKIP_LIST or rel_name in SKIP_LIST:
        doc_params.append(
            pytest.param(
                fpath,
                marks=pytest.mark.skip(reason="Listed in SKIP_LIST"),
            )
        )
    else:
        doc_params.append(pytest.param(fpath))


@pytest.mark.parametrize("fpath", doc_params, ids=str)
def test_files_good(fpath):
    print(f"Testing {fpath}")
    check_md_file(fpath=fpath, memory=True)
