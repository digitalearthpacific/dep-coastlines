"""Download the MCRMP atoll maps of Pacific countries.

Continental downloads them itself; this is for using them on their own. See
:func:`dep_coastlines.lagoon_identification.download_mcrmp`.
"""

from pathlib import Path

from typer import Option, run

from dep_coastlines.lagoon_identification import download_mcrmp


def main(
    countries: list[str] = Option(
        [],
        help='Countries to download, e.g. "Marshall Islands" or '
        '"FrenchPolynesia-Tuamotu". All if none.',
    ),
    output_dir: Path = Path("data/mcrmp"),
    dataset_version: str = "1.1",
) -> None:
    """Download and unpack the MCRMP zips of Pacific countries."""
    download_mcrmp(output_dir, countries, dataset_version)


if __name__ == "__main__":
    run(main)
