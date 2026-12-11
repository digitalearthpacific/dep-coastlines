"""Download MCRMP atoll geomorphology shapefiles for Pacific countries.

MCRMP "Atolls of the World" (Andréfouët et al. 2023) is published on IRD's
DataSuds, a Dataverse server, under CC BY-NC-SA 4.0. Pacific countries are in
two of its datasets: "Atolls of Pacific Ocean"
(https://doi.org/10.23708/OS20O0) and "Atolls of France"
(https://doi.org/10.23708/LHTEVZ), which has New Caledonia, French Polynesia
and Wallis and Futuna. Each country (or island group) is one zip of
shapefiles, one per atoll. Each zip is unpacked to a folder named after it,
e.g. "Marshall Islands-29". Countries already on disk are skipped.
"""

import json
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from typer import Option, run

SERVER = "https://dataverse.ird.fr"


def main(
    countries: list[str] = Option(
        [],
        help='Countries to download, e.g. "Marshall Islands" or '
        '"FrenchPolynesia-Tuamotu". All if none.',
    ),
    output_dir: Path = Path("data/mcrmp"),
    dataset_version: str = "1.1",
) -> None:
    """Download and unpack the MCRMP zips for Pacific countries.

    Args:
        countries: Country names as in the zip names, without the atoll
            count (e.g. "Kiribati" for "Kiribati-24.zip"). All if empty.
        output_dir: Folder to unpack each country's zip into.
        dataset_version: Version of both datasets to download, so results
            don't change if they are updated.
    """
    files = list_country_zips(dataset_version)
    unknown = set(countries) - set(files)
    if unknown:
        raise ValueError(
            f"Unknown countries {sorted(unknown)}; choose from {sorted(files)}"
        )

    for country, (file_id, zip_name) in files.items():
        if countries and country not in countries:
            continue
        country_dir = output_dir / Path(zip_name).stem
        if country_dir.exists():
            print(f"{country}: already in {country_dir}")
            continue
        with urlopen(f"{SERVER}/api/access/datafile/{file_id}") as response:
            zipfile.ZipFile(BytesIO(response.read())).extractall(country_dir)
        print(f"{country}: downloaded to {country_dir}")


def list_country_zips(dataset_version: str) -> dict[str, tuple[int, str]]:
    """File id and zip name of each country in both datasets, by country name."""
    # Atolls of Pacific Ocean, and Atolls of France
    dataset_dois = ["doi:10.23708/OS20O0", "doi:10.23708/LHTEVZ"]
    zips = {}
    for doi in dataset_dois:
        url = (
            f"{SERVER}/api/datasets/:persistentId/versions/{dataset_version}"
            f"?persistentId={doi}"
        )
        with urlopen(url) as response:
            files = json.load(response)["data"]["files"]
        for file in files:
            name = file["dataFile"]["filename"]
            if name.endswith(".zip"):
                # e.g. "Marshall Islands-29.zip" is Marshall Islands, with 29 atolls
                country = name.removesuffix(".zip").rsplit("-", 1)[0]
                zips[country] = (file["dataFile"]["id"], name)
    return zips


if __name__ == "__main__":
    run(main)
