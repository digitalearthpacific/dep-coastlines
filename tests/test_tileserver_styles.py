import json

import geopandas as gpd
import pandas as pd
import pytest

from dep_coastlines.styles import STYLES_FILE
from dep_coastlines.tileserver_styles import tileserver_styles, write_tileserver_styles

YEARS = range(1999, 2027)
RATE_LAYERS = [
    "Rates of change",
    "Hotspots Zoom 1",
    "Hotspots Zoom 2",
    "Hotspots Zoom 3",
]


@pytest.fixture(scope="module")
def template() -> pd.DataFrame:
    return gpd.read_file(STYLES_FILE)


@pytest.fixture(scope="module")
def styles(template) -> dict[str, dict]:
    return tileserver_styles(template, YEARS)


def _layer(style: dict, layer_id: str) -> dict:
    """The layer of `style` with the given id."""
    return next(layer for layer in style["layers"] if layer["id"] == layer_id)


@pytest.mark.parametrize("name", ["style", "shorelines_annual_style"])
def test_shorelines_have_a_colour_per_year(styles, name):
    colour = _layer(styles[name], "Annual shorelines")["paint"]["line-color"]
    stops = colour[3:]
    assert stops[::2] == list(YEARS)
    assert (stops[1], stops[-1]) == ("#000004", "#fcffa4")


@pytest.mark.parametrize("layer_id", RATE_LAYERS)
def test_rate_classes_match_the_qgis_styles(styles, layer_id):
    paint = _layer(styles["style"], layer_id)["paint"]
    # As listed in the QGIS legend
    limits = [-5, -3, -1, -0.5, -0.3, -0.01, 0.01, 0.3, 0.5, 1, 3, 5]
    assert paint["circle-color"][3::2] == limits
    assert paint["circle-color"][2::2] == [
        "#ca0020",
        "#da3c43",
        "#e97867",
        "#f5ad8d",
        "#f6cbb7",
        "#f7e8e2",
        "#ffffff",
        "#e5eef3",
        "#c0dcea",
        "#9bcae1",
        "#6baed2",
        "#3890c1",
        "#0571b0",
    ]
    assert paint["circle-radius"][3::2] == limits
    assert paint["circle-radius"][2::2] == [8, 7, 6, 5, 4, 3, 2, 3, 4, 5, 6, 7, 8]


def test_point_layers_cover_each_zoom_once(styles):
    zooms = sorted(
        (layer["minzoom"], layer["maxzoom"])
        for layer in styles["style"]["layers"]
        if layer["id"] in [*RATE_LAYERS, "Annual shorelines"]
    )
    assert zooms == [(0, 4), (4, 7), (7, 10), (10, 13), (13, 22)]


def test_missing_rate_classes_raise(template):
    broken = template.copy()
    broken.loc[broken.f_table_name == "rates_of_change", "styleSLD"] = "<empty/>"
    with pytest.raises(ValueError, match="rates_of_change"):
        tileserver_styles(broken, YEARS)


def test_files_are_named_after_the_geopackage(template, styles, tmp_path):
    paths = write_tileserver_styles(
        template, YEARS, tmp_path / "dep_ls_coastlines_0.9.1.gpkg"
    )
    assert [path.name for path in paths] == [
        "dep_ls_coastlines_0.9.1_style.json",
        "dep_ls_coastlines_0.9.1_rates_of_change_style.json",
        "dep_ls_coastlines_0.9.1_shorelines_annual_style.json",
    ]
    assert json.loads(paths[0].read_text()) == styles["style"]
