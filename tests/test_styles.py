import geopandas as gpd
import pandas as pd
import pytest
from lxml import etree

from dep_coastlines.styles import STYLES_FILE, shoreline_styles

YEARS = range(1999, 2027)


@pytest.fixture(scope="module")
def template() -> pd.DataFrame:
    return gpd.read_file(STYLES_FILE)


@pytest.fixture(scope="module")
def styles(template) -> pd.DataFrame:
    return shoreline_styles(template, YEARS)


@pytest.fixture(scope="module")
def qml(styles) -> etree._Element:
    text = styles.loc[styles.f_table_name == "shorelines_annual", "styleQML"].item()
    return etree.fromstring(text.encode())


@pytest.fixture(scope="module")
def sld(styles) -> etree._Element:
    text = styles.loc[styles.f_table_name == "shorelines_annual", "styleSLD"].item()
    return etree.fromstring(text.encode())


def _year_symbols(qml: etree._Element, group_label: str) -> dict[str, dict[str, str]]:
    """The symbol properties of each year rule under `group_label`, by year."""
    symbols = {
        symbol.get("name"): {
            prop.get("k", ""): prop.get("v", "") for prop in symbol.iterfind(".//prop")
        }
        for symbol in qml.iterfind(".//symbols/symbol")
    }
    group = next(qml.iterfind(f".//rule[@label='{group_label}']"))
    return {
        rule.get("label", ""): symbols[rule.get("symbol")]
        for rule in group.iterfind("rule")
    }


def test_each_group_has_a_qml_rule_per_year(qml):
    for group in ["Good quality shorelines", "Low quality shorelines"]:
        assert list(_year_symbols(qml, group)) == [str(year) for year in YEARS]


def test_qml_rules_filter_on_their_year(qml):
    rule = next(qml.iterfind(".//rule[@label='2026']"))
    assert rule.get("filter") == "\"year\" = '2026'"


def test_qml_colours_run_along_inferno(qml):
    symbols = _year_symbols(qml, "Good quality shorelines")
    assert symbols["1999"]["line_color"] == "0,0,4,255"
    assert symbols["2026"]["line_color"] == "252,255,164,255"


def test_qml_symbols_are_unique(qml):
    names = [symbol.get("name") for symbol in qml.iterfind(".//symbols/symbol")]
    assert len(names) == len(set(names))


def test_low_quality_years_stay_dashed(qml):
    for symbol in _year_symbols(qml, "Low quality shorelines").values():
        assert symbol["line_style"] == "dash"
        assert symbol["line_width"] == "0.4"


def test_qml_keeps_doctype(styles):
    text = styles.loc[styles.f_table_name == "shorelines_annual", "styleQML"].item()
    assert text.startswith("<!DOCTYPE qgis")


def test_sld_has_a_rule_per_year_and_group(sld):
    namespaces = {"se": "http://www.opengis.net/se"}
    names = [name.text for name in sld.iterfind(".//se:Rule/se:Name", namespaces)]
    year_names = [name for name in names if name.isdigit()]
    assert year_names == [str(year) for year in YEARS] * 2


def test_sld_colours_run_along_inferno(sld):
    namespaces = {"se": "http://www.opengis.net/se"}
    # The label rule has no name
    strokes = [
        rule.find(".//se:SvgParameter[@name='stroke']", namespaces).text
        for rule in sld.iterfind(".//se:Rule", namespaces)
        if rule.findtext("se:Name", "", namespaces).isdigit()
    ]
    assert strokes[0] == "#000004"
    assert strokes[len(YEARS) - 1] == "#fcffa4"


def test_other_layers_are_unchanged(template, styles):
    others = template.f_table_name != "shorelines_annual"
    pd.testing.assert_frame_equal(template.loc[others], styles.loc[others])


@pytest.mark.parametrize(
    "section",
    ["fieldConfiguration", "aliases", "editable", "labelOnTop", "attributetableconfig"],
)
def test_templates_hold_no_field_settings(template, section):
    # Field lists go stale as fields change, e.g. a dist_<year> per year
    for qml in template.styleQML:
        assert etree.fromstring(qml.encode()).find(section) is None
