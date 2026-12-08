from copy import deepcopy

import geopandas as gpd
import pandas as pd
import pytest
from lxml import etree

from dep_coastlines.styles import (
    SHORELINES_LAYER,
    SLD_NAMESPACES,
    STYLES_FILE,
    shoreline_styles,
)

YEARS = range(1999, 2027)


@pytest.fixture(scope="module")
def template() -> pd.DataFrame:
    return gpd.read_file(STYLES_FILE)


@pytest.fixture(scope="module")
def styles(template) -> pd.DataFrame:
    return shoreline_styles(template, YEARS)


@pytest.fixture(scope="module")
def qml(styles) -> etree._Element:
    return etree.fromstring(_shoreline_style(styles, "styleQML").encode())


@pytest.fixture(scope="module")
def sld(styles) -> etree._Element:
    return etree.fromstring(_shoreline_style(styles, "styleSLD").encode())


def _shoreline_style(styles: pd.DataFrame, column: str) -> str:
    """The annual shorelines style in `column` of `styles`."""
    return styles.loc[styles.f_table_name == SHORELINES_LAYER, column].item()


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
    assert _shoreline_style(styles, "styleQML").startswith("<!DOCTYPE qgis")


def test_sld_has_a_rule_per_year_and_group(sld):
    names = [name.text for name in sld.iterfind(".//se:Rule/se:Name", SLD_NAMESPACES)]
    year_names = [name for name in names if name.isdigit()]
    assert year_names == [str(year) for year in YEARS] * 2


def test_sld_colours_run_along_inferno(sld):
    # The label rule has no name
    strokes = [
        rule.findtext(".//se:SvgParameter[@name='stroke']", "", SLD_NAMESPACES)
        for rule in sld.iterfind(".//se:Rule", SLD_NAMESPACES)
        if rule.findtext("se:Name", "", SLD_NAMESPACES).isdigit()
    ]
    assert strokes[0] == "#000004"
    assert strokes[len(YEARS) - 1] == "#fcffa4"


def test_other_layers_are_unchanged(template, styles):
    others = template.f_table_name != SHORELINES_LAYER
    pd.testing.assert_frame_equal(template.loc[others], styles.loc[others])


@pytest.mark.parametrize(
    "section",
    [
        "fieldConfiguration",
        "aliases",
        "editable",
        "labelOnTop",
        "attributetableconfig/columns/column",
    ],
)
def test_templates_hold_no_field_settings(template, section):
    # Field lists go stale as fields change, e.g. a dist_<year> per year
    for qml in template.styleQML:
        assert etree.fromstring(qml.encode()).find(section) is None


def test_change_layers_sort_by_largest_rate(template):
    others = template.loc[template.f_table_name != SHORELINES_LAYER, "styleQML"]
    for qml in others:
        config = etree.fromstring(qml.encode()).find("attributetableconfig")
        assert config is not None
        assert config.get("sortExpression") == 'abs("rate_time")'
        assert config.get("sortOrder") == "1"


def test_styles_file_is_found_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(gpd.read_file(STYLES_FILE)) == 5


@pytest.mark.parametrize("years", [[], [2020, 2020]])
def test_empty_or_repeated_years_raise(template, years):
    with pytest.raises(ValueError, match="distinct"):
        shoreline_styles(template, years)


def test_group_without_year_rules_raises(template):
    qml = etree.fromstring(_shoreline_style(template, "styleQML").encode())
    group = next(qml.iterfind(".//rule[@label='Good quality shorelines']"))
    for rule in group.findall("rule"):
        group.remove(rule)
    broken = template.copy()
    broken.loc[broken.f_table_name == SHORELINES_LAYER, "styleQML"] = etree.tostring(
        qml, encoding="unicode"
    )
    with pytest.raises(ValueError, match="Good quality shorelines"):
        shoreline_styles(broken, YEARS)


def test_every_sld_feature_type_style_is_rebuilt(template):
    sld = etree.fromstring(_shoreline_style(template, "styleSLD").encode())
    feature_style = next(sld.iterfind(".//se:FeatureTypeStyle", SLD_NAMESPACES))
    feature_style.addnext(deepcopy(feature_style))
    doubled = template.copy()
    doubled.loc[doubled.f_table_name == SHORELINES_LAYER, "styleSLD"] = etree.tostring(
        sld, encoding="unicode"
    )
    rebuilt = etree.fromstring(
        _shoreline_style(shoreline_styles(doubled, YEARS), "styleSLD").encode()
    )
    names = [
        rule.findtext("se:Name", "", SLD_NAMESPACES)
        for rule in rebuilt.iterfind(".//se:Rule", SLD_NAMESPACES)
    ]
    assert [name for name in names if name.isdigit()] == [str(y) for y in YEARS] * 4
