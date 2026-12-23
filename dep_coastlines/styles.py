"""QGIS styles for the continental GeoPackage."""

import uuid
from collections.abc import Sequence
from copy import deepcopy
from functools import partial
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from matplotlib import colormaps
from matplotlib.colors import to_hex

STYLES_FILE = Path(__file__).with_name("styles.csv")
"""Path: The QGIS styles of each continental layer, as a GeoPackage
`layer_styles` table. The year rules of `shorelines_annual` are a template,
rebuilt for the current years by :func:`shoreline_styles`."""

SHORELINES_LAYER = "shorelines_annual"
SLD_NAMESPACES = {
    "se": "http://www.opengis.net/se",
    "ogc": "http://www.opengis.net/ogc",
}

Colour = tuple[float, float, float]
"""An RGB colour, each channel from 0 to 1."""


def shoreline_styles(styles: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Rebuild the year rules of the annual shorelines style for `years`.

    Each group of year rules (good and low quality shorelines) is replaced
    by one rule per year, copied from the group's first year rule. Colours
    run along the inferno colour ramp, from the first year to the last.

    Args:
        styles: The styles table, as read from :data:`STYLES_FILE`.
        years: The years of shorelines, in order.

    Returns:
        A copy of `styles` with the QML and SLD of the annual shorelines
        rebuilt. Other layers are unchanged.

    Raises:
        ValueError: If `years` is empty or repeats a year.
    """
    if not years or len(set(years)) != len(years):
        raise ValueError(f"Years must be distinct and not empty, not {years}.")
    colours = _inferno_colours(years)
    output = styles.copy()
    is_shorelines = output.f_table_name == SHORELINES_LAYER
    for column, rebuild in [
        ("styleQML", _qml_with_years),
        ("styleSLD", _sld_with_years),
    ]:
        output.loc[is_shorelines, column] = output.loc[is_shorelines, column].map(
            partial(rebuild, colours=colours)
        )
    return output


def _inferno_colours(years: Sequence[int]) -> dict[str, Colour]:
    """An RGB colour (0 to 1) for each year, spread evenly along the inferno
    colour ramp. Keyed by year, as styles name their year rules."""
    ramp = colormaps["inferno"](np.linspace(0, 1, len(years)))
    return {str(year): tuple(rgba[:3]) for year, rgba in zip(years, ramp)}


def _qml_with_years(qml: str, colours: dict[str, Colour]) -> str:
    """Rebuild the year rules of a QML style, renumbering its symbols."""
    root = etree.fromstring(qml.encode())
    rules = _find(root, "renderer-v2/rules")
    symbols = _find(root, "renderer-v2/symbols")
    old_symbols = {symbol.get("name"): symbol for symbol in symbols}

    # Replace each group's year rules with copies of its first year rule
    for group in rules.iterfind("rule"):
        children = group.findall("rule")
        if not children:
            raise ValueError(f"The {group.get('label')} rule has no year rules.")
        for child in children:
            group.remove(child)
        for year in colours:
            rule = deepcopy(children[0])
            rule.set("label", year)
            rule.set("filter", f"\"year\" = '{year}'")
            rule.set("key", f"{{{uuid.uuid4()}}}")
            group.append(rule)

    # Give every rule its own symbol, numbered in rule order
    for symbol in list(symbols):
        symbols.remove(symbol)
    for number, rule in enumerate(rules.iter("rule")):
        symbol = deepcopy(old_symbols[rule.get("symbol")])
        symbol.set("name", str(number))
        rule.set("symbol", str(number))
        if rule.get("label") in colours:
            _set_qml_line_colour(symbol, colours[rule.get("label", "")])
        symbols.append(symbol)

    # Serialising the tree, not the root, keeps the DOCTYPE
    return etree.tostring(root.getroottree(), encoding="unicode")


def _set_qml_line_colour(symbol: etree._Element, rgb: Colour) -> None:
    """Set the line colour of a QML symbol. QGIS stores it twice, as an
    Option and as a prop."""
    value = ",".join(str(round(channel * 255)) for channel in rgb) + ",255"
    for option in symbol.iterfind(".//Option[@name='line_color']"):
        option.set("value", value)
    for prop in symbol.iterfind(".//prop[@k='line_color']"):
        prop.set("v", value)


def _sld_with_years(sld: str, colours: dict[str, Colour]) -> str:
    """Rebuild the year rules of an SLD style.

    SLD rules are not nested, so each group is a run of year rules
    following the group's own rule. Each run is replaced by copies of its
    first rule.
    """
    root = etree.fromstring(sld.encode())
    for feature_style in root.iterfind(".//se:FeatureTypeStyle", SLD_NAMESPACES):
        rules = list(feature_style.iterfind("se:Rule", SLD_NAMESPACES))
        for is_year, run in groupby(rules, key=_is_year_rule):
            if not is_year:
                continue
            old_rules = list(run)
            for year, colour in colours.items():
                rule = deepcopy(old_rules[0])
                _set_sld_year(rule, year, colour)
                old_rules[0].addprevious(rule)
            for rule in old_rules:
                feature_style.remove(rule)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8").decode()


def _is_year_rule(rule: etree._Element) -> bool:
    """Whether an SLD rule is named with a year."""
    return rule.findtext("se:Name", "", SLD_NAMESPACES).isdigit()


def _set_sld_year(rule: etree._Element, year: str, rgb: Colour) -> None:
    """Set the name, title, year filter and stroke colour of an SLD rule."""
    for path in [
        "se:Name",
        "se:Description/se:Title",
        ".//ogc:PropertyIsEqualTo[ogc:PropertyName='year']/ogc:Literal",
    ]:
        _find(rule, path).text = year
    _find(rule, ".//se:SvgParameter[@name='stroke']").text = to_hex(rgb)


def _find(element: etree._Element, path: str) -> etree._Element:
    """The first element at `path`, raising an error if there is none."""
    found = element.find(path, SLD_NAMESPACES)
    if found is None:
        raise ValueError(f"No {path} in the {element.tag} style element.")
    return found
