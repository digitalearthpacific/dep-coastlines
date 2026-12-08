"""QGIS styles for the continental GeoPackage."""

import uuid
from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import pandas as pd
from lxml import etree
from matplotlib import colormaps

STYLES_FILE = "dep_coastlines/styles.csv"
"""str: The QGIS styles of each continental layer, as a GeoPackage
`layer_styles` table. The year rules of `shorelines_annual` are a template,
rebuilt for the current years by :func:`shoreline_styles`."""

SHORELINES_LAYER = "shorelines_annual"
SLD_NAMESPACES = {
    "se": "http://www.opengis.net/se",
    "ogc": "http://www.opengis.net/ogc",
}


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
    """
    colours = _inferno_colours(len(years))
    output = styles.copy()
    is_shorelines = output.f_table_name == SHORELINES_LAYER
    output.loc[is_shorelines, "styleQML"] = output.loc[is_shorelines, "styleQML"].map(
        lambda qml: _qml_with_years(qml, years, colours)
    )
    output.loc[is_shorelines, "styleSLD"] = output.loc[is_shorelines, "styleSLD"].map(
        lambda sld: _sld_with_years(sld, years, colours)
    )
    return output


def _inferno_colours(count: int) -> list[tuple[int, int, int]]:
    """`count` RGB colours spread evenly along the inferno colour ramp."""
    ramp = colormaps["inferno"](np.linspace(0, 1, count))[:, :3]
    return [
        (int(red), int(green), int(blue)) for red, green, blue in np.round(ramp * 255)
    ]


def _qml_with_years(
    qml: str, years: Sequence[int], colours: list[tuple[int, int, int]]
) -> str:
    """Rebuild the year rules of a QML style, renumbering its symbols."""
    root = etree.fromstring(qml.encode())
    rules = _find(root, "renderer-v2/rules")
    symbols = _find(root, "renderer-v2/symbols")
    old_symbols = {symbol.get("name"): symbol for symbol in symbols}

    # Replace each group's year rules with copies of its first year rule
    year_colours: dict[etree._Element, tuple[int, int, int]] = {}
    for group in rules.iterfind("rule"):
        children = group.findall("rule")
        for child in children:
            group.remove(child)
        for year, colour in zip(years, colours):
            rule = deepcopy(children[0])
            rule.set("label", str(year))
            rule.set("filter", f"\"year\" = '{year}'")
            rule.set("key", f"{{{uuid.uuid4()}}}")
            group.append(rule)
            year_colours[rule] = colour

    # Give every rule its own symbol, numbered in rule order
    for symbol in list(symbols):
        symbols.remove(symbol)
    for number, rule in enumerate(rules.iter("rule")):
        symbol = deepcopy(old_symbols[rule.get("symbol")])
        symbol.set("name", str(number))
        rule.set("symbol", str(number))
        if rule in year_colours:
            _set_qml_line_colour(symbol, year_colours[rule])
        symbols.append(symbol)

    # Serialising the tree, not the root, keeps the DOCTYPE
    return etree.tostring(root.getroottree(), encoding="unicode")


def _set_qml_line_colour(symbol: etree._Element, rgb: tuple[int, int, int]) -> None:
    """Set the line colour of a QML symbol. QGIS stores it twice, as an
    Option and as a prop."""
    value = ",".join(str(channel) for channel in rgb) + ",255"
    for option in symbol.iterfind(".//Option[@name='line_color']"):
        option.set("value", value)
    for prop in symbol.iterfind(".//prop[@k='line_color']"):
        prop.set("v", value)


def _sld_with_years(
    sld: str, years: Sequence[int], colours: list[tuple[int, int, int]]
) -> str:
    """Rebuild the year rules of an SLD style.

    SLD rules are not nested, so each group is a run of year rules
    following the group's own rule.
    """
    root = etree.fromstring(sld.encode())
    for run in _year_rule_runs(root):
        template = run[0]
        parent = template.getparent()
        assert parent is not None
        position = parent.index(template)
        for rule in run:
            parent.remove(rule)
        for offset, (year, colour) in enumerate(zip(years, colours)):
            rule = deepcopy(template)
            _set_sld_year(rule, year, colour)
            parent.insert(position + offset, rule)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8").decode()


def _year_rule_runs(root: etree._Element) -> list[list[etree._Element]]:
    """Each run of consecutive SLD rules named with a year."""
    runs: list[list[etree._Element]] = []
    previous_was_year = False
    for rule in root.iterfind(".//se:Rule", SLD_NAMESPACES):
        is_year = rule.findtext("se:Name", "", SLD_NAMESPACES).isdigit()
        if is_year and previous_was_year:
            runs[-1].append(rule)
        elif is_year:
            runs.append([rule])
        previous_was_year = is_year
    return runs


def _set_sld_year(rule: etree._Element, year: int, rgb: tuple[int, int, int]) -> None:
    """Set the name, title, year filter and stroke colour of an SLD rule."""
    for path in [
        "se:Name",
        "se:Description/se:Title",
        ".//ogc:PropertyIsEqualTo[ogc:PropertyName='year']/ogc:Literal",
    ]:
        _find(rule, path).text = str(year)
    stroke = _find(rule, ".//se:SvgParameter[@name='stroke']")
    stroke.text = "#{:02x}{:02x}{:02x}".format(*rgb)


def _find(element: etree._Element, path: str) -> etree._Element:
    """The first element at `path`, raising an error if there is none."""
    found = element.find(path, SLD_NAMESPACES)
    if found is None:
        raise ValueError(f"No {path} in the {element.tag} style element.")
    return found
