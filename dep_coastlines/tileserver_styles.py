"""Map styles for the tileserver, made from the QGIS styles.

The styles follow the `MapLibre style specification
<https://maplibre.org/maplibre-style-spec/>`_. Colours and rate of change
classes come from the QGIS styles, so both show the same thing. Settings the
QGIS styles have no match for, such as zoom levels, are set here.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from lxml import etree
from matplotlib.colors import to_hex

from dep_coastlines.styles import SHORELINES_LAYER, SLD_NAMESPACES, inferno_colours

RATES_LAYER = "rates_of_change"

Zooms = tuple[int, int]
"""The lowest and highest zoom levels a layer is shown at."""

ALL_ZOOMS: Zooms = (0, 22)


def write_tileserver_styles(
    styles: pd.DataFrame, years: Sequence[int], output_gpkg: Path
) -> list[Path]:
    """Write the tileserver styles next to the continental GeoPackage.

    Args:
        styles: The styles table, as read from
            :data:`dep_coastlines.styles.STYLES_FILE`.
        years: The years of shorelines, in order.
        output_gpkg: The continental GeoPackage. Style files are named after
            it, e.g. `dep_ls_coastlines_0.9.1_style.json`.

    Returns:
        The files written.
    """
    paths = []
    for name, style in tileserver_styles(styles, years).items():
        path = output_gpkg.parent / f"{output_gpkg.stem}_{name}.json"
        path.write_text(json.dumps(style, indent=2) + "\n")
        paths.append(path)
    return paths


def tileserver_styles(styles: pd.DataFrame, years: Sequence[int]) -> dict[str, dict]:
    """Make the tileserver styles.

    Args:
        styles: As for :func:`write_tileserver_styles`.
        years: As for :func:`write_tileserver_styles`.

    Returns:
        The style of all layers together (`style`), of rates of change only
        (`rates_of_change_style`) and of annual shorelines only
        (`shorelines_annual_style`).
    """
    # Hotspots are shown when zoomed out, then rates of change, then shorelines
    hotspot_zooms = {
        "hotspots_zoom_3": (7, 10),
        "hotspots_zoom_2": (4, 7),
        "hotspots_zoom_1": (0, 4),
    }
    return {
        "style": _style(
            "Digital Earth Pacific Coastlines",
            [
                *_shoreline_layers(years, (13, 22)),
                _shoreline_labels((13, 22)),
                _rate_circles(styles, RATES_LAYER, "Rates of change", (10, 13)),
                _rate_labels((10, 13)),
                *(
                    _rate_circles(styles, layer, layer.replace("_", " ").title(), zooms)
                    for layer, zooms in hotspot_zooms.items()
                ),
            ],
        ),
        "rates_of_change_style": _style(
            "Digital Earth Pacific Rates of Change",
            [
                _rate_circles(styles, RATES_LAYER, "Rates of change", ALL_ZOOMS),
                _rate_labels(ALL_ZOOMS),
            ],
        ),
        "shorelines_annual_style": _style(
            "Digital Earth Pacific Annual Shorelines",
            _shoreline_layers(years, ALL_ZOOMS),
        ),
    }


def _style(name: str, layers: list[dict]) -> dict:
    """A style showing `layers`, drawn in order."""
    return {
        "version": 8,
        "name": name,
        "glyphs": "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
        # The "coastlines" tiles in the tileserver's config.json
        "sources": {"coastlines": {"type": "vector", "url": "pmtiles://coastlines"}},
        "layers": layers,
    }


def _layer(layer_id: str, layer_type: str, source_layer: str, zooms: Zooms) -> dict:
    """The settings every layer has."""
    return {
        "id": layer_id,
        "type": layer_type,
        "minzoom": zooms[0],
        "maxzoom": zooms[1],
        "source": "coastlines",
        "source-layer": source_layer,
    }


def _shoreline_layers(years: Sequence[int], zooms: Zooms) -> list[dict]:
    """Annual shorelines coloured by year, with uncertain ones dashed and
    drawn below the others."""
    stops = [
        value
        for year, colour in inferno_colours(years).items()
        for value in (int(year), to_hex(colour))
    ]
    line_colour = ["interpolate", ["linear"], ["get", "year"], *stops]
    return [
        _layer("Annual shorelines (uncertain)", "line", SHORELINES_LAYER, zooms)
        | {
            "filter": ["!=", "certainty", "good"],
            "paint": {
                "line-color": line_colour,
                "line-width": 2.0,
                "line-opacity": 0.8,
                "line-dasharray": [4, 4],
            },
        },
        _layer("Annual shorelines", "line", SHORELINES_LAYER, zooms)
        | {
            "filter": ["==", "certainty", "good"],
            "paint": {
                "line-color": line_colour,
                "line-width": 2.5,
                "line-opacity": 1,
            },
        },
    ]


def _shoreline_labels(zooms: Zooms) -> dict:
    """The year of each shoreline, written along it."""
    return _layer("Annual shorelines labels", "symbol", SHORELINES_LAYER, zooms) | {
        "layout": {
            "text-field": "{year}",
            "symbol-placement": "line",
            "text-size": 12,
        },
        "paint": {
            "text-color": "white",
            "text-halo-color": "#444444",
            "text-halo-width": 2,
        },
    }


def _rate_circles(
    styles: pd.DataFrame, source_layer: str, layer_id: str, zooms: Zooms
) -> dict:
    """Points coloured by rate of change, and larger for faster change."""
    limits, colours = _rate_classes(styles, source_layer)
    # Smallest for the middle class (no change), one pixel more for each
    # class away from it
    middle = len(colours) // 2
    radii = [2 + abs(number - middle) for number in range(len(colours))]
    return _layer(layer_id, "circle", source_layer, zooms) | {
        "filter": _significant(),
        "paint": {
            "circle-color": _step(limits, colours),
            "circle-radius": _step(limits, radii),
        },
    }


def _rate_labels(zooms: Zooms) -> dict:
    """The rate of change of each point and its 95% confidence interval."""

    def one_decimal(value: list) -> list:
        return [
            "number-format",
            value,
            {"min-fraction-digits": 1, "max-fraction-digits": 1},
        ]

    return _layer("Rates of change labels", "symbol", RATES_LAYER, zooms) | {
        "filter": _significant(),
        "layout": {
            "text-field": [
                "concat",
                one_decimal(["get", "rate_time"]),
                "m, (±",
                one_decimal(["*", ["get", "se_time"], 1.96]),
                ")",
            ],
            "symbol-placement": "point",
            "text-size": 12,
        },
        "paint": {
            "text-color": "white",
            "text-halo-color": "#333333",
            "text-halo-width": 2,
        },
    }


def _significant() -> list:
    """A filter for significant change with good certainty."""
    return ["all", ["<=", "sig_time", 0.01], ["==", "certainty", "good"]]


def _step(limits: list[float], values: list) -> list:
    """An expression giving the value of the class `rate_time` falls in."""
    steps = [item for pair in zip(limits, values[1:]) for item in pair]
    return ["step", ["get", "rate_time"], values[0], *steps]


def _rate_classes(
    styles: pd.DataFrame, source_layer: str
) -> tuple[list[float], list[str]]:
    """Read the rate of change classes from the SLD style of a layer.

    Returns:
        The limits between classes, lowest first, and the colour of each
        class. There is one more colour than there are limits.

    Raises:
        ValueError: If the classes are missing or out of order.
    """
    sld = styles.loc[styles.f_table_name == source_layer, "styleSLD"].item()
    upper = ".//ogc:PropertyIsLessThanOrEqualTo"
    classes = [
        (
            float(rule.findtext(f"{upper}/ogc:Literal", None, SLD_NAMESPACES)),
            rule.findtext(
                ".//se:Fill/se:SvgParameter[@name='fill']", None, SLD_NAMESPACES
            ),
        )
        for rule in etree.fromstring(sld.encode()).iterfind(
            ".//se:Rule", SLD_NAMESPACES
        )
        # Label rules have no upper limit
        if rule.find(upper, SLD_NAMESPACES) is not None
    ]
    uppers = [limit for limit, _ in classes]
    if not classes or uppers != sorted(set(uppers)):
        raise ValueError(f"The {source_layer} style has no ordered rate classes.")
    # The highest class has no limit above it
    return uppers[:-1], [colour for _, colour in classes]
