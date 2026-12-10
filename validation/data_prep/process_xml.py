from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import geopandas as gpd
import numpy as np
from odc.geo.geom import box

from validation.util import make_tides, mean_tide_cutoffs


def prep_xml():
    records = []
    for xml_file in Path("validation/imagery_xml").glob("*"):
        root = ET.parse(xml_file).getroot()
        mpp = {
            e.tag: e.text or "" for e in root.findall("./IMD/MAP_PROJECTED_PRODUCT/")
        }
        if not "EARLIESTACQTIME" in mpp or not "MAPZONE" in mpp:
            print(xml_file)  # 6 files
            continue

        record: dict[str, Any] = dict(
            image_id=root.findall("./IMD/PRODUCTORDERID")[0].text,
            product_level=root.findall("./IMD/PRODUCTLEVEL")[0].text,
            path=str(xml_file),
            time=np.datetime64(mpp["EARLIESTACQTIME"]),
            datum=mpp["DATUMNAME"],
            proj=mpp["MAPPROJNAME"],
            utm_zone=mpp["MAPZONE"],
            utm_hemi=mpp["MAPHEMI"],
            xmin=float(mpp["ULX"]),
            ymin=float(mpp["LLY"]),
            xmax=float(mpp["URX"]),
            ymax=float(mpp["ULY"]),
            res_x=float(mpp["COLSPACING"]),
            res_y=float(mpp["ROWSPACING"]),
        )

        proj_string = f"+proj=utm +datum=WGS84 +zone={record['utm_zone']}"
        if record["utm_hemi"] == "S":
            proj_string += " +south"

        record["geometry"] = (
            box(
                record["xmin"],
                record["ymin"],
                record["xmax"],
                record["ymax"],
                crs=proj_string,
            )
            .to_crs(3832)
            .geom
        )

        records.append(record)
    return gpd.GeoDataFrame(records, geometry="geometry", crs=3832)


def calculate_valid_areas(gdf):
    # 1 load existing tides
    tide_cutoff_min_lr, tide_cutoff_max_lr = mean_tide_cutoffs(gdf)
    # 2 calculate tides for here
    this_tide = make_tides(gdf.iloc[0], tide_cutoff_min_lr.odc.crs)
    # 3 see if within cutoff and where
    valid_areas = (this_tide > tide_cutoff_min_lr) & (this_tide < tide_cutoff_max_lr)
    valid_areas.load()
    # 4 write output

    if valid_areas.values.any():
        fpath = f"data/validation/valid_areas_{gdf.iloc[0]['image_id']}_8May_1.tif"
        # 6 return 1/0 if any valid places
        valid_areas.rio.write_crs(this_tide.rio.crs).astype(int).rio.to_raster(fpath)
    # 7 make / find transect locations


if __name__ == "__main__":
    image_boxes = prep_xml()
    coastline_grid = gpd.read_file("data/raw/buffered_coastline_grid.gpkg")
    coastal_areas_in_boxes = image_boxes.overlay(coastline_grid, how="intersection")
    # pandas 3 drops the grouping column from each group; add it back
    coastal_areas_in_boxes.groupby("image_id").apply(
        lambda boxes: calculate_valid_areas(boxes.assign(image_id=boxes.name))
    )
